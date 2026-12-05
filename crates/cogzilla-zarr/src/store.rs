//! Core async Zarr store and virtual chunk resolution traits.
//!
//! Leaf module shared by `hierarchy`, `virtual_store`, `sharding`, `kerchunk`,
//! `icechunk`, `reader`, and `geo`.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use futures_util::stream::{self, StreamExt};

use crate::ZarrError;

/// Suffix byte payload paired with the total object size in bytes.
pub type SuffixWithSize = (Vec<u8>, u64);
/// Byte range payload paired with an optional object revision validator.
pub type RangeWithValidator = (Vec<u8>, Option<String>);
/// Suffix byte payload paired with total object size and an optional object revision validator.
pub type SuffixWithSizeAndValidator = (Vec<u8>, u64, Option<String>);

/// Monotonic generation of a Parquet reference table revalidation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct RefsGeneration(pub u64);

/// Decoded native-endian N-D chunk payload paired with an optional source revision validator
/// (e.g. shard object `ETag` / `Last-Modified` / `fs:` stamp).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedChunkEntry {
    pub payload: Vec<u8>,
    pub validator: Option<String>,
}

impl ValidatedChunkEntry {
    pub fn new(payload: Vec<u8>, validator: Option<String>) -> Self {
        Self { payload, validator }
    }

    pub fn unvalidated(payload: Vec<u8>) -> Self {
        Self {
            payload,
            validator: None,
        }
    }

    /// Byte weight used for decoded-chunk cache accounting.
    pub fn byte_len(&self) -> u64 {
        (self.payload.len() as u64)
            .saturating_add(self.validator.as_ref().map_or(0, |v| v.len() as u64))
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

/// Marker trait requiring `Send` on native targets and relaxed on single-threaded `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub trait MaybeSend: Send {}
#[cfg(not(target_arch = "wasm32"))]
impl<T: Send + ?Sized> MaybeSend for T {}
#[cfg(target_arch = "wasm32")]
pub trait MaybeSend {}
#[cfg(target_arch = "wasm32")]
impl<T: ?Sized> MaybeSend for T {}

/// Marker trait requiring `Sync` on native targets and relaxed on single-threaded `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub trait MaybeSync: Sync {}
#[cfg(not(target_arch = "wasm32"))]
impl<T: Sync + ?Sized> MaybeSync for T {}
#[cfg(target_arch = "wasm32")]
pub trait MaybeSync {}
#[cfg(target_arch = "wasm32")]
impl<T: ?Sized> MaybeSync for T {}

/// Boxed future type for object-safe async [`ZarrStore`] implementations.
#[cfg(not(target_arch = "wasm32"))]
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
/// Boxed future type on `wasm32` (single-threaded JS event loop; `JsFuture` is `!Send`).
#[cfg(target_arch = "wasm32")]
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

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

/// Async resolver translating logical Zarr keys (e.g. `"temp/0.0"` or `"0/c/0/0"`) into
/// [`ChunkLocation`]s.
pub trait VirtualChunkResolver: MaybeSend + MaybeSync {
    fn resolve_chunk<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<ChunkLocation>, ZarrError>>;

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

/// Returns `true` if `uri` is NOT an explicit remote/VSI protocol URI (covering `file://`,
/// bare filesystem paths, relative paths, or unknown schemes like `ftp://`).
///
/// Remote virtual manifests must NEVER resolve targets pointing to local files or `file://` URIs
/// even when `COGZILLA_ALLOWED_URL_PREFIXES` is unset.
pub fn is_local_or_non_remote_uri(uri: &str) -> bool {
    let trimmed = uri.trim();
    !(trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
        || trimmed.starts_with("s3://")
        || trimmed.starts_with("gs://")
        || trimmed.starts_with("az://")
        || trimmed.starts_with("abfs://")
        || trimmed.starts_with("abfss://")
        || trimmed.starts_with("/vsicurl/")
        || trimmed.starts_with("/vsis3/")
        || trimmed.starts_with("/vsigs/")
        || trimmed.starts_with("/vsiaz/"))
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

/// Minimal async key-value store abstraction for Zarr metadata and chunk reads.
///
/// `cogzilla-zarr` does not own HTTP/S3/GCS/Azure transport; callers can pass an implementation
/// backed by `cogzilla-io`, while local workloads and tests can use
/// [`crate::hierarchy::MemoryStore`] or [`crate::hierarchy::FsStore`].
pub trait ZarrStore: MaybeSend + MaybeSync {
    /// Fetch raw bytes at `key` (relative to the store root, forward-slash separated, no leading
    /// `/`). Returns `Ok(None)` when the key does not exist.
    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>>;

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

    /// Fetch byte range `[start..end)` of `key`. Default falls back to `get(key)` and slices.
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
        _validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.get_range(key, start, end)
    }

    /// Return the byte length of `key`, or `Ok(None)` if missing.
    fn size<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<u64>, ZarrError>> {
        Box::pin(async move { Ok(self.get(key).await?.map(|b| b.len() as u64)) })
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
            let Some((raw, total_size, validator)) = self
                .get_suffix_with_size_and_validator(key, index_bytes)
                .await?
            else {
                return Ok(None);
            };
            let start = total_size.saturating_sub(raw.len() as u64);
            Ok(Some(ShardIndexTail {
                raw,
                start,
                total_size,
                validator,
            }))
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
            use futures_util::stream::{self, StreamExt};

            const DEFAULT_RANGE_CONCURRENCY: usize = 4;
            let mut spans = Vec::with_capacity(ranges.len());
            for &(offset, len) in ranges {
                let end = offset.checked_add(len).ok_or_else(|| ZarrError::Io {
                    key: key.to_string(),
                    message: format!("range {offset}+{len} overflows u64"),
                })?;
                spans.push((offset, end));
            }
            let mut results = stream::iter(spans)
                .map(|(offset, end)| self.get_range(key, offset, end))
                .buffered(DEFAULT_RANGE_CONCURRENCY);
            let mut out = Vec::with_capacity(ranges.len());
            while let Some(res) = results.next().await {
                out.push(res?);
            }
            Ok(out)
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
            use futures_util::stream::{self, StreamExt};

            const DEFAULT_RANGE_CONCURRENCY: usize = 4;
            let mut spans = Vec::with_capacity(ranges.len());
            for &(offset, len) in ranges {
                let end = offset.checked_add(len).ok_or_else(|| ZarrError::Io {
                    key: key.to_string(),
                    message: format!("range {offset}+{len} overflows u64"),
                })?;
                spans.push((offset, end));
            }
            let mut results = stream::iter(spans)
                .map(|(offset, end)| self.get_range_validated(key, offset, end, Some(val)))
                .buffered(DEFAULT_RANGE_CONCURRENCY);
            let mut out = Vec::with_capacity(ranges.len());
            while let Some(res) = results.next().await {
                out.push(res?);
            }
            Ok(out)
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

    /// Whether this store came from a non-local origin (`http://`, `s3://`, etc.).
    fn is_remote_store(&self) -> bool {
        false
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

    /// Pre-flight SSRF & allowlist check for an external URI resolved from a virtual manifest.
    fn check_external_uri(&self, uri: &str) -> Result<(), ZarrError> {
        if self.is_remote_store() && is_local_or_non_remote_uri(uri) {
            return Err(ZarrError::Forbidden(uri.to_string()));
        }
        Ok(())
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
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    struct MinimalStore {
        entries: BTreeMap<String, Vec<u8>>,
        remote: bool,
    }

    impl MinimalStore {
        fn local() -> Self {
            Self {
                entries: BTreeMap::new(),
                remote: false,
            }
        }

        fn remote() -> Self {
            Self {
                entries: BTreeMap::new(),
                remote: true,
            }
        }

        fn insert(&mut self, key: impl Into<String>, data: impl Into<Vec<u8>>) {
            self.entries.insert(key.into(), data.into());
        }
    }

    impl ZarrStore for MinimalStore {
        fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            let out = self.entries.get(key).cloned();
            Box::pin(async move { Ok(out) })
        }

        fn is_remote_store(&self) -> bool {
            self.remote
        }
    }

    struct MockResolver {
        map: BTreeMap<String, Result<Option<ChunkLocation>, String>>,
    }

    impl VirtualChunkResolver for MockResolver {
        fn resolve_chunk<'a>(
            &'a self,
            key: &'a str,
        ) -> BoxFuture<'a, Result<Option<ChunkLocation>, ZarrError>> {
            let entry = self.map.get(key).cloned();
            Box::pin(async move {
                match entry {
                    None => Ok(None),
                    Some(Ok(loc)) => Ok(loc),
                    Some(Err(msg)) => Err(ZarrError::Io {
                        key: key.to_string(),
                        message: msg,
                    }),
                }
            })
        }
    }

    #[test]
    fn classifies_remote_vs_local_or_non_remote_uris() {
        for remote in [
            "http://example.com/a",
            "https://example.com/a",
            "  https://example.com/a  ",
            "s3://bucket/key",
            "gs://bucket/key",
            "az://container/blob",
            "abfs://container@acct/path",
            "abfss://container@acct/path",
            "/vsicurl/https://example.com/a",
            "/vsis3/bucket/key",
            "/vsigs/bucket/key",
            "/vsiaz/container/blob",
        ] {
            assert!(
                !is_local_or_non_remote_uri(remote),
                "expected remote URI: {remote:?}"
            );
        }

        for local in [
            "",
            "   ",
            "/tmp/local.nc",
            "relative/path.nc",
            "file:///etc/passwd",
            "file://localhost/tmp/a",
            "ftp://host/file",
            "HTTP://UPPERCASE/a",
        ] {
            assert!(
                is_local_or_non_remote_uri(local),
                "expected local/non-remote URI: {local:?}"
            );
        }
    }

    #[test]
    fn normalizes_local_file_uris_and_rejects_remote_file_hosts() {
        assert_eq!(local_path_from_uri("file:///tmp/a.nc").unwrap(), "/tmp/a.nc");
        assert_eq!(
            local_path_from_uri("file://localhost/tmp/a.nc").unwrap(),
            "/tmp/a.nc"
        );
        assert_eq!(local_path_from_uri("file://localhost").unwrap(), "/");
        assert_eq!(local_path_from_uri("/plain/path").unwrap(), "/plain/path");
        assert_eq!(local_path_from_uri("rel/path").unwrap(), "rel/path");

        let err = local_path_from_uri("file://other-host/share/a.nc").unwrap_err();
        assert!(matches!(err, ZarrError::Forbidden(ref u) if u == "file://other-host/share/a.nc"));
    }

    #[tokio::test]
    async fn default_store_range_size_and_suffix_methods_handle_bounds_and_missing_keys() {
        let mut store = MinimalStore::local();
        store.insert("obj", b"0123456789".to_vec());

        assert_eq!(store.size("obj").await.unwrap(), Some(10));
        assert_eq!(store.size("missing").await.unwrap(), None);

        // Valid ranges including empty slice
        assert_eq!(
            store.get_range("obj", 2, 6).await.unwrap(),
            Some(b"2345".to_vec())
        );
        assert_eq!(store.get_range("obj", 5, 5).await.unwrap(), Some(vec![]));
        assert_eq!(store.get_range("missing", 0, 4).await.unwrap(), None);

        // Out-of-bounds and inverted ranges return Io error
        assert!(matches!(
            store.get_range("obj", 0, 11).await,
            Err(ZarrError::Io { .. })
        ));
        assert!(matches!(
            store.get_range("obj", 7, 3).await,
            Err(ZarrError::Io { .. })
        ));

        // Suffix reads: smaller, exact, clamped larger, and missing
        assert_eq!(
            store.get_suffix_with_size("obj", 4).await.unwrap(),
            Some((b"6789".to_vec(), 10))
        );
        assert_eq!(
            store.get_suffix_with_size("obj", 10).await.unwrap(),
            Some((b"0123456789".to_vec(), 10))
        );
        assert_eq!(
            store.get_suffix_with_size("obj", 50).await.unwrap(),
            Some((b"0123456789".to_vec(), 10))
        );
        assert_eq!(
            store.get_suffix_with_size("missing", 4).await.unwrap(),
            None
        );

        // Default optional hooks
        assert_eq!(store.list_dir("").await.unwrap(), None);
        assert_eq!(store.list_prefix_objects("", 10).await.unwrap(), None);
        assert!(store.virtual_resolver().is_none());
        assert!(!store.is_remote_store());
    }

    #[tokio::test]
    async fn default_get_ranges_for_key_preserves_order_and_rejects_overflow() {
        let mut store = MinimalStore::local();
        store.insert("blob", b"abcdefghij".to_vec());

        let ranges = [(6, 3), (0, 2), (4, 0)];
        let got = store.get_ranges_for_key("blob", &ranges).await.unwrap();
        assert_eq!(
            got,
            vec![
                Some(b"ghi".to_vec()),
                Some(b"ab".to_vec()),
                Some(Vec::new()),
            ]
        );

        let missing = store.get_ranges_for_key("absent", &[(0, 2)]).await.unwrap();
        assert_eq!(missing, vec![None]);

        let err = store
            .get_ranges_for_key("blob", &[(u64::MAX, 1)])
            .await
            .unwrap_err();
        assert!(matches!(err, ZarrError::Io { .. }));
    }

    #[tokio::test]
    async fn external_uri_checks_ranges_and_object_size_caps() {
        let mut local = MinimalStore::local();
        local.insert("/local/data", b"0123456789".to_vec());
        assert!(local.check_external_uri("/local/data").is_ok());
        assert!(local.check_external_uri("https://example.com/a").is_ok());

        let got = local
            .get_external_ranges("/local/data", &[(1, 3), (7, 2)])
            .await
            .unwrap();
        assert_eq!(got, vec![Some(b"123".to_vec()), Some(b"78".to_vec())]);

        // Overflow in get_external_ranges produces Codec("byte_range") error
        let ovf = local
            .get_external_ranges("/local/data", &[(u64::MAX, 2)])
            .await
            .unwrap_err();
        assert!(matches!(ovf, ZarrError::Codec { ref codec, .. } if codec == "byte_range"));

        // External object size cap enforcement
        assert_eq!(
            local.get_external_object("/local/data", 10).await.unwrap(),
            Some(b"0123456789".to_vec())
        );
        let too_big = local
            .get_external_object("/local/data", 9)
            .await
            .unwrap_err();
        assert!(matches!(
            too_big,
            ZarrError::ChunkTooLarge {
                bytes: 10,
                cap: 9,
                ..
            }
        ));
        assert_eq!(local.get_external_object("/missing", 10).await.unwrap(), None);

        // Remote store blocks local URIs on check, ranges, and whole object
        let mut remote = MinimalStore::remote();
        remote.insert("https://example.com/x", b"hello".to_vec());
        assert!(remote.check_external_uri("https://example.com/x").is_ok());
        assert!(matches!(
            remote.check_external_uri("/etc/passwd"),
            Err(ZarrError::Forbidden(_))
        ));
        assert!(matches!(
            remote.get_external_ranges("file:///etc/passwd", &[(0, 4)]).await,
            Err(ZarrError::Forbidden(_))
        ));
        assert!(matches!(
            remote.get_external_object("/etc/passwd", 1024).await,
            Err(ZarrError::Forbidden(_))
        ));
        assert_eq!(
            remote
                .get_external_object("https://example.com/x", 10)
                .await
                .unwrap(),
            Some(b"hello".to_vec())
        );
    }

    #[tokio::test]
    async fn virtual_resolver_default_batch_preserves_order_and_propagates_errors() {
        let mut map = BTreeMap::new();
        map.insert(
            "k0".to_string(),
            Ok(Some(ChunkLocation::Inline(vec![1, 2, 3]))),
        );
        map.insert(
            "k2".to_string(),
            Ok(Some(ChunkLocation::ByteRange {
                uri: Arc::from("https://example.com/file.nc"),
                offset: 10,
                length: 20,
            })),
        );
        map.insert("k_err".to_string(), Err("boom".to_string()));
        let resolver = MockResolver { map };

        let keys = vec!["k0".to_string(), "k1".to_string(), "k2".to_string()];
        let resolved = resolver.resolve_chunks(&keys).await.unwrap();
        assert_eq!(
            resolved,
            vec![
                Some(ChunkLocation::Inline(vec![1, 2, 3])),
                None,
                Some(ChunkLocation::ByteRange {
                    uri: Arc::from("https://example.com/file.nc"),
                    offset: 10,
                    length: 20,
                }),
            ]
        );

        let err_keys = vec!["k0".to_string(), "k_err".to_string()];
        assert!(matches!(
            resolver.resolve_chunks(&err_keys).await,
            Err(ZarrError::Io { ref key, .. }) if key == "k_err"
        ));
    }
}
