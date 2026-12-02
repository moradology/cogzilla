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

/// Minimal async key-value store abstraction for Zarr metadata and chunk reads.
///
/// `cogzilla-zarr` does not own HTTP/S3/GCS/Azure transport; callers can pass an implementation
/// backed by `cogzilla-io`, while local workloads and tests can use
/// [`crate::hierarchy::MemoryStore`] or [`crate::hierarchy::FsStore`].
pub trait ZarrStore: MaybeSend + MaybeSync {
    /// Fetch raw bytes at `key` (relative to the store root, forward-slash separated, no leading
    /// `/`). Returns `Ok(None)` when the key does not exist.
    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>>;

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

    /// Fetch multiple `(offset, length)` byte ranges from a single store `key` in caller order.
    /// Remote backends override this to coalesce adjacent column/chunk reads into fewer HTTP GETs.
    fn get_ranges_for_key<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        Box::pin(async move {
            let mut out = Vec::with_capacity(ranges.len());
            for &(offset, len) in ranges {
                let end = offset.checked_add(len).ok_or_else(|| ZarrError::Io {
                    key: key.to_string(),
                    message: format!("range {offset}+{len} overflows u64"),
                })?;
                out.push(self.get_range(key, offset, end).await?);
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
    /// `Arc<[u8]>` conversion on cache misses when this returns `false`.
    fn has_decoded_chunk_cache(&self) -> bool {
        false
    }

    /// Look up already-decoded native-endian N-D chunk bytes for a logical chunk key
    /// (covering 2D, 3D, 4D, 5D, and arbitrary N-D chunks — both sharded inner chunks and
    /// unsharded chunks). Returns `None` on miss or when decoded-chunk caching is disabled.
    fn get_decoded_chunk(&self, _key: &str) -> Option<Arc<[u8]>> {
        None
    }

    /// Cache decoded native-endian N-D chunk bytes for a logical chunk key.
    fn put_decoded_chunk(&self, _key: &str, _bytes: Arc<[u8]>) {}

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
