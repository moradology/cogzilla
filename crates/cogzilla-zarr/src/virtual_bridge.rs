//! Thin bridge from `cogzilla-zarr`'s [`ZarrStore`] seam onto the external `zarr-virtual` crate.
//!
//! `zarr-virtual` owns Icechunk v1/v2 and Kerchunk v1 manifest parsing, chunk resolution, and the
//! SSRF / allowlist / size-cap policy. This module only adapts types at the boundary:
//!
//! - [`ZvBacking`] presents any `cogzilla-zarr` [`ZarrStore`] (HTTP/S3/FS/in-memory transport) as a
//!   `zarr_virtual::ZarrStore`, so manifests are fetched through the existing transport.
//! - [`Bridged`] wraps a `zarr-virtual` store as a `cogzilla-zarr` [`ZarrStore`], forwarding every
//!   read to the manifest-aware store and every decoded-chunk-cache hook to the backing store.
//! - [`ZarrError`] <-> `VirtualStoreError` conversions (native errors such as HTTP refusals travel
//!   through `VirtualStoreError::Backing` and are recovered intact).
//! - [`virtual_store_config`] maps `COGZILLA_ZARR_MAX_MANIFEST_BYTES` and
//!   `COGZILLA_ALLOWED_URL_PREFIXES` onto `VirtualStoreConfig`.

use std::sync::Arc;

use zarr_virtual as zv;
use zv::VirtualStoreError;

use crate::store::{
    BoxFuture, ChunkLocation, RangeWithValidator, ShardIndexTail, SuffixWithSize,
    SuffixWithSizeAndValidator, VirtualChunkResolver, ZarrStore,
};
use crate::{ZarrError, ZarrHierarchy};

/// Environment variable overriding the maximum decompressed Icechunk metadata size.
pub(crate) const MAX_MANIFEST_BYTES_ENV: &str = "COGZILLA_ZARR_MAX_MANIFEST_BYTES";
/// Environment variable holding the comma-separated external-URI allowlist.
pub(crate) const ALLOWED_URL_PREFIXES_ENV: &str = "COGZILLA_ALLOWED_URL_PREFIXES";

const MIN_MANIFEST_BYTES: usize = 1024;
const MAX_MANIFEST_BYTES_CEILING: usize = 512 * 1024 * 1024;

/// Build a [`zv::VirtualStoreConfig`] from environment-style lookups.
pub(crate) fn virtual_store_config_from_lookup(
    get: &dyn Fn(&str) -> Option<String>,
) -> zv::VirtualStoreConfig {
    let mut config = zv::VirtualStoreConfig::default();
    if let Some(raw) = get(MAX_MANIFEST_BYTES_ENV) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            match trimmed.parse::<usize>() {
                Ok(n) if (MIN_MANIFEST_BYTES..=MAX_MANIFEST_BYTES_CEILING).contains(&n) => {
                    config = config.with_max_manifest_bytes(n);
                }
                _ => {
                    crate::trace_warn!(
                    var = MAX_MANIFEST_BYTES_ENV,
                    raw = %raw,
                    default = config.max_manifest_bytes,
                    "invalid environment variable (expected integer in 1024..=536870912; using default)"
                    );
                }
            }
        }
    }
    if let Some(raw) = get(ALLOWED_URL_PREFIXES_ENV) {
        let prefixes: Vec<&str> = raw
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if !prefixes.is_empty() {
            config = config.with_allowed_url_prefixes(prefixes);
        }
    }
    config
}

/// Process-wide [`zv::VirtualStoreConfig`] derived (once) from the environment.
pub(crate) fn virtual_store_config() -> zv::VirtualStoreConfig {
    static CONFIG: std::sync::OnceLock<zv::VirtualStoreConfig> = std::sync::OnceLock::new();
    CONFIG
        .get_or_init(|| virtual_store_config_from_lookup(&|k| std::env::var(k).ok()))
        .clone()
}

impl From<VirtualStoreError> for ZarrError {
    fn from(err: VirtualStoreError) -> Self {
        match err {
            VirtualStoreError::Json(e) => Self::Json(e),
            VirtualStoreError::MissingField { field } => Self::MissingField { field },
            VirtualStoreError::BadField { field, detail } => Self::BadField { field, detail },
            VirtualStoreError::UnsupportedVersion(v) => Self::UnsupportedVersion(v),
            VirtualStoreError::Unsupported { feature, detail } => Self::UnsupportedOperation {
                detail: format!("{feature}: {detail}"),
            },
            VirtualStoreError::Decompress { what, detail } => Self::Codec {
                codec: "zstd".into(),
                chunk_key: what.into(),
                detail,
            },
            VirtualStoreError::NotAZarrStore { searched } => Self::NotAZarrStore { searched },
            VirtualStoreError::GroupNotFound { path } => Self::GroupNotFound { path },
            VirtualStoreError::InvalidRef { detail } => Self::InvalidSelection { detail },
            VirtualStoreError::NotFound { key } => Self::NotFound { key },
            VirtualStoreError::Io { key, message } => Self::Io { key, message },
            VirtualStoreError::UnsupportedOperation { detail } => {
                Self::UnsupportedOperation { detail }
            }
            VirtualStoreError::Forbidden(uri) => Self::Forbidden(uri),
            VirtualStoreError::UpstreamError { key, detail } => Self::UpstreamError { key, detail },
            VirtualStoreError::SourceChanged { key } => Self::SourceChanged { key },
            VirtualStoreError::ChunkTooLarge {
                chunk_key,
                bytes,
                cap,
            } => Self::ChunkTooLarge {
                chunk_key,
                bytes,
                cap,
            },
            VirtualStoreError::MissingChunk { chunk_key } => Self::MissingChunk { chunk_key },
            VirtualStoreError::InvalidRange { chunk_key, detail } => Self::Codec {
                codec: "byte_range".into(),
                chunk_key,
                detail,
            },
            VirtualStoreError::CapExceeded {
                kind,
                computed,
                cap,
            } => Self::CapExceeded {
                kind,
                computed,
                cap,
            },
            VirtualStoreError::Backing(inner) => match inner.downcast::<ZarrError>() {
                Ok(native) => *native,
                Err(other) => Self::Io {
                    key: String::new(),
                    message: other.to_string(),
                },
            },
            other => Self::Io {
                key: String::new(),
                message: other.to_string(),
            },
        }
    }
}

/// Convert a `cogzilla-zarr` error into the closest `zarr-virtual` error; errors with no
/// equivalent (HTTP refusals, timeouts, cancellation, ...) are carried opaquely and recovered by
/// `From<VirtualStoreError> for ZarrError`.
pub(crate) fn to_virtual_error(err: ZarrError) -> VirtualStoreError {
    match err {
        ZarrError::Json(e) => VirtualStoreError::Json(e),
        ZarrError::MissingField { field } => VirtualStoreError::MissingField { field },
        ZarrError::BadField { field, detail } => VirtualStoreError::BadField { field, detail },
        ZarrError::UnsupportedVersion(v) => VirtualStoreError::UnsupportedVersion(v),
        ZarrError::NotAZarrStore { searched } => VirtualStoreError::NotAZarrStore { searched },
        ZarrError::GroupNotFound { path } => VirtualStoreError::GroupNotFound { path },
        ZarrError::Io { key, message } => VirtualStoreError::Io { key, message },
        ZarrError::NotFound { key } => VirtualStoreError::NotFound { key },
        ZarrError::UnsupportedOperation { detail } => {
            VirtualStoreError::UnsupportedOperation { detail }
        }
        ZarrError::Forbidden(uri) => VirtualStoreError::Forbidden(uri),
        ZarrError::UpstreamError { key, detail } => {
            VirtualStoreError::UpstreamError { key, detail }
        }
        ZarrError::SourceChanged { key } => VirtualStoreError::SourceChanged { key },
        ZarrError::ChunkTooLarge {
            chunk_key,
            bytes,
            cap,
        } => VirtualStoreError::ChunkTooLarge {
            chunk_key,
            bytes,
            cap,
        },
        ZarrError::MissingChunk { chunk_key } => VirtualStoreError::MissingChunk { chunk_key },
        ZarrError::CapExceeded {
            kind,
            computed,
            cap,
        } => VirtualStoreError::CapExceeded {
            kind,
            computed,
            cap,
        },
        other => VirtualStoreError::backing(other),
    }
}

fn from_virtual_location(loc: zv::ChunkLocation) -> ChunkLocation {
    match loc {
        zv::ChunkLocation::StoreKey(k) => ChunkLocation::StoreKey(k),
        zv::ChunkLocation::Inline(b) => ChunkLocation::Inline(b),
        zv::ChunkLocation::ByteRange {
            uri,
            offset,
            length,
        } => ChunkLocation::ByteRange {
            uri,
            offset,
            length,
        },
        zv::ChunkLocation::WholeObject { uri } => ChunkLocation::WholeObject { uri },
    }
}

type VFuture<'a, T> = zv::BoxFuture<'a, Result<T, VirtualStoreError>>;

macro_rules! forward_to_backing {
    ($(fn $name:ident<'a>(&'a self $(, $arg:ident : $ty:ty)*) -> $ret:ty;)+) => {$(
        fn $name<'a>(&'a self $(, $arg: $ty)*) -> VFuture<'a, $ret> {
            Box::pin(async move {
                self.0.$name($($arg),*).await.map_err(to_virtual_error)
            })
        }
    )+};
}

/// Presents a `cogzilla-zarr` [`ZarrStore`] (behind any pointer: `Arc<S>`, `&dyn ZarrStore`, ...)
/// as a `zarr_virtual::ZarrStore`.
pub struct ZvBacking<P>(pub P);

impl<P> std::fmt::Debug for ZvBacking<P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ZvBacking(..)")
    }
}

impl<P> zv::ZarrStore for ZvBacking<P>
where
    P: std::ops::Deref + zv::MaybeSend + zv::MaybeSync,
    P::Target: ZarrStore,
{
    forward_to_backing! {
        fn get<'a>(&'a self, key: &'a str) -> Option<Vec<u8>>;
        fn get_resolved_store_key<'a>(&'a self, key: &'a str) -> Option<Vec<u8>>;
        fn get_range<'a>(&'a self, key: &'a str, start: u64, end: u64) -> Option<Vec<u8>>;
        fn get_range_with_validator<'a>(&'a self, key: &'a str, start: u64, end: u64) -> Option<RangeWithValidator>;
        fn get_range_validated<'a>(&'a self, key: &'a str, start: u64, end: u64, validator: Option<&'a str>) -> Option<Vec<u8>>;
        fn size<'a>(&'a self, key: &'a str) -> Option<u64>;
        fn get_suffix_with_size<'a>(&'a self, key: &'a str, suffix_bytes: u64) -> Option<SuffixWithSize>;
        fn get_suffix_with_size_and_validator<'a>(&'a self, key: &'a str, suffix_bytes: u64) -> Option<SuffixWithSizeAndValidator>;
        fn get_ranges_for_key<'a>(&'a self, key: &'a str, ranges: &'a [(u64, u64)]) -> Vec<Option<Vec<u8>>>;
        fn get_ranges_for_key_validated<'a>(&'a self, key: &'a str, ranges: &'a [(u64, u64)], validator: Option<&'a str>) -> Vec<Option<Vec<u8>>>;
        fn list_dir<'a>(&'a self, prefix: &'a str) -> Option<Vec<String>>;
        fn list_prefix_objects<'a>(&'a self, prefix: &'a str, max_keys: usize) -> Option<Vec<String>>;
        fn get_external_ranges<'a>(&'a self, uri: &'a str, ranges: &'a [(u64, u64)]) -> Vec<Option<Vec<u8>>>;
        fn get_external_object<'a>(&'a self, uri: &'a str, max_bytes: usize) -> Option<Vec<u8>>;
    }

    fn get_shard_index_tail<'a>(
        &'a self,
        key: &'a str,
        index_bytes: u64,
        demanded_chunks: usize,
        total_inner_chunks: usize,
        uncompressed_shard_bytes: u64,
    ) -> VFuture<'a, Option<zv::ShardIndexTail>> {
        Box::pin(async move {
            let tail = self
                .0
                .get_shard_index_tail(
                    key,
                    index_bytes,
                    demanded_chunks,
                    total_inner_chunks,
                    uncompressed_shard_bytes,
                )
                .await
                .map_err(to_virtual_error)?;
            Ok(tail.map(|t| zv::ShardIndexTail {
                raw: t.raw,
                start: t.start,
                total_size: t.total_size,
                validator: t.validator,
            }))
        })
    }

    fn is_remote_store(&self) -> bool {
        self.0.is_remote_store()
    }

    fn check_external_uri(&self, uri: &str) -> Result<(), VirtualStoreError> {
        self.0.check_external_uri(uri).map_err(to_virtual_error)
    }
}

/// `cogzilla-zarr` resolver view over a `zarr-virtual` resolver.
struct ResolverBridge(Arc<dyn zv::VirtualChunkResolver>);

impl VirtualChunkResolver for ResolverBridge {
    fn resolve_chunk<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<ChunkLocation>, ZarrError>> {
        Box::pin(async move {
            Ok(self
                .0
                .resolve_chunk(key)
                .await?
                .map(from_virtual_location))
        })
    }

    fn resolve_chunks<'a>(
        &'a self,
        keys: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Option<ChunkLocation>>, ZarrError>> {
        Box::pin(async move {
            Ok(self
                .0
                .resolve_chunks(keys)
                .await?
                .into_iter()
                .map(|loc| loc.map(from_virtual_location))
                .collect())
        })
    }
}

/// A `zarr-virtual` store exposed as a `cogzilla-zarr` [`ZarrStore`].
///
/// Reads are resolved by `zarr-virtual` (manifest lookup, SSRF / allowlist / size policy), moving
/// bytes through the backing `B`. Decoded-chunk cache hooks are forwarded to `B`.
pub struct Bridged<Z, B: ?Sized> {
    pub(crate) zv: Arc<Z>,
    pub(crate) backing: Arc<B>,
    resolver: ResolverBridge,
    pub(crate) hierarchy: Option<Arc<ZarrHierarchy>>,
    /// Prefix namespacing decoded-chunk cache keys (Icechunk: snapshot id + config fingerprint),
    /// so a revoked config or different snapshot never hits another revision's cached chunks.
    pub(crate) cache_scope: Option<String>,
}

impl<Z, B: ?Sized> std::fmt::Debug for Bridged<Z, B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bridged").finish_non_exhaustive()
    }
}

impl<Z, B> Bridged<Z, B>
where
    Z: zv::ZarrStore + zv::VirtualChunkResolver + 'static,
    B: ?Sized,
{
    pub(crate) fn new(
        zv: Arc<Z>,
        backing: Arc<B>,
        hierarchy: Option<Arc<ZarrHierarchy>>,
        cache_scope: Option<String>,
    ) -> Self {
        let resolver = ResolverBridge(Arc::clone(&zv) as Arc<dyn zv::VirtualChunkResolver>);
        Self {
            zv,
            backing,
            resolver,
            hierarchy,
            cache_scope,
        }
    }

    fn scoped_key(&self, key: &str) -> String {
        match &self.cache_scope {
            Some(scope) => format!("{scope}/{key}"),
            None => key.to_string(),
        }
    }
}

impl<Z, B> VirtualChunkResolver for Bridged<Z, B>
where
    Z: zv::ZarrStore + zv::VirtualChunkResolver + 'static,
    B: ZarrStore + ?Sized + 'static,
{
    fn resolve_chunk<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<ChunkLocation>, ZarrError>> {
        self.resolver.resolve_chunk(key)
    }

    fn resolve_chunks<'a>(
        &'a self,
        keys: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Option<ChunkLocation>>, ZarrError>> {
        self.resolver.resolve_chunks(keys)
    }
}

macro_rules! forward_to_virtual {
    ($(fn $name:ident<'a>(&'a self $(, $arg:ident : $ty:ty)*) -> $ret:ty;)+) => {$(
        fn $name<'a>(&'a self $(, $arg: $ty)*) -> BoxFuture<'a, Result<$ret, ZarrError>> {
            Box::pin(async move {
                zv::ZarrStore::$name(&*self.zv $(, $arg)*).await.map_err(ZarrError::from)
            })
        }
    )+};
}

impl<Z, B> ZarrStore for Bridged<Z, B>
where
    Z: zv::ZarrStore + zv::VirtualChunkResolver + 'static,
    B: ZarrStore + ?Sized + 'static,
{
    forward_to_virtual! {
        fn get<'a>(&'a self, key: &'a str) -> Option<Vec<u8>>;
        fn get_resolved_store_key<'a>(&'a self, key: &'a str) -> Option<Vec<u8>>;
        fn get_range<'a>(&'a self, key: &'a str, start: u64, end: u64) -> Option<Vec<u8>>;
        fn get_range_with_validator<'a>(&'a self, key: &'a str, start: u64, end: u64) -> Option<RangeWithValidator>;
        fn get_range_validated<'a>(&'a self, key: &'a str, start: u64, end: u64, validator: Option<&'a str>) -> Option<Vec<u8>>;
        fn size<'a>(&'a self, key: &'a str) -> Option<u64>;
        fn get_suffix_with_size<'a>(&'a self, key: &'a str, suffix_bytes: u64) -> Option<SuffixWithSize>;
        fn get_suffix_with_size_and_validator<'a>(&'a self, key: &'a str, suffix_bytes: u64) -> Option<SuffixWithSizeAndValidator>;
        fn get_ranges_for_key<'a>(&'a self, key: &'a str, ranges: &'a [(u64, u64)]) -> Vec<Option<Vec<u8>>>;
        fn get_ranges_for_key_validated<'a>(&'a self, key: &'a str, ranges: &'a [(u64, u64)], validator: Option<&'a str>) -> Vec<Option<Vec<u8>>>;
        fn list_dir<'a>(&'a self, prefix: &'a str) -> Option<Vec<String>>;
        fn list_prefix_objects<'a>(&'a self, prefix: &'a str, max_keys: usize) -> Option<Vec<String>>;
        fn get_external_ranges<'a>(&'a self, uri: &'a str, ranges: &'a [(u64, u64)]) -> Vec<Option<Vec<u8>>>;
        fn get_external_object<'a>(&'a self, uri: &'a str, max_bytes: usize) -> Option<Vec<u8>>;
    }

    fn has_decoded_chunk_cache(&self) -> bool {
        self.backing.has_decoded_chunk_cache()
    }

    fn decoded_chunk_token(&self) -> crate::DecodedChunkToken {
        self.backing.decoded_chunk_token()
    }

    fn get_decoded_chunk_at(
        &self,
        key: &str,
        token: crate::DecodedChunkToken,
    ) -> Option<Arc<crate::ValidatedChunkEntry>> {
        self.backing.get_decoded_chunk_at(&self.scoped_key(key), token)
    }

    fn put_decoded_chunk_at(
        &self,
        key: &str,
        token: crate::DecodedChunkToken,
        entry: Arc<crate::ValidatedChunkEntry>,
    ) {
        self.backing.put_decoded_chunk_at(&self.scoped_key(key), token, entry);
    }

    fn claim_decoded_chunks_at<'a>(
        &'a self,
        keys: &[String],
        token: crate::DecodedChunkToken,
    ) -> Option<Vec<crate::DecodedChunkClaim<'a>>> {
        let scoped: Vec<String> = keys.iter().map(|k| self.scoped_key(k)).collect();
        self.backing.claim_decoded_chunks_at(&scoped, token)
    }

    fn get_shard_index_tail<'a>(
        &'a self,
        key: &'a str,
        index_bytes: u64,
        demanded_chunks: usize,
        total_inner_chunks: usize,
        uncompressed_shard_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<ShardIndexTail>, ZarrError>> {
        Box::pin(async move {
            let tail = zv::ZarrStore::get_shard_index_tail(
                &*self.zv,
                key,
                index_bytes,
                demanded_chunks,
                total_inner_chunks,
                uncompressed_shard_bytes,
            )
            .await?;
            Ok(tail.map(|t| ShardIndexTail {
                raw: t.raw,
                start: t.start,
                total_size: t.total_size,
                validator: t.validator,
            }))
        })
    }

    fn virtual_resolver(&self) -> Option<&dyn VirtualChunkResolver> {
        Some(&self.resolver)
    }

    fn is_remote_store(&self) -> bool {
        zv::ZarrStore::is_remote_store(&*self.zv)
    }

    fn check_external_uri(&self, uri: &str) -> Result<(), ZarrError> {
        zv::ZarrStore::check_external_uri(&*self.zv, uri).map_err(ZarrError::from)
    }
}

#[cfg(test)]
mod tests;
