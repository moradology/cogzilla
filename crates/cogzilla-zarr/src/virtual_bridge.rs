//! Thin bridge from `cogzilla-zarr`'s [`ZarrStore`] seam onto the external `zarr-virtual` crate.
//!
//! `zarr-virtual` owns Icechunk v1/v2 and Kerchunk v1 manifest parsing, chunk resolution, and the
//! endpoint / size-limit policy. This module only adapts types at the boundary:
//!
//! - [`ZvBacking`] presents any `cogzilla-zarr` [`ZarrStore`] (HTTP/S3/FS/in-memory transport) as a
//!   `zarr_virtual::Store`, so manifests and chunks are fetched through the existing transport.
//! - [`Bridged`] wraps a `zarr-virtual` store as a `cogzilla-zarr` [`ZarrStore`], forwarding every
//!   read to the manifest-aware store and every decoded-chunk-cache hook to the backing store.
//! - [`ZarrError`] <-> `zarr_virtual::Error` conversions (native errors such as HTTP refusals travel
//!   through `zarr_virtual::Error::backend` and are recovered intact).
//! - [`virtual_config`] maps `COGZILLA_ZARR_MAX_MANIFEST_BYTES` and
//!   `COGZILLA_ALLOWED_URL_PREFIXES` onto `zarr-virtual` read limits and an endpoint policy.

use std::sync::{Arc, Mutex};

use bytes::Bytes;
use zarr_virtual as zv;
use zv::{ErrorKind, GetOptions, GetRange, GetResult, Origin, Store as _, StoreFuture};

use crate::store::{BoxFuture, ChunkLocation, VirtualChunkResolver, ZarrStore};
use crate::virtual_store::ChunkTarget;
use crate::{ZarrError, ZarrHierarchy};

/// Environment variable overriding the maximum decompressed Icechunk metadata size.
pub(crate) const MAX_MANIFEST_BYTES_ENV: &str = "COGZILLA_ZARR_MAX_MANIFEST_BYTES";
/// Environment variable holding the comma-separated external-URI allowlist.
pub(crate) const ALLOWED_URL_PREFIXES_ENV: &str = "COGZILLA_ALLOWED_URL_PREFIXES";

const MIN_MANIFEST_BYTES: usize = 1024;
const MAX_MANIFEST_BYTES_CEILING: usize = 512 * 1024 * 1024;

/// Maximum accepted Kerchunk v1 JSON manifest size.
pub const MAX_KERCHUNK_MANIFEST_BYTES: usize = 128 * 1024 * 1024;

/// Synthetic store-key prefix for Icechunk native chunks (`chunks/<id>` slices); see
/// [`Bridged::get_resolved_store_key`].
const NATIVE_SLICE_PREFIX: &str = "__icechunk_native__/";

/// Limits and external-target allowlist shared by every virtual store this crate opens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VirtualConfig {
    /// Size and count limits for manifests and reads.
    pub(crate) limits: zv::ReadLimits,
    /// When `Some`, every external (virtual) URI must match one of these prefixes.
    pub(crate) allowed_url_prefixes: Option<Vec<String>>,
}

impl Default for VirtualConfig {
    fn default() -> Self {
        Self {
            limits: zv::ReadLimits::default()
                .with_max_kerchunk_manifest_bytes(MAX_KERCHUNK_MANIFEST_BYTES),
            allowed_url_prefixes: None,
        }
    }
}

impl VirtualConfig {
    /// Endpoint policy for external targets.
    ///
    /// Without an allowlist every remote target is allowed (transport-level SSRF guards still
    /// apply) and local stores may name local targets; remote stores never reach local targets.
    /// With an allowlist, remote targets must match a URL prefix and local targets must lie under
    /// a filesystem prefix from the same list.
    pub(crate) fn endpoint_policy(&self) -> zv::EndpointPolicy {
        let policy = zv::EndpointPolicy::default();
        let Some(prefixes) = &self.allowed_url_prefixes else {
            return policy
                .remote_targets(zv::RemoteTargets::Unrestricted)
                .local_targets(zv::LocalTargets::AnyPath);
        };
        let mut remote = Vec::new();
        let mut local = Vec::new();
        for raw in prefixes {
            if let Some(path) = raw.strip_prefix("file://") {
                local.push(path.to_string());
            } else if cogzilla_rt::uri::is_remote_uri(raw) {
                match zv::UrlPrefix::new(raw.as_str()) {
                    Ok(p) => remote.push(p),
    #[allow(unused_variables)]
                    Err(err) => {
                        crate::trace_warn!(prefix = %raw, error = %err, "ignoring invalid allowlist prefix");
                    }
                }
            } else {
                local.push(raw.clone());
            }
        }
        policy
            .remote_targets(zv::RemoteTargets::Prefixes(remote))
            .local_targets(zv::LocalTargets::Under(local))
    }
}

/// Build a [`VirtualConfig`] from environment-style lookups.
pub(crate) fn virtual_config_from_lookup(get: &dyn Fn(&str) -> Option<String>) -> VirtualConfig {
    let mut config = VirtualConfig::default();
    if let Some(raw) = get(MAX_MANIFEST_BYTES_ENV) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            match trimmed.parse::<usize>() {
                Ok(n) if (MIN_MANIFEST_BYTES..=MAX_MANIFEST_BYTES_CEILING).contains(&n) => {
                    config.limits = config.limits.with_max_manifest_bytes(n);
                }
                _ => {
                    crate::trace_warn!(
                    var = MAX_MANIFEST_BYTES_ENV,
                    raw = %raw,
                    default = config.limits.max_manifest_bytes(),
                    "invalid environment variable (expected integer in 1024..=536870912; using default)"
                    );
                }
            }
        }
    }
    if let Some(raw) = get(ALLOWED_URL_PREFIXES_ENV) {
        let prefixes: Vec<String> = raw
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        if !prefixes.is_empty() {
            config.allowed_url_prefixes = Some(prefixes);
        }
    }
    config
}

/// Process-wide [`VirtualConfig`] derived (once) from the environment.
pub(crate) fn virtual_config() -> &'static VirtualConfig {
    static CONFIG: std::sync::OnceLock<VirtualConfig> = std::sync::OnceLock::new();
    CONFIG.get_or_init(|| virtual_config_from_lookup(&|k| std::env::var(k).ok()))
}

// ---------------------------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------------------------

/// A native [`ZarrError`] carried opaquely through `zarr_virtual::Error::backend`.
#[derive(Debug)]
struct Carried(Mutex<Option<ZarrError>>);

impl std::fmt::Display for Carried {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0.lock() {
            Ok(guard) => match guard.as_ref() {
                Some(err) => err.fmt(f),
                None => f.write_str("backing store error"),
            },
            Err(_) => f.write_str("backing store error"),
        }
    }
}

impl std::error::Error for Carried {}

/// Parse the `(observed)` and `(cap)` figures out of a `zarr-virtual` limit message
/// (`"<what> (<observed>) exceeds the configured limit (<cap>)"`).
fn limit_figures(message: &str) -> Option<(usize, usize)> {
    let mut nums = message.split('(').skip(1).filter_map(|part| {
        part.split(')')
            .next()
            .and_then(|n| n.trim().parse::<usize>().ok())
    });
    Some((nums.next()?, nums.next()?))
}

impl From<zv::Error> for ZarrError {
    fn from(err: zv::Error) -> Self {
        let key = err.key().unwrap_or_default().to_string();
        let detail = err.to_string();
        match err.kind() {
            ErrorKind::Backend => {
                let carried = std::error::Error::source(&err)
                    .and_then(|src| src.downcast_ref::<Carried>())
                    .and_then(|c| c.0.lock().ok().and_then(|mut g| g.take()));
                match carried {
                    Some(native) => native,
                    None => Self::Io { key, message: detail },
                }
            }
            ErrorKind::InvalidMetadata => Self::BadField {
                field: "virtual manifest",
                detail,
            },
            ErrorKind::Unsupported => Self::UnsupportedOperation { detail },
            ErrorKind::NotAZarrStore => Self::NotAZarrStore {
                searched: "zarr.json, .zgroup, .zarray",
            },
            ErrorKind::NotFound => Self::NotFound { key },
            ErrorKind::InvalidInput => Self::InvalidSelection { detail },
            ErrorKind::Forbidden => Self::Forbidden(if key.is_empty() { detail } else { key }),
            ErrorKind::LimitExceeded => match limit_figures(err.message()) {
                Some((bytes, cap)) => Self::ChunkTooLarge {
                    chunk_key: key,
                    bytes,
                    cap,
                },
                None => Self::Io { key, message: detail },
            },
            ErrorKind::SourceChanged => Self::SourceChanged { key },
            _ => Self::Io { key, message: detail },
        }
    }
}

/// Convert a `cogzilla-zarr` error raised while reading `key` into a `zarr-virtual` error.
///
/// Kinds `zarr-virtual` acts on (`SourceChanged`, `Forbidden`, `LimitExceeded`, `Unsupported`,
/// `NotFound`) are mapped structurally; everything else (HTTP refusals, timeouts, cancellation, ...)
/// is carried opaquely and recovered by `From<zarr_virtual::Error> for ZarrError`.
pub(crate) fn to_virtual_error(key: &str, err: ZarrError) -> zv::Error {
    match err {
        ZarrError::SourceChanged { key } => {
            zv::Error::new(ErrorKind::SourceChanged, "source object changed").with_key(key)
        }
        ZarrError::Forbidden(uri) => {
            zv::Error::new(ErrorKind::Forbidden, "target refused by endpoint policy").with_key(uri)
        }
        ZarrError::ChunkTooLarge {
            chunk_key,
            bytes,
            cap,
        } => zv::Error::new(
            ErrorKind::LimitExceeded,
            format!("read size in bytes ({bytes}) exceeds the configured limit ({cap})"),
        )
        .with_key(chunk_key),
        ZarrError::UnsupportedOperation { detail } => {
            zv::Error::new(ErrorKind::Unsupported, detail).with_key(key)
        }
        ZarrError::NotFound { key } => {
            zv::Error::new(ErrorKind::NotFound, "object not found").with_key(key)
        }
        other => zv::Error::backend(key, Carried(Mutex::new(Some(other)))),
    }
}

fn zv_range(key: &str, offset: u64, len: u64) -> Result<zv::ByteRange, ZarrError> {
    zv::ByteRange::new(offset, len).map_err(|_| ZarrError::Codec {
        codec: "byte_range".into(),
        chunk_key: key.to_string(),
        detail: format!("byte range {offset}+{len} overflows u64"),
    })
}

fn zv_ranges(key: &str, ranges: &[(u64, u64)]) -> Result<Vec<zv::ByteRange>, ZarrError> {
    ranges
        .iter()
        .map(|&(offset, len)| zv_range(key, offset, len))
        .collect()
}

fn too_large(key: &str, len: usize, cap: u64) -> zv::Error {
    zv::Error::new(
        ErrorKind::LimitExceeded,
        format!("read size in bytes ({len}) exceeds the configured limit ({cap})"),
    )
    .with_key(key)
}

fn check_max_bytes(key: &str, bytes: &[u8], max: Option<u64>) -> Result<(), zv::Error> {
    match max {
        Some(cap) if bytes.len() as u64 > cap => Err(too_large(key, bytes.len(), cap)),
        _ => Ok(()),
    }
}

fn all_present(parts: Vec<Option<Vec<u8>>>) -> Option<Vec<Bytes>> {
    parts.into_iter().map(|p| p.map(Bytes::from)).collect()
}

fn origin_of(remote: bool) -> Origin {
    if remote { Origin::Remote } else { Origin::Local }
}

// ---------------------------------------------------------------------------------------------
// cogzilla ZarrStore -> zarr_virtual::Store
// ---------------------------------------------------------------------------------------------

/// Presents a `cogzilla-zarr` [`ZarrStore`] (behind any pointer: `Arc<S>`, `&dyn ZarrStore`, ...)
/// as a `zarr_virtual::Store`.
pub struct ZvBacking<P>(pub P);

impl<P> std::fmt::Debug for ZvBacking<P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ZvBacking(..)")
    }
}

impl<P> ZvBacking<P>
where
    P: std::ops::Deref,
    P::Target: ZarrStore,
{
    async fn read(&self, key: &str, opts: GetOptions<'_>) -> Result<Option<GetResult>, ZarrError> {
        let store = &*self.0;
        let res = match opts.range {
            None => store
                .get(key)
                .await?
                .map(|b| {
                    let total = b.len() as u64;
                    GetResult::new(b).with_total_size(total)
                }),
            Some(GetRange::Bounded(r)) => match opts.if_match {
                Some(v) => store
                    .get_range_validated(key, r.offset(), r.end(), Some(v))
                    .await?
                    .map(|b| GetResult::new(b).with_validator(v)),
                None => store
                    .get_range_with_validator(key, r.offset(), r.end())
                    .await?
                    .map(|(b, validator)| {
                        let res = GetResult::new(b);
                        match validator {
                            Some(v) => res.with_validator(v),
                            None => res,
                        }
                    }),
            },
            Some(GetRange::Suffix(n)) => {
                let Some((raw, total, validator)) =
                    store.get_suffix_with_size_and_validator(key, n).await?
                else {
                    return Ok(None);
                };
                if let (Some(want), Some(got)) = (opts.if_match, validator.as_deref())
                    && want != got
                {
                    return Err(ZarrError::SourceChanged {
                        key: key.to_string(),
                    });
                }
                let res = GetResult::new(raw).with_total_size(total);
                Some(match validator {
                    Some(v) => res.with_validator(v),
                    None => res,
                })
            }
        };
        Ok(res)
    }

    async fn read_external(
        &self,
        uri: &str,
        opts: GetOptions<'_>,
    ) -> Result<Option<GetResult>, ZarrError> {
        let store = &*self.0;
        match opts.range {
            None => {
                let cap = opts
                    .max_bytes
                    .map_or(usize::MAX, |m| usize::try_from(m).unwrap_or(usize::MAX));
                Ok(store.get_external_object(uri, cap).await?.map(|b| {
                    let total = b.len() as u64;
                    GetResult::new(b).with_total_size(total)
                }))
            }
            Some(GetRange::Bounded(r)) => {
                let mut parts = store
                    .get_external_ranges(uri, &[(r.offset(), r.len())])
                    .await?;
                Ok(parts.pop().flatten().map(GetResult::new))
            }
            Some(GetRange::Suffix(n)) => {
                store.check_external_uri(uri)?;
                Ok(store
                    .get_suffix_with_size(uri, n)
                    .await?
                    .map(|(raw, total)| GetResult::new(raw).with_total_size(total)))
            }
        }
    }
}

impl<P> zv::Store for ZvBacking<P>
where
    P: std::ops::Deref + zv::MaybeSend + zv::MaybeSync,
    P::Target: ZarrStore,
{
    fn get<'a>(&'a self, key: &'a str, opts: GetOptions<'a>) -> StoreFuture<'a, Option<GetResult>> {
        Box::pin(async move {
            let res = self
                .read(key, opts)
                .await
                .map_err(|e| to_virtual_error(key, e))?;
            if let Some(r) = &res {
                check_max_bytes(key, &r.bytes, opts.max_bytes)?;
            }
            Ok(res)
        })
    }

    fn origin(&self) -> Origin {
        origin_of(self.0.is_remote_store())
    }

    fn get_ranges<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [zv::ByteRange],
        opts: GetOptions<'a>,
    ) -> StoreFuture<'a, Option<Vec<Bytes>>> {
        Box::pin(async move {
            let pairs: Vec<(u64, u64)> = ranges.iter().map(|r| (r.offset(), r.len())).collect();
            let parts = self
                .0
                .get_ranges_for_key_validated(key, &pairs, opts.if_match)
                .await
                .map_err(|e| to_virtual_error(key, e))?;
            Ok(all_present(parts))
        })
    }

    fn list_dir<'a>(&'a self, prefix: &'a str) -> StoreFuture<'a, Option<Vec<String>>> {
        Box::pin(async move {
            self.0
                .list_dir(prefix)
                .await
                .map_err(|e| to_virtual_error(prefix, e))
        })
    }

    fn get_external<'a>(
        &'a self,
        uri: &'a zv::AuthorizedUri,
        opts: GetOptions<'a>,
    ) -> StoreFuture<'a, Option<GetResult>> {
        Box::pin(async move {
            let key = uri.as_str();
            let res = self
                .read_external(key, opts)
                .await
                .map_err(|e| to_virtual_error(key, e))?;
            if let Some(r) = &res {
                check_max_bytes(key, &r.bytes, opts.max_bytes)?;
            }
            Ok(res)
        })
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a zv::AuthorizedUri,
        ranges: &'a [zv::ByteRange],
    ) -> StoreFuture<'a, Option<Vec<Bytes>>> {
        Box::pin(async move {
            let key = uri.as_str();
            let pairs: Vec<(u64, u64)> = ranges.iter().map(|r| (r.offset(), r.len())).collect();
            let parts = self
                .0
                .get_external_ranges(key, &pairs)
                .await
                .map_err(|e| to_virtual_error(key, e))?;
            Ok(all_present(parts))
        })
    }
}

/// [`ZvBacking`] whose `list_dir` lists leaf objects too (through
/// [`ZarrStore::list_prefix_objects`]), as Icechunk branch resolution needs the sequence files
/// under `refs/branch.<name>/` while `ZarrStore::list_dir` reports sub-directories only.
pub(crate) struct ObjectListing<P>(pub(crate) ZvBacking<P>);

/// Cap on objects listed under one Icechunk ref directory.
const MAX_REF_LISTING: usize = 1000;

impl<P> zv::Store for ObjectListing<P>
where
    P: std::ops::Deref + zv::MaybeSend + zv::MaybeSync,
    P::Target: ZarrStore,
{
    fn get<'a>(&'a self, key: &'a str, opts: GetOptions<'a>) -> StoreFuture<'a, Option<GetResult>> {
        self.0.get(key, opts)
    }

    fn origin(&self) -> Origin {
        self.0.origin()
    }

    fn get_ranges<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [zv::ByteRange],
        opts: GetOptions<'a>,
    ) -> StoreFuture<'a, Option<Vec<Bytes>>> {
        self.0.get_ranges(key, ranges, opts)
    }

    fn list_dir<'a>(&'a self, prefix: &'a str) -> StoreFuture<'a, Option<Vec<String>>> {
        Box::pin(async move {
            let dir = format!("{}/", prefix.trim_end_matches('/'));
            let listed = self
                .0
                .0
                .list_prefix_objects(&dir, MAX_REF_LISTING)
                .await
                .map_err(|e| to_virtual_error(prefix, e))?;
            Ok(listed.map(|names| {
                let children: std::collections::BTreeSet<String> = names
                    .iter()
                    .filter_map(|n| n.split('/').next().filter(|c| !c.is_empty()))
                    .map(str::to_string)
                    .collect();
                children.into_iter().collect()
            }))
        })
    }
}

// ---------------------------------------------------------------------------------------------
// zarr_virtual store -> cogzilla ZarrStore
// ---------------------------------------------------------------------------------------------

fn from_virtual_location(loc: zv::ChunkLocation) -> Option<ChunkLocation> {
    Some(match loc {
        zv::ChunkLocation::Inline(b) => ChunkLocation::Inline(b.to_vec()),
        zv::ChunkLocation::Store { key, range: None } => ChunkLocation::StoreKey(key),
        zv::ChunkLocation::Store {
            key,
            range: Some(r),
        } => ChunkLocation::StoreKey(format!(
            "{NATIVE_SLICE_PREFIX}{}/{}/{key}",
            r.offset(),
            r.len()
        )),
        zv::ChunkLocation::External { uri, range: None } => ChunkLocation::WholeObject { uri },
        zv::ChunkLocation::External {
            uri,
            range: Some(r),
        } => ChunkLocation::ByteRange {
            uri,
            offset: r.offset(),
            length: r.len(),
        },
        _ => return None,
    })
}

fn chunk_target(loc: zv::ChunkLocation) -> Option<ChunkTarget> {
    Some(match loc {
        zv::ChunkLocation::Inline(b) => ChunkTarget::Inline(b.to_vec()),
        zv::ChunkLocation::Store { key, range: None } => ChunkTarget::StoreKey(key),
        zv::ChunkLocation::Store {
            key,
            range: Some(r),
        } => ChunkTarget::StoreByteRange {
            key,
            offset: r.offset(),
            length: r.len(),
        },
        zv::ChunkLocation::External { uri, range: None } => {
            ChunkTarget::ExternalWholeObject { uri }
        }
        zv::ChunkLocation::External {
            uri,
            range: Some(r),
        } => ChunkTarget::ExternalByteRange {
            uri,
            offset: r.offset(),
            length: r.len(),
        },
        _ => return None,
    })
}

/// Parse a synthetic native-slice key back into `(offset, length, store_key)`.
fn parse_native_slice(key: &str) -> Option<(u64, u64, &str)> {
    let rest = key.strip_prefix(NATIVE_SLICE_PREFIX)?;
    let (offset, rest) = rest.split_once('/')?;
    let (length, store_key) = rest.split_once('/')?;
    Some((offset.parse().ok()?, length.parse().ok()?, store_key))
}

/// A `zarr-virtual` store exposed as a `cogzilla-zarr` [`ZarrStore`].
///
/// Reads are resolved by `zarr-virtual` (manifest lookup, endpoint policy, size limits), moving
/// bytes through the backing `B`. Decoded-chunk cache hooks are forwarded to `B`.
pub struct Bridged<Z, B: ?Sized> {
    pub(crate) zv: Arc<Z>,
    pub(crate) backing: Arc<B>,
    /// `backing` as a trait object, for the shared resolved-read helpers.
    inner: Arc<dyn ZarrStore>,
    pub(crate) hierarchy: Option<Arc<ZarrHierarchy>>,
    /// Prefix namespacing decoded-chunk cache keys (Icechunk: snapshot id + config fingerprint),
    /// so a revoked config or different snapshot never hits another revision's cached chunks.
    pub(crate) cache_scope: Option<String>,
    policy: zv::EndpointPolicy,
    max_chunk_bytes: usize,
}

impl<Z, B: ?Sized> std::fmt::Debug for Bridged<Z, B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bridged").finish_non_exhaustive()
    }
}

impl<Z, B> Bridged<Z, B>
where
    Z: zv::Store + zv::ChunkResolver + 'static,
    B: ZarrStore + ?Sized + 'static,
{
    pub(crate) fn new(
        zv: Arc<Z>,
        backing: Arc<B>,
        inner: Arc<dyn ZarrStore>,
        hierarchy: Option<Arc<ZarrHierarchy>>,
        cache_scope: Option<String>,
        config: &VirtualConfig,
    ) -> Self {
        Self {
            zv,
            backing,
            inner,
            hierarchy,
            cache_scope,
            policy: config.endpoint_policy(),
            max_chunk_bytes: config.limits.max_chunk_bytes(),
        }
    }

    fn scoped_key(&self, key: &str) -> String {
        match &self.cache_scope {
            Some(scope) => format!("{scope}/{key}"),
            None => key.to_string(),
        }
    }

    fn origin(&self) -> Origin {
        origin_of(self.backing.is_remote_store())
    }

    fn authorize(&self, uri: &str) -> Result<zv::AuthorizedUri, ZarrError> {
        Ok(self.policy.authorize(self.origin(), uri)?)
    }

    /// Resolve `key` for the shared resolved-read helpers (`impl_resolved_reads!`).
    ///
    /// Keys the manifest does not resolve fall back to `zarr-virtual`'s own read (synthesised
    /// metadata documents), and are holes otherwise.
    #[allow(clippy::type_complexity)]
    fn prepare_read<'a>(
        &'a self,
        key: &'a str,
    ) -> (
        &'a dyn ZarrStore,
        &'a str,
        impl std::future::Future<Output = Result<Option<ChunkTarget>, ZarrError>> + 'a,
    ) {
        (&*self.inner, key, async move {
            if let Some(loc) = self.zv.resolve(key).await? {
                return Ok(chunk_target(loc));
            }
            Ok(self
                .zv
                .get(key, GetOptions::default())
                .await?
                .map(|r| ChunkTarget::Inline(r.bytes.to_vec())))
        })
    }
}

impl<Z, B> VirtualChunkResolver for Bridged<Z, B>
where
    Z: zv::Store + zv::ChunkResolver + 'static,
    B: ZarrStore + ?Sized + 'static,
{
    fn resolve_chunk<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<ChunkLocation>, ZarrError>> {
        Box::pin(async move {
            Ok(self
                .zv
                .resolve(key)
                .await?
                .and_then(from_virtual_location))
        })
    }

    fn resolve_chunks<'a>(
        &'a self,
        keys: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Option<ChunkLocation>>, ZarrError>> {
        Box::pin(async move {
            Ok(self
                .zv
                .resolve_many(keys)
                .await?
                .into_iter()
                .map(|loc| loc.and_then(from_virtual_location))
                .collect())
        })
    }
}

impl<Z, B> ZarrStore for Bridged<Z, B>
where
    Z: zv::Store + zv::ChunkResolver + 'static,
    B: ZarrStore + ?Sized + 'static,
{
    crate::impl_resolved_reads!();

    /// Read an already-resolved store key straight from the backing store. Icechunk native
    /// chunks resolve to synthetic `__icechunk_native__/<offset>/<length>/<key>` keys naming a
    /// slice of a content-addressed `chunks/<id>` object.
    fn get_resolved_store_key<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        Box::pin(async move {
            let Some((offset, length, store_key)) = parse_native_slice(key) else {
                return self.backing.get(key).await;
            };
            if length > self.max_chunk_bytes as u64 {
                return Err(ZarrError::ChunkTooLarge {
                    chunk_key: key.to_string(),
                    bytes: usize::try_from(length).unwrap_or(usize::MAX),
                    cap: self.max_chunk_bytes,
                });
            }
            let end = zv_range(key, offset, length)?.end();
            match self.backing.get_range(store_key, offset, end).await? {
                Some(raw) if raw.len() as u64 == length => Ok(Some(raw)),
                Some(raw) => Err(ZarrError::UpstreamError {
                    key: key.to_string(),
                    detail: format!(
                        "store returned {} bytes for a {length}-byte chunk slice of {store_key:?}",
                        raw.len()
                    ),
                }),
                None => Err(ZarrError::UpstreamError {
                    key: key.to_string(),
                    detail: format!("chunk object {store_key:?} does not exist"),
                }),
            }
        })
    }

    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        Box::pin(async move { Ok(self.zv.list_dir(prefix).await?) })
    }

    fn list_prefix_objects<'a>(
        &'a self,
        prefix: &'a str,
        max_keys: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        self.backing.list_prefix_objects(prefix, max_keys)
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        Box::pin(async move {
            let auth = self.authorize(uri)?;
            let wanted = zv_ranges(uri, ranges)?;
            Ok(match self.zv.get_external_ranges(&auth, &wanted).await? {
                Some(parts) => parts.into_iter().map(|b| Some(b.to_vec())).collect(),
                None => vec![None; ranges.len()],
            })
        })
    }

    fn get_external_object<'a>(
        &'a self,
        uri: &'a str,
        max_bytes: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        Box::pin(async move {
            let auth = self.authorize(uri)?;
            let opts = GetOptions::default().with_max_bytes(max_bytes as u64);
            Ok(self
                .zv
                .get_external(&auth, opts)
                .await?
                .map(|r| r.bytes.to_vec()))
        })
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

    fn virtual_resolver(&self) -> Option<&dyn VirtualChunkResolver> {
        Some(self)
    }

    fn is_remote_store(&self) -> bool {
        self.backing.is_remote_store()
    }

    fn check_external_uri(&self, uri: &str) -> Result<(), ZarrError> {
        self.authorize(uri).map(drop)
    }
}

#[cfg(test)]
mod tests;
