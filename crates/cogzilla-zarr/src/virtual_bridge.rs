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
use zv::{ErrorKind, GetOptions, GetRange, GetResult, Origin, Store as _};

use crate::store::{BoxFuture, ChunkLocation, VirtualChunkResolver, ZarrStore};
use crate::store::{ExternalRead, RangeWithValidator, SuffixWithSize, SuffixWithSizeAndValidator};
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
        if prefixes.is_empty() {
            crate::trace_warn!(
                var = ALLOWED_URL_PREFIXES_ENV,
                "empty allowlist denies all external Zarr targets"
            );
        }
        config.allowed_url_prefixes = Some(prefixes);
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
                    None => Self::Io {
                        key,
                        message: detail,
                    },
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
            ErrorKind::LimitExceeded => match err.limit_exceeded() {
                Some((bytes, cap)) => Self::ChunkTooLarge {
                    chunk_key: key,
                    bytes: usize::try_from(bytes).unwrap_or(usize::MAX),
                    cap: usize::try_from(cap).unwrap_or(usize::MAX),
                },
                None => Self::Io {
                    key,
                    message: detail,
                },
            },
            ErrorKind::SourceChanged => Self::SourceChanged { key },
            _ => Self::Io {
                key,
                message: detail,
            },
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
        } => zv::Error::limit("read size in bytes", bytes as u64, cap as u64).with_key(chunk_key),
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
    zv::ByteRange::from_offset_len(offset, len).map_err(|_| ZarrError::Codec {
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

fn too_large(key: &str, len: u64, cap: u64) -> zv::Error {
    zv::Error::limit("read size in bytes", len, cap).with_key(key)
}

fn check_max_bytes(key: &str, bytes: &[u8], max: Option<u64>) -> Result<(), zv::Error> {
    match max {
        Some(cap) if bytes.len() as u64 > cap => Err(too_large(key, bytes.len() as u64, cap)),
        _ => Ok(()),
    }
}

fn checked_parts(
    key: &str,
    parts: Vec<Option<Vec<u8>>>,
    max: Option<u64>,
) -> Result<Option<Vec<Bytes>>, zv::Error> {
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        let Some(bytes) = part else { return Ok(None) };
        check_max_bytes(key, &bytes, max)?;
        out.push(Bytes::from(bytes));
    }
    Ok(Some(out))
}

fn origin_of(remote: bool) -> Origin {
    if remote {
        Origin::Remote
    } else {
        Origin::Local
    }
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
        let result = match opts.range {
            None => store.get_with_validator(key).await?.map(|(b, v)| {
                let total = b.len() as u64;
                (GetResult::new(b).with_total_size(total), v)
            }),
            Some(GetRange::Bounded(r)) => match opts.if_match {
                Some(v) => store
                    .get_range_validated(key, r.start(), r.end(), Some(v))
                    .await?
                    .map(|b| (GetResult::new(b), Some(v.to_string()))),
                None => store
                    .get_range_with_validator(key, r.start(), r.end())
                    .await?
                    .map(|(b, v)| (GetResult::new(b), v)),
            },
            Some(GetRange::Suffix(n)) => store
                .get_suffix_with_size_and_validator(key, n)
                .await?
                .map(|(b, total, v)| (GetResult::new(b).with_total_size(total), v)),
        };
        result
            .map(|(r, v)| checked_result(key, opts, r, v, None))
            .transpose()
    }

    async fn read_external(
        &self,
        uri: &str,
        opts: GetOptions<'_>,
    ) -> Result<Option<GetResult>, ZarrError> {
        let request = match opts.range {
            None => ExternalRead::Whole {
                max_bytes: opts
                    .max_bytes
                    .map_or(usize::MAX, |m| usize::try_from(m).unwrap_or(usize::MAX)),
            },
            Some(GetRange::Bounded(r)) => ExternalRead::Range {
                offset: r.start(),
                len: r.len(),
            },
            Some(GetRange::Suffix(n)) => ExternalRead::Suffix(n),
        };
        let Some(response) = self.0.get_external_with_validator(uri, request).await? else {
            return Ok(None);
        };
        let mut result = GetResult::new(response.bytes);
        result.total_size = response.total_size;
        checked_result(
            uri,
            opts,
            result,
            response.validator,
            response.last_modified_secs,
        )
        .map(Some)
    }
}

fn checked_result(
    key: &str,
    opts: GetOptions<'_>,
    mut result: GetResult,
    validator: Option<String>,
    last_modified_secs: Option<u64>,
) -> Result<GetResult, ZarrError> {
    if opts.if_match.is_some() && opts.if_match != validator.as_deref() {
        return Err(ZarrError::SourceChanged {
            key: key.to_string(),
        });
    }
    if let Some(limit) = opts.if_unmodified_since
        && last_modified_secs.is_none_or(|modified| modified > limit)
    {
        return Err(ZarrError::SourceChanged {
            key: key.to_string(),
        });
    }
    result.validator = validator;
    Ok(result)
}

async fn collect_ranges<F, Fut>(
    key: &str,
    ranges: &[zv::ByteRange],
    read_one: F,
) -> Result<Option<Vec<Bytes>>, zv::Error>
where
    F: Fn(zv::ByteRange) -> Fut,
    Fut: std::future::Future<Output = Result<Option<GetResult>, zv::Error>>,
{
    use futures_util::stream::{self, StreamExt as _, TryStreamExt as _};
    // Index rather than iterate `ranges` so the future stays `Send` (rust-lang/rust#102211).
    let results: Vec<Option<GetResult>> = stream::iter(0..ranges.len())
        .map(|i| read_one(ranges[i]))
        .buffered(4)
        .try_collect()
        .await?;
    let mut parts = Vec::with_capacity(results.len());
    for (res, range) in results.into_iter().zip(ranges) {
        let Some(res) = res else {
            return Ok(None);
        };
        if res.bytes.len() as u64 != range.len() {
            return Err(zv::Error::new(
                ErrorKind::Backend,
                format!(
                    "store returned {} bytes for a {}-byte range",
                    res.bytes.len(),
                    range.len()
                ),
            )
            .with_key(key));
        }
        parts.push(res.bytes);
    }
    Ok(Some(parts))
}

impl<P> zv::Store for ZvBacking<P>
where
    P: std::ops::Deref + zv::MaybeSend + zv::MaybeSync,
    P::Target: ZarrStore,
{
    async fn get(&self, key: &str, opts: GetOptions<'_>) -> Result<Option<GetResult>, zv::Error> {
        let res = self
            .read(key, opts)
            .await
            .map_err(|e| to_virtual_error(key, e))?;
        if let Some(r) = &res {
            check_max_bytes(key, &r.bytes, opts.max_bytes)?;
        }
        Ok(res)
    }

    fn origin(&self) -> Origin {
        origin_of(self.0.has_remote_origin())
    }

    async fn get_ranges(
        &self,
        key: &str,
        ranges: &[zv::ByteRange],
        opts: GetOptions<'_>,
    ) -> Result<Option<Vec<Bytes>>, zv::Error> {
        if let Some(cap) = opts.max_bytes
            && let Some(range) = ranges.iter().find(|r| r.len() > cap)
        {
            return Err(too_large(key, range.len(), cap));
        }
        // `get_ranges_for_key_validated` only checks `if_match`; delegate `if_unmodified_since`
        // to `get` (note `read` currently has no `last_modified_secs`, so store-key reads with
        // `if_unmodified_since` fail closed with `SourceChanged`).
        if opts.if_unmodified_since.is_some() {
            return collect_ranges(key, ranges, |range| {
                self.get(key, opts.with_range(GetRange::Bounded(range)))
            })
            .await;
        }
        let pairs: Vec<(u64, u64)> = ranges.iter().map(|r| (r.start(), r.len())).collect();
        let parts = self
            .0
            .get_ranges_for_key_validated(key, &pairs, opts.if_match)
            .await
            .map_err(|e| to_virtual_error(key, e))?;
        checked_parts(key, parts, opts.max_bytes)
    }

    async fn list_dir(&self, prefix: &str) -> Result<Option<Vec<String>>, zv::Error> {
        self.0
            .list_dir(prefix)
            .await
            .map_err(|e| to_virtual_error(prefix, e))
    }

    async fn get_external(
        &self,
        uri: &zv::AuthorizedUri,
        opts: GetOptions<'_>,
    ) -> Result<Option<GetResult>, zv::Error> {
        let key = uri.as_str();
        let res = self
            .read_external(key, opts)
            .await
            .map_err(|e| to_virtual_error(key, e))?;
        if let Some(r) = &res {
            check_max_bytes(key, &r.bytes, opts.max_bytes)?;
        }
        Ok(res)
    }

    async fn get_external_ranges(
        &self,
        uri: &zv::AuthorizedUri,
        ranges: &[zv::ByteRange],
        opts: GetOptions<'_>,
    ) -> Result<Option<Vec<Bytes>>, zv::Error> {
        let key = uri.as_str();
        // A byte limit applies per range. Keep the coalesced read for unpinned requests.
        if let Some(cap) = opts.max_bytes
            && let Some(range) = ranges.iter().find(|r| r.len() > cap)
        {
            return Err(too_large(key, range.len(), cap));
        }
        // Only the single-object transport returns validators; match zarr-virtual's 4-way fanout.
        if opts.if_match.is_some() || opts.if_unmodified_since.is_some() {
            return collect_ranges(key, ranges, |range| {
                self.get_external(uri, opts.with_range(GetRange::Bounded(range)))
            })
            .await;
        }
        let pairs: Vec<(u64, u64)> = ranges.iter().map(|r| (r.start(), r.len())).collect();
        let parts = self
            .0
            .get_external_ranges(key, &pairs)
            .await
            .map_err(|e| to_virtual_error(key, e))?;
        checked_parts(key, parts, opts.max_bytes)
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
    async fn get(&self, key: &str, opts: GetOptions<'_>) -> Result<Option<GetResult>, zv::Error> {
        self.0.get(key, opts).await
    }

    fn origin(&self) -> Origin {
        self.0.origin()
    }

    async fn get_ranges(
        &self,
        key: &str,
        ranges: &[zv::ByteRange],
        opts: GetOptions<'_>,
    ) -> Result<Option<Vec<Bytes>>, zv::Error> {
        self.0.get_ranges(key, ranges, opts).await
    }

    async fn list_dir(&self, prefix: &str) -> Result<Option<Vec<String>>, zv::Error> {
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
    }
}

// ---------------------------------------------------------------------------------------------
// zarr_virtual store -> cogzilla ZarrStore
// ---------------------------------------------------------------------------------------------

fn from_virtual_location(loc: zv::ChunkLocation) -> Option<ChunkLocation> {
    Some(match loc {
        zv::ChunkLocation::Inline(b) => ChunkLocation::Inline(Vec::from(b)),
        zv::ChunkLocation::Store { key, range: None } => ChunkLocation::StoreKey(key.to_string()),
        zv::ChunkLocation::Store {
            key,
            range: Some(r),
        } => ChunkLocation::StoreKey(format!(
            "{NATIVE_SLICE_PREFIX}{}/{}/{key}",
            r.start(),
            r.len()
        )),
        zv::ChunkLocation::External { uri, range: None } => ChunkLocation::WholeObject { uri },
        zv::ChunkLocation::External {
            uri,
            range: Some(r),
        } => ChunkLocation::ByteRange {
            uri,
            offset: r.start(),
            length: r.len(),
        },
        _ => return None,
    })
}

fn chunk_target(loc: zv::ChunkLocation) -> Option<ChunkTarget> {
    Some(match loc {
        zv::ChunkLocation::Inline(b) => ChunkTarget::Inline(Vec::from(b)),
        zv::ChunkLocation::Store { key, range: None } => ChunkTarget::StoreKey(key.to_string()),
        zv::ChunkLocation::Store {
            key,
            range: Some(r),
        } => ChunkTarget::StoreByteRange {
            key: key.to_string(),
            offset: r.start(),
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
            offset: r.start(),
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

/// Kerchunk can use the shared whole-object and range caches directly. Icechunk
/// conditions are private to zarr-virtual and must travel with the logical key.
pub(crate) enum ReadPath<Z> {
    Resolved(Arc<dyn ZarrStore>),
    Manifest(ManifestReader<Z>),
}

pub(crate) struct ManifestReader<Z>(pub(crate) Arc<Z>);

impl<Z: zv::Store> ManifestReader<Z> {
    async fn read_range(
        &self,
        key: &str,
        start: u64,
        end: u64,
        validator: Option<&str>,
    ) -> Result<Option<RangeWithValidator>, ZarrError> {
        let len = end.checked_sub(start).ok_or_else(|| ZarrError::Io {
            key: key.to_string(),
            message: format!("invalid byte range {start}..{end}"),
        })?;
        let mut opts = GetOptions::default().with_bounded_range(start, len)?;
        opts.if_match = validator;
        Ok(self
            .0
            .get(key, opts)
            .await?
            .map(|r| (r.bytes.into(), r.validator)))
    }
}

impl<Z: zv::Store> ZarrStore for ManifestReader<Z> {
    // ChunkResolver::resolve exposes locations only. Going through Store keeps
    // manifest-level conditions attached to each logical read.
    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        Box::pin(async move { Ok(self.get_with_validator(key).await?.map(|(b, _)| b)) })
    }

    fn get_with_validator<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<RangeWithValidator>, ZarrError>> {
        Box::pin(async move {
            Ok(self
                .0
                .get(key, GetOptions::default())
                .await?
                .map(|r| (r.bytes.into(), r.validator)))
        })
    }

    fn get_range<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.get_range_validated(key, start, end, None)
    }

    fn get_range_with_validator<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<RangeWithValidator>, ZarrError>> {
        Box::pin(self.read_range(key, start, end, None))
    }

    fn get_range_validated<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
        validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        Box::pin(async move {
            Ok(self
                .read_range(key, start, end, validator)
                .await?
                .map(|(b, _)| b))
        })
    }

    fn size<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<u64>, ZarrError>> {
        Box::pin(async move { Ok(self.get_suffix_with_size(key, 0).await?.map(|(_, n)| n)) })
    }

    fn get_suffix_with_size<'a>(
        &'a self,
        key: &'a str,
        n: u64,
    ) -> BoxFuture<'a, Result<Option<SuffixWithSize>, ZarrError>> {
        Box::pin(async move {
            Ok(self
                .get_suffix_with_size_and_validator(key, n)
                .await?
                .map(|(b, size, _)| (b, size)))
        })
    }

    fn get_suffix_with_size_and_validator<'a>(
        &'a self,
        key: &'a str,
        n: u64,
    ) -> BoxFuture<'a, Result<Option<SuffixWithSizeAndValidator>, ZarrError>> {
        Box::pin(async move {
            let opts = GetOptions::default().with_range(GetRange::Suffix(n));
            let Some(r) = self.0.get(key, opts).await? else {
                return Ok(None);
            };
            let total = r.total_size.ok_or_else(|| ZarrError::UpstreamError {
                key: key.to_string(),
                detail: "missing suffix object size".into(),
            })?;
            Ok(Some((r.bytes.into(), total, r.validator)))
        })
    }

    fn get_ranges_for_key<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        self.get_ranges_for_key_validated(key, ranges, None)
    }

    fn get_ranges_for_key_validated<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [(u64, u64)],
        validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        Box::pin(async move {
            let mut opts = GetOptions::default();
            opts.if_match = validator;
            let wanted = zv_ranges(key, ranges)?;
            Ok(match self.0.get_ranges(key, &wanted, opts).await? {
                Some(parts) => parts.into_iter().map(|b| Some(Vec::from(b))).collect(),
                None => vec![None; ranges.len()],
            })
        })
    }
}

/// A `zarr-virtual` store exposed as a `cogzilla-zarr` [`ZarrStore`].
///
/// Reads are resolved by `zarr-virtual` (manifest lookup, endpoint policy, size limits), moving
/// bytes through the backing `B`. Decoded-chunk cache hooks are forwarded to `B`.
pub struct Bridged<Z, B: ?Sized> {
    pub(crate) zv: Arc<Z>,
    pub(crate) backing: Arc<B>,
    read_path: ReadPath<Z>,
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
        read_path: ReadPath<Z>,
        hierarchy: Option<Arc<ZarrHierarchy>>,
        cache_scope: Option<String>,
        config: &VirtualConfig,
    ) -> Self {
        Self {
            zv,
            backing,
            read_path,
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
        origin_of(self.backing.has_remote_origin())
    }

    fn authorize(&self, uri: &str) -> Result<zv::AuthorizedUri, ZarrError> {
        Ok(self.policy.authorize(self.origin(), uri)?)
    }

    #[allow(clippy::type_complexity)]
    fn prepare_read<'a>(
        &'a self,
        key: &'a str,
    ) -> (
        &'a dyn ZarrStore,
        &'a str,
        impl std::future::Future<Output = Result<Option<ChunkTarget>, ZarrError>> + 'a,
    ) {
        let (inner, target): (&dyn ZarrStore, _) = match &self.read_path {
            ReadPath::Resolved(inner) => (&**inner, None),
            ReadPath::Manifest(reader) => (reader, Some(ChunkTarget::StoreKey(key.into()))),
        };
        (inner, key, async move {
            match target {
                Some(target) => Ok(Some(target)),
                None => Ok(self.zv.resolve(key).await?.and_then(chunk_target)),
            }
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
        Box::pin(async move { Ok(self.zv.resolve(key).await?.and_then(from_virtual_location)) })
    }

    fn read_chunks<'a>(
        &'a self,
        keys: &'a [String],
        concurrency: usize,
    ) -> Option<BoxFuture<'a, Result<crate::store::ChunkBatch, ZarrError>>> {
        if matches!(self.read_path, ReadPath::Resolved(_)) {
            return None;
        }
        Some(Box::pin(async move {
            let refs: Vec<_> = keys.iter().map(String::as_str).collect();
            Ok(self
                .zv
                .get_many(&refs, concurrency)
                .await?
                .into_iter()
                .map(|b| b.map(Vec::from))
                .collect())
        }))
    }

    fn resolve_chunks<'a>(
        &'a self,
        keys: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Option<ChunkLocation>>, ZarrError>> {
        Box::pin(async move {
            let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();
            Ok(self
                .zv
                .resolve_many(&key_refs)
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

    fn get_with_validator<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<RangeWithValidator>, ZarrError>> {
        Box::pin(async move {
            Ok(self
                .zv
                .get(key, GetOptions::default())
                .await?
                .map(|r| (r.bytes.into(), r.validator)))
        })
    }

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
            Ok(
                match self
                    .zv
                    .get_external_ranges(&auth, &wanted, GetOptions::default())
                    .await?
                {
                    Some(parts) => parts.into_iter().map(|b| Some(Vec::from(b))).collect(),
                    None => vec![None; ranges.len()],
                },
            )
        })
    }

    fn get_external_suffix_with_size<'a>(
        &'a self,
        uri: &'a str,
        n: u64,
    ) -> BoxFuture<'a, Result<Option<crate::store::SuffixWithSize>, ZarrError>> {
        Box::pin(async move {
            self.authorize(uri)?;
            self.backing.get_external_suffix_with_size(uri, n).await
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
                .map(|r| Vec::from(r.bytes)))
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
        self.backing
            .get_decoded_chunk_at(&self.scoped_key(key), token)
    }

    fn put_decoded_chunk_at(
        &self,
        key: &str,
        token: crate::DecodedChunkToken,
        entry: Arc<crate::ValidatedChunkEntry>,
    ) {
        self.backing
            .put_decoded_chunk_at(&self.scoped_key(key), token, entry);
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

    fn has_remote_origin(&self) -> bool {
        self.backing.has_remote_origin()
    }

    fn check_external_uri(&self, uri: &str) -> Result<(), ZarrError> {
        self.authorize(uri).map(drop)
    }
}

#[cfg(test)]
mod tests;
