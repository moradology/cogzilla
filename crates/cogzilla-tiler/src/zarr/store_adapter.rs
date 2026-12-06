//! Unified [`ByteStoreZarrAdapter<S>`] bridging any [`cogzilla_io::ByteStore`] (plus native
//! `FsStore` local fast path and layered Kerchunk/Icechunk virtual stores) into
//! [`cogzilla_zarr::ZarrStore`] on both native and `wasm32` targets.

use std::future::Future;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use cogzilla_io::{
    ByteStore, ConditionalBytes, IoError, MaybeSend, MemoryByteStore, RemoteValidator, TileByteReq,
};
use cogzilla_zarr::hierarchy::BoxFuture;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_zarr::FsStore;
use cogzilla_zarr::{DecodedChunkToken, ValidatedChunkEntry, ZarrError, ZarrStore};

use crate::error::TilerError;
use crate::zarr::cache::{ZarrCaches, ZarrSourceRevision};

/// Optional Zarr-oriented storage hooks extending [`ByteStore`].
///
/// Generic stores (`MemoryByteStore`, `FetchByteStore`, `CogSource`) inherit the default
/// `ByteStore`-backed implementations; `cogzilla_io::CogStore` overrides them to preserve
/// `list_uri_prefix`, `head_uri_validator`, `remote_cache_ttl`, `max_open_uris`, local
/// `FsStore` directory walking, and direct `fetch_uri_*` paths.
pub trait ZarrByteStore: ByteStore {
    /// List object names under `uri_prefix` (for Icechunk branch sequence resolution).
    fn zarr_list_prefix(
        &self,
        uri_prefix: &str,
        max_keys: usize,
    ) -> impl Future<Output = Result<Option<Vec<String>>, IoError>> + MaybeSend {
        let store = self.clone();
        let prefix = uri_prefix.to_string();
        async move { store.list_prefix(&prefix, max_keys).await.map(Some) }
    }

    /// Cheap freshness validator probe (`ETag` / `Last-Modified` via HEAD).
    fn zarr_head_validator(
        &self,
        _uri: &str,
    ) -> impl Future<Output = Option<String>> + MaybeSend {
        async { None }
    }

    /// Read a whole object, unless the copy that had `validator` is still current.
    fn zarr_get_object(
        &self,
        uri: &str,
        max_bytes: usize,
        _validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<ConditionalBytes, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move {
            let bytes = store.get_bytes_capped(&uri_owned, max_bytes).await?;
            Ok(ConditionalBytes::Modified {
                bytes,
                validator: None,
            })
        }
    }

    /// Whether the origin confirms that `uri` still has `validator`.
    fn zarr_is_unchanged(
        &self,
        _uri: &str,
        _validator: &RemoteValidator,
    ) -> impl Future<Output = bool> + MaybeSend {
        async { false }
    }

    /// Remote metadata cache TTL (`Duration::ZERO` disables TTL short-circuiting).
    fn zarr_remote_cache_ttl(&self) -> Duration {
        Duration::ZERO
    }

    /// Maximum cached open Zarr hierarchies in [`ZarrCaches`].
    fn zarr_max_open_uris(&self) -> usize {
        1024
    }

    /// Whether non-remote URIs (`file://` or bare paths) should resolve against the local OS
    /// filesystem (`FsStore`) on native targets. False for in-memory / browser stores.
    fn zarr_is_local_fs(&self) -> bool {
        false
    }

    /// Fetch multiple `(offset, len)` byte ranges from `uri` in caller order.
    ///
    /// Note: unlike [`Self::zarr_fetch_range`] (which takes half-open `[start, end)` bounds),
    /// each tuple here is `(offset, len)`. The default `ByteStore`-backed implementation
    /// delegates to [`ByteStore::get_ranges`], which uses 32-bit [`TileByteReq::len`] and
    /// therefore rejects any range with `len > u32::MAX` (returning [`IoError::ResponseTooLarge`])
    /// or `offset + len` overflowing `u64` (returning [`IoError::InvalidUri`]) instead of
    /// silently truncating.
    fn zarr_fetch_ranges(
        &self,
        uri: &str,
        ranges: &[(u64, u64)],
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        let reqs_res = tile_byte_reqs(&uri_owned, ranges);
        async move {
            let reqs = reqs_res?;
            store.get_ranges(&uri_owned, &reqs, 16).await
        }
    }

    /// Validator-aware variant of [`Self::zarr_fetch_ranges`].
    ///
    /// When `validator` is present, each range span verifies the upstream object revision
    /// (`If-Match` / `ETag` / `Last-Modified`), returning [`IoError::SourceChanged`] on mismatch.
    fn zarr_fetch_ranges_validated(
        &self,
        uri: &str,
        ranges: &[(u64, u64)],
        validator: Option<&cogzilla_io::RemoteValidator>,
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        let val_owned = validator.cloned();
        let reqs_res = tile_byte_reqs(&uri_owned, ranges);
        async move {
            let reqs = reqs_res?;
            store
                .get_ranges_validated(&uri_owned, &reqs, 16, val_owned.as_ref())
                .await
        }
    }

    /// Fetch the last `suffix_bytes` of `uri` together with `total_size` and any observed
    /// freshness validators (`ETag` / `Last-Modified`).
    fn zarr_fetch_suffix_with_meta(
        &self,
        uri: &str,
        suffix_bytes: u64,
    ) -> impl Future<Output = Result<Option<cogzilla_io::RangeResponse>, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move { store.get_suffix(&uri_owned, suffix_bytes).await }
    }

    /// Fetch half-open byte range `[start, end)` from `uri` along with any observed freshness
    /// validators, optionally verifying `validator`.
    fn zarr_fetch_range_with_meta(
        &self,
        uri: &str,
        start: u64,
        end: u64,
        validator: Option<&cogzilla_io::RemoteValidator>,
    ) -> impl Future<Output = Result<cogzilla_io::RangeResponse, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        let val_owned = validator.cloned();
        async move {
            let len = end.saturating_sub(start);
            store
                .get_range_validated(&uri_owned, start, len, val_owned.as_ref())
                .await
        }
    }

    /// Fetch the last `suffix_bytes` of `uri` together with `total_size` in 1 RTT if supported.
    fn zarr_fetch_suffix_with_size(
        &self,
        uri: &str,
        suffix_bytes: u64,
    ) -> impl Future<Output = Result<Option<(Bytes, u64)>, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move {
            match store.get_suffix(&uri_owned, suffix_bytes).await? {
                Some(resp) => Ok(resp.total_size.map(|total| (resp.bytes, total))),
                None => Ok(None),
            }
        }
    }

    /// Return total object byte size (`Ok(None)` if missing).
    fn zarr_fetch_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move { store.get_size(&uri_owned).await }
    }

    /// Fetch half-open byte range `[start, end)` from `uri`.
    ///
    /// Note: single-range `zarr_fetch_range` uses `[start, end)` (matching `ZarrStore::get_range`
    /// and `CogStore::fetch_uri_range`), whereas batched [`Self::zarr_fetch_ranges`] uses
    /// `(offset, len)` (matching `ZarrStore::get_ranges_for_key` and `CogStore::fetch_uri_ranges`).
    fn zarr_fetch_range(
        &self,
        uri: &str,
        start: u64,
        end: u64,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move {
            let len = end.saturating_sub(start);
            let resp = store.get_range(&uri_owned, start, len).await?;
            Ok(resp.bytes)
        }
    }
}

/// Build `TileByteReq`s from `(offset, len)` ranges, rejecting `u64` overflow and `len > u32::MAX`.
fn tile_byte_reqs(uri: &str, ranges: &[(u64, u64)]) -> Result<Vec<TileByteReq>, IoError> {
    ranges
        .iter()
        .enumerate()
        .map(|(slot, &(offset, len))| {
            if offset.checked_add(len).is_none() {
                return Err(IoError::InvalidUri(format!(
                    "byte range {offset}+{len} overflows u64 for {}",
                    cogzilla_io::redact_http_url(uri)
                )));
            }
            let len32 = u32::try_from(len).map_err(|_| IoError::ResponseTooLarge {
                limit: usize::try_from(u32::MAX).unwrap_or(usize::MAX),
                actual: Some(len),
            })?;
            Ok(TileByteReq {
                slot,
                offset,
                len: len32,
            })
        })
        .collect()
}

impl ZarrByteStore for MemoryByteStore {}

#[cfg(target_arch = "wasm32")]
impl ZarrByteStore for cogzilla_io::FetchByteStore {}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl ZarrByteStore for cogzilla_io::CogSource {}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
macro_rules! cog_store_uri_fut {
    ($self:expr, $uri:expr, |$io:ident, $u:ident| $body:expr) => {{
        let $io = $self.clone();
        let $u = $uri.to_string();
        async move { $body }
    }};
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl ZarrByteStore for cogzilla_io::CogStore {
    fn zarr_list_prefix(
        &self,
        uri_prefix: &str,
        max_keys: usize,
    ) -> impl Future<Output = Result<Option<Vec<String>>, IoError>> + MaybeSend {
        cog_store_uri_fut!(self, uri_prefix, |io, p| io.list_uri_prefix(&p, max_keys).await.map(Some))
    }
    fn zarr_head_validator(&self, uri: &str) -> impl Future<Output = Option<String>> + MaybeSend {
        cog_store_uri_fut!(self, uri, |io, u| io.head_uri_validator(&u).await)
    }
    fn zarr_get_object(
        &self,
        uri: &str,
        max_bytes: usize,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<ConditionalBytes, IoError>> + MaybeSend {
        let val = validator.cloned();
        cog_store_uri_fut!(self, uri, |io, u| io.fetch_uri_bytes_conditional(&u, max_bytes, val.as_ref()).await)
    }
    fn zarr_is_unchanged(
        &self,
        uri: &str,
        validator: &RemoteValidator,
    ) -> impl Future<Output = bool> + MaybeSend {
        let val = validator.clone();
        cog_store_uri_fut!(self, uri, |io, u| io.revalidate_uri(&u, &val).await.unwrap_or(false))
    }
    fn zarr_remote_cache_ttl(&self) -> Duration { self.remote_cache_ttl() }
    fn zarr_max_open_uris(&self) -> usize { self.max_open_uris() }
    fn zarr_is_local_fs(&self) -> bool { true }
    fn zarr_fetch_ranges(
        &self,
        uri: &str,
        ranges: &[(u64, u64)],
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        let reqs = ranges.to_vec();
        cog_store_uri_fut!(self, uri, |io, u| io.fetch_uri_ranges(&u, &reqs).await)
    }
    fn zarr_fetch_ranges_validated(
        &self,
        uri: &str,
        ranges: &[(u64, u64)],
        validator: Option<&cogzilla_io::RemoteValidator>,
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        let reqs = ranges.to_vec();
        let val = validator.cloned();
        cog_store_uri_fut!(self, uri, |io, u| io.fetch_uri_ranges_validated(&u, &reqs, val.as_ref()).await)
    }
    fn zarr_fetch_suffix_with_meta(
        &self,
        uri: &str,
        suffix_bytes: u64,
    ) -> impl Future<Output = Result<Option<cogzilla_io::RangeResponse>, IoError>> + MaybeSend {
        cog_store_uri_fut!(self, uri, |io, u| io.fetch_uri_suffix_with_meta(&u, suffix_bytes).await)
    }
    fn zarr_fetch_range_with_meta(
        &self,
        uri: &str,
        start: u64,
        end: u64,
        validator: Option<&cogzilla_io::RemoteValidator>,
    ) -> impl Future<Output = Result<cogzilla_io::RangeResponse, IoError>> + MaybeSend {
        let val = validator.cloned();
        cog_store_uri_fut!(self, uri, |io, u| io.get_range_validated(&u, start, end.saturating_sub(start), val.as_ref()).await)
    }
    fn zarr_fetch_suffix_with_size(
        &self,
        uri: &str,
        suffix_bytes: u64,
    ) -> impl Future<Output = Result<Option<(Bytes, u64)>, IoError>> + MaybeSend {
        cog_store_uri_fut!(self, uri, |io, u| io.fetch_uri_suffix_with_size(&u, suffix_bytes).await)
    }
    fn zarr_fetch_size(&self, uri: &str) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        cog_store_uri_fut!(self, uri, |io, u| io.fetch_uri_size(&u).await)
    }
    fn zarr_fetch_range(
        &self,
        uri: &str,
        start: u64,
        end: u64,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        cog_store_uri_fut!(self, uri, |io, u| io.fetch_uri_range(&u, start, end).await)
    }
}

macro_rules! delegate_arc_zarr_byte_store {
    ($(fn $name:ident(&self $(, $arg:ident: $ty:ty)*) -> $ret:ty;)*) => {
        impl<T: ZarrByteStore> ZarrByteStore for Arc<T> {
            $(fn $name(&self $(, $arg: $ty)*) -> $ret { (**self).$name($($arg),*) })*
        }
    };
}

delegate_arc_zarr_byte_store! {
    fn zarr_list_prefix(&self, uri_prefix: &str, max_keys: usize) -> impl Future<Output = Result<Option<Vec<String>>, IoError>> + MaybeSend;
    fn zarr_head_validator(&self, uri: &str) -> impl Future<Output = Option<String>> + MaybeSend;
    fn zarr_get_object(&self, uri: &str, max_bytes: usize, validator: Option<&RemoteValidator>) -> impl Future<Output = Result<ConditionalBytes, IoError>> + MaybeSend;
    fn zarr_is_unchanged(&self, uri: &str, validator: &RemoteValidator) -> impl Future<Output = bool> + MaybeSend;
    fn zarr_remote_cache_ttl(&self) -> Duration;
    fn zarr_max_open_uris(&self) -> usize;
    fn zarr_is_local_fs(&self) -> bool;
    fn zarr_fetch_ranges(&self, uri: &str, ranges: &[(u64, u64)]) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend;
    fn zarr_fetch_ranges_validated(&self, uri: &str, ranges: &[(u64, u64)], validator: Option<&cogzilla_io::RemoteValidator>) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend;
    fn zarr_fetch_suffix_with_meta(&self, uri: &str, suffix_bytes: u64) -> impl Future<Output = Result<Option<cogzilla_io::RangeResponse>, IoError>> + MaybeSend;
    fn zarr_fetch_range_with_meta(&self, uri: &str, start: u64, end: u64, validator: Option<&cogzilla_io::RemoteValidator>) -> impl Future<Output = Result<cogzilla_io::RangeResponse, IoError>> + MaybeSend;
    fn zarr_fetch_suffix_with_size(&self, uri: &str, suffix_bytes: u64) -> impl Future<Output = Result<Option<(Bytes, u64)>, IoError>> + MaybeSend;
    fn zarr_fetch_size(&self, uri: &str) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend;
    fn zarr_fetch_range(&self, uri: &str, start: u64, end: u64) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend;
}

/// Unified [`ZarrStore`] adapter over any `S: ByteStore` (`Local`, `Remote`/`ByteStore`, and
/// layered `Virtual` Kerchunk/Icechunk stores).
pub enum ByteStoreZarrAdapter<S: ByteStore> {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    Local {
        fs: FsStore,
        store: S,
        caches: Arc<ZarrCaches>,
        single_file: Option<PathBuf>,
    },
    ByteStore {
        base_uri: String,
        store: S,
        caches: Arc<ZarrCaches>,
        is_remote: bool,
        revision: Option<Arc<ZarrSourceRevision>>,
    },
    Virtual(Arc<dyn ZarrStore>),
}

impl<S: ByteStore> std::fmt::Debug for ByteStoreZarrAdapter<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, single_file, .. } => f
                .debug_struct("Local")
                .field("root", &fs.root())
                .field("single_file", single_file)
                .finish_non_exhaustive(),
            Self::ByteStore {
                base_uri,
                is_remote,
                revision,
                ..
            } => f
                .debug_struct("ByteStore")
                .field("base_uri", &cogzilla_io::redact_http_url(base_uri))
                .field("is_remote", is_remote)
                .field("revision", revision)
                .finish_non_exhaustive(),
            Self::Virtual(_) => f.debug_tuple("Virtual").field(&"..").finish(),
        }
    }
}

impl<S: ByteStore> Clone for ByteStoreZarrAdapter<S> {
    fn clone(&self) -> Self {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local {
                fs,
                store,
                caches,
                single_file,
            } => Self::Local {
                fs: FsStore::new(fs.root()),
                store: store.clone(),
                caches: Arc::clone(caches),
                single_file: single_file.clone(),
            },
            Self::ByteStore {
                base_uri,
                store,
                caches,
                is_remote,
                revision,
            } => Self::ByteStore {
                base_uri: base_uri.clone(),
                store: store.clone(),
                caches: Arc::clone(caches),
                is_remote: *is_remote,
                revision: revision.clone(),
            },
            Self::Virtual(vs) => Self::Virtual(Arc::clone(vs)),
        }
    }
}

/// Returns `true` when `uri` uses an explicit remote/VSI protocol scheme.
pub fn is_remote_zarr_uri(uri: &str) -> bool {
    uri.starts_with("http://")
        || uri.starts_with("https://")
        || uri.starts_with("s3://")
        || uri.starts_with("gs://")
        || uri.starts_with("az://")
        || uri.starts_with("abfs://")
        || uri.starts_with("abfss://")
        || uri.starts_with("/vsicurl/")
        || uri.starts_with("/vsis3/")
        || uri.starts_with("/vsigs/")
        || uri.starts_with("/vsiaz/")
}

/// Map a [`cogzilla_io::IoError`] into `Result<Option<T>, ZarrError>` (404 / NotFound -> `Ok(None)`).
pub fn map_io_err<T>(key: String, err: IoError) -> Result<Option<T>, ZarrError> {
    let key = cogzilla_io::redact_http_url(&key);
    match err.root() {
        IoError::HttpStatus { status: 404, .. } => Ok(None),
        IoError::HttpStatus {
            status: status @ (401 | 403),
            ..
        } => Err(ZarrError::UpstreamRefused {
            key,
            status: *status,
        }),
        IoError::Forbidden(_) => Err(ZarrError::Forbidden(key)),
        IoError::Unsupported(detail) => Err(ZarrError::UnsupportedOperation {
            detail: detail.clone(),
        }),
        IoError::ResponseTooLarge { limit, actual } => Err(ZarrError::CapExceeded {
            kind: "remote_response_bytes",
            computed: actual
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or_else(|| limit.saturating_add(1)),
            cap: *limit,
        }),
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        IoError::Http(e) if e.is_timeout() => Err(ZarrError::UpstreamTimeout {
            key,
            detail: e.to_string(),
        }),
        IoError::HttpStatus {
            status: status @ (408 | 504),
            ..
        } => Err(ZarrError::UpstreamTimeout {
            key,
            detail: format!("HTTP {status}"),
        }),
        IoError::Fs(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        IoError::Fs(e) if e.kind() == std::io::ErrorKind::TimedOut => {
            Err(ZarrError::UpstreamTimeout {
                key,
                detail: e.to_string(),
            })
        }
        IoError::SourceChanged { .. } => Err(ZarrError::SourceChanged { key }),
        other => Err(ZarrError::UpstreamError {
            key,
            detail: other.to_string(),
        }),
    }
}

/// Map a [`cogzilla_io::IoError`] for an external virtual-chunk target into
/// `Result<Option<T>, ZarrError>`, preserving HTTP 404 and local ENOENT as explicit
/// [`ZarrError::UpstreamError`] instead of silently treating missing targets as absent chunks.
fn map_io_err_external<T>(key: String, err: IoError) -> Result<Option<T>, ZarrError> {
    let key = cogzilla_io::redact_http_url(&key);
    match err.root() {
        IoError::HttpStatus { status: 404, .. } => Err(ZarrError::UpstreamError {
            key,
            detail: "HTTP 404 Not Found".to_string(),
        }),
        IoError::Fs(e) if e.kind() == std::io::ErrorKind::NotFound => {
            Err(ZarrError::UpstreamError {
                key,
                detail: e.to_string(),
            })
        }
        _ => map_io_err(key, err),
    }
}

/// Scrub `?query`, `#fragment`, and `user:pass@` credentials from any URL tokens embedded
/// inside free-form error text.
use cogzilla_io::redact_urls_in_text;

/// Map a [`ZarrError`] into [`TilerError`], preserving error kind semantics across Zarr, STAC,
/// and mosaic operations.
pub fn zarr_err_to_tiler_err(err: ZarrError) -> TilerError {
    match err {
        ZarrError::NotFound { key } => TilerError::NotFound(cogzilla_io::redact_http_url(&key)),
        ZarrError::OutOfBounds { detail } => TilerError::NotFound(redact_urls_in_text(&detail)),
        ZarrError::Forbidden(detail) => {
            TilerError::Io(IoError::Forbidden(redact_urls_in_text(&detail)))
        }
        ZarrError::UpstreamRefused { key, status } => {
            let safe = cogzilla_io::redact_http_url(&key);
            TilerError::Io(IoError::Forbidden(format!(
                "upstream refused ({status}) for {safe}"
            )))
        }
        ZarrError::UpstreamTimeout { key, detail } => {
            let safe = cogzilla_io::redact_http_url(&key);
            TilerError::Io(IoError::Fs(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                format!("Zarr upstream timeout for '{safe}': {detail}"),
            )))
        }
        ZarrError::UnsupportedCodec {
            codec,
            chunk_key,
            supported,
        } => {
            let safe = cogzilla_io::redact_http_url(&chunk_key);
            TilerError::NotImplemented(format!(
                "unsupported codec {codec:?} on chunk '{safe}' (supported: {supported})"
            ))
        }
        e @ (ZarrError::UnsupportedOperation { .. } | ZarrError::UnsupportedCodecId { .. }) => {
            TilerError::NotImplemented(e.to_string())
        }
        ZarrError::MissingChunk { chunk_key } => {
            let safe = cogzilla_io::redact_http_url(&chunk_key);
            TilerError::BadGateway(format!(
                "chunk '{safe}' is missing and array has no fill value"
            ))
        }
        ZarrError::Codec {
            codec,
            chunk_key,
            detail,
        } => {
            let safe = cogzilla_io::redact_http_url(&chunk_key);
            TilerError::BadGateway(format!("codec {codec:?} failed on chunk '{safe}': {detail}"))
        }
        ZarrError::Io { key, message } => {
            let safe = cogzilla_io::redact_http_url(&key);
            TilerError::BadGateway(format!(
                "store I/O error on key '{safe}': {}",
                redact_urls_in_text(&message)
            ))
        }
        ZarrError::SourceChanged { key } => TilerError::Io(IoError::SourceChanged {
            url: cogzilla_io::redact_http_url(&key),
        }),
        ZarrError::Work(err) => TilerError::Work(err),
        ZarrError::UpstreamError { key, detail } => {
            let safe = cogzilla_io::redact_http_url(&key);
            TilerError::BadGateway(format!(
                "Zarr upstream error for '{safe}': {}",
                redact_urls_in_text(&detail)
            ))
        }
        ZarrError::CapExceeded {
            kind,
            computed,
            cap,
        } => TilerError::BadRequest(format!("Zarr cap exceeded ({kind}: {computed} > {cap})")),
        ZarrError::ChunkTooLarge {
            chunk_key,
            bytes,
            cap,
        } => TilerError::BadRequest(format!(
            "Zarr chunk '{}' too large ({bytes} > {cap})",
            cogzilla_io::redact_http_url(&chunk_key)
        )),
        err @ (ZarrError::NotAZarrStore { .. }
        | ZarrError::GroupNotFound { .. }
        | ZarrError::VariableNotFound { .. }
        | ZarrError::AmbiguousVariable { .. }
        | ZarrError::InvalidSel { .. }
        | ZarrError::SelOutOfRange { .. }
        | ZarrError::UnsupportedCalendar { .. }
        | ZarrError::UnsupportedRank(_)
        | ZarrError::UnsupportedSampleType(_)
        | ZarrError::UnsupportedVersion(_)
        | ZarrError::IrregularGrid { .. }
        | ZarrError::UnsupportedCrs { .. }
        | ZarrError::InvalidSelection { .. }
        | ZarrError::MissingField { .. }
        | ZarrError::BadField { .. }
        | ZarrError::Json(_)) => TilerError::BadRequest(err.to_string()),
        other => TilerError::Zarr(other),
    }
}

/// Encode observed HTTP/cloud `ETag` and `Last-Modified` validators into a single lossless
/// string token for carrying across `cogzilla-zarr`'s `ZarrStore` boundary.
fn encode_remote_validator(etag: Option<&str>, last_modified: Option<&str>) -> Option<String> {
    match (etag, last_modified) {
        (None, None) => None,
        (Some(e), None) => Some(format!("e:{e}")),
        (None, Some(lm)) => Some(format!("lm:{lm}")),
        (Some(e), Some(lm)) => Some(format!("e:{e}\0lm:{lm}")),
    }
}

/// Decode a token produced by [`encode_remote_validator`] back into [`cogzilla_io::RemoteValidator`].
fn decode_remote_validator(token: &str) -> Option<cogzilla_io::RemoteValidator> {
    if token.is_empty() {
        return None;
    }
    let mut etag = None;
    let mut last_modified = None;
    for part in token.split('\0') {
        if let Some(e) = part.strip_prefix("e:") {
            etag = Some(e.to_string());
        } else if let Some(lm) = part.strip_prefix("lm:") {
            last_modified = Some(lm.to_string());
        }
    }
    if etag.is_none() && last_modified.is_none() {
        etag = Some(token.to_string());
    }
    let rv = cogzilla_io::RemoteValidator {
        etag,
        last_modified,
    };
    rv.is_present().then_some(rv)
}

/// The validator in `token`, if it is a strong `ETag` and so identifies an object's exact bytes
/// (`Last-Modified` misses a second write within the same second).
fn strong_validator(token: Option<&str>) -> Option<RemoteValidator> {
    token
        .and_then(decode_remote_validator)
        .filter(|v| v.strong_etag().is_some())
}

/// Cache scope for bytes read from one revision of an object. Bytes identified by a strong `ETag`
/// stay usable when a mutable store's data generation advances, so only the root scope is included;
/// weak ETags, `Last-Modified`-only, or absent validators require the full source revision.
fn combine_cache_scope(
    revision: Option<&ZarrSourceRevision>,
    object_validator: Option<&str>,
) -> Option<String> {
    let scope = revision.map(|rev| {
        if strong_validator(object_validator).is_some() {
            rev.root_scope_key()
        } else {
            rev.cache_scope_key()
        }
    });
    match (
        scope.as_deref().filter(|s| !s.is_empty()),
        object_validator.filter(|v| !v.is_empty()),
    ) {
        (None, None) => None,
        (Some(s), None) => Some(s.to_string()),
        (None, Some(v)) => Some(format!("val:{v}")),
        (Some(s), Some(v)) => Some(format!("{s}\0val:{v}")),
    }
}

fn scoped_cache_key(uri: &str, scope: Option<&str>) -> String {
    match scope {
        Some(s) if !s.is_empty() => format!("{uri}\0gen:{s}"),
        _ => uri.to_string(),
    }
}

fn scoped_range_cache_key(uri: &str, scope: Option<&str>, start: u64, end: u64) -> String {
    match scope {
        Some(s) if !s.is_empty() => format!("{uri}\0gen:{s}#r:{start}-{end}"),
        _ => format!("{uri}#r:{start}-{end}"),
    }
}

fn scoped_suffix_cache_key(uri: &str, scope: Option<&str>, suffix_bytes: u64) -> String {
    match scope {
        Some(s) if !s.is_empty() => format!("{uri}\0gen:{s}#suffix:{suffix_bytes}"),
        _ => format!("{uri}#suffix:{suffix_bytes}"),
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn scoped_whole_shard_cache_key(
    uri: &str,
    revision: Option<&ZarrSourceRevision>,
    object_validator: Option<&str>,
) -> String {
    let scope = combine_cache_scope(revision, object_validator);
    format!("{}#whole_shard", scoped_cache_key(uri, scope.as_deref()))
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const SPECULATIVE_MAX_BYTES: u64 = 256 * 1024;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const SPECULATIVE_INFLIGHT_BUDGET: u64 = 1024 * 1024;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const SMALL_UNCOMPRESSED_SHARD_CAP: u64 = 2 * 1024 * 1024;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[derive(Clone, Copy)]
struct SpeculativeTailParams {
    demanded_chunks: usize,
    total_inner_chunks: usize,
    uncompressed_shard_bytes: u64,
}

fn is_not_found_io_err(err: &IoError) -> bool {
    matches!(err.root(), IoError::HttpStatus { status: 404, .. })
        || matches!(err.root(), IoError::Fs(e) if e.kind() == std::io::ErrorKind::NotFound)
}

/// Await a shard-tail singleflight publication. Inspects the current watch value before awaiting;
/// published `Ok(None)` and `Err` both complete the call, and only channel closure without
/// publication returns `None` so the caller restarts election.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
async fn wait_for_publication(
    mut rx: tokio::sync::watch::Receiver<Option<super::cache::TailFlightOutcome>>,
) -> Option<super::cache::TailFlightOutcome> {
    loop {
        if let Some(res) = rx.borrow().clone() {
            return Some(res);
        }
        if rx.changed().await.is_err() {
            return rx.borrow().clone();
        }
    }
}

/// Pack `(total_size, start, validator, tail_bytes)` as one revision-owned record so speculative
/// tails can never be paired with a different revision's validator (#1703).
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn pack_speculative_tail(
    tail: &[u8],
    start: u64,
    total_size: u64,
    validator: Option<&str>,
) -> Bytes {
    let val_bytes = validator.map(str::as_bytes);
    let val_len_u32 = val_bytes
        .and_then(|b| u32::try_from(b.len()).ok())
        .filter(|&n| n < u32::MAX);
    let extra = val_len_u32.map_or(0, |n| n as usize);
    let mut packed = Vec::with_capacity(20 + extra + tail.len());
    packed.extend_from_slice(&total_size.to_le_bytes());
    packed.extend_from_slice(&start.to_le_bytes());
    match (val_bytes, val_len_u32) {
        (Some(vb), Some(n)) => {
            packed.extend_from_slice(&n.to_le_bytes());
            packed.extend_from_slice(vb);
        }
        _ => packed.extend_from_slice(&u32::MAX.to_le_bytes()),
    }
    packed.extend_from_slice(tail);
    Bytes::from(packed)
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn cached_speculative_tail(
    caches: &ZarrCaches,
    uri: &str,
    revision: Option<&ZarrSourceRevision>,
    index_bytes: u64,
    expected_total_size: u64,
    expected_validator: Option<&str>,
) -> Option<(Bytes, u64, Option<String>)> {
    let packed = caches
        .remote_chunks
        .get(&scoped_whole_shard_cache_key(
            uri,
            revision,
            expected_validator,
        ))?;
    if packed.len() < 20 {
        return None;
    }
    let rec_total = u64::from_le_bytes(packed[0..8].try_into().ok()?);
    let start = u64::from_le_bytes(packed[8..16].try_into().ok()?);
    let val_tag = u32::from_le_bytes(packed[16..20].try_into().ok()?);
    let (rec_validator, payload_offset) = if val_tag == u32::MAX {
        (None, 20usize)
    } else {
        let vlen = usize::try_from(val_tag).ok()?;
        let vend = 20usize.checked_add(vlen)?;
        if vend > packed.len() {
            return None;
        }
        let vstr = std::str::from_utf8(&packed[20..vend]).ok()?;
        (Some(vstr.to_string()), vend)
    };
    if rec_total != expected_total_size || rec_validator.as_deref() != expected_validator {
        return None;
    }
    let payload = packed.slice(payload_offset..);
    if start.checked_add(payload.len() as u64) == Some(rec_total)
        && (payload.len() as u64) >= index_bytes
    {
        Some((payload, start, rec_validator))
    } else {
        None
    }
}

struct SuffixFetch {
    bytes: Bytes,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    start: u64,
    total_size: u64,
    validator: Option<String>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    from_suffix: bool,
}

/// Fetch the trailing bytes of `uri` via one suffix GET of `probe_bytes`, falling back to fresh
/// `size + range` for `index_bytes` when suffix ranges are unsupported or omit `total_size`.
/// Retries once on `total_size`/length disagreement; a second disagreement returns
/// `IoError::SourceChanged`.
async fn fetch_suffix_with_size_retry<S: ZarrByteStore>(
    store: &S,
    uri: &str,
    probe_bytes: u64,
    index_bytes: u64,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    credit: Option<super::cache::SpeculativeCreditGuard<'_>>,
) -> Result<Option<SuffixFetch>, IoError> {
    let suffix_res = {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        let _credit = credit;
        store.zarr_fetch_suffix_with_meta(uri, probe_bytes).await
    };
    match suffix_res {
        Ok(Some(rr)) => {
            if let Some(total_size) = rr.total_size {
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                let start = total_size.saturating_sub(rr.bytes.len() as u64);
                let validator =
                    encode_remote_validator(rr.etag.as_deref(), rr.last_modified.as_deref());
                return Ok(Some(SuffixFetch {
                    bytes: rr.bytes,
                    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                    start,
                    total_size,
                    validator,
                    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                    from_suffix: true,
                }));
            }
        }
        Ok(None) => {}
        Err(err) if is_not_found_io_err(&err) => return Ok(None),
        Err(err) => return Err(err),
    }
    for attempt in 0..2 {
        let total_size = match store.zarr_fetch_size(uri).await {
            Ok(Some(sz)) => sz,
            Ok(None) => return Ok(None),
            Err(err) if is_not_found_io_err(&err) => return Ok(None),
            Err(err) => return Err(err),
        };
        let start = total_size.saturating_sub(index_bytes);
        let expected_len = total_size.saturating_sub(start);
        let rr = match store
            .zarr_fetch_range_with_meta(uri, start, total_size, None)
            .await
        {
            Ok(rr) => rr,
            Err(err) if is_not_found_io_err(&err) => return Ok(None),
            Err(err) => return Err(err),
        };
        let total_ok = rr.total_size.is_none_or(|actual| actual == total_size);
        let len_ok = rr.bytes.len() as u64 == expected_len;
        if !total_ok || !len_ok {
            if attempt == 0 {
                continue;
            }
            return Err(IoError::SourceChanged {
                url: uri.to_string(),
            });
        }
        let validator = encode_remote_validator(rr.etag.as_deref(), rr.last_modified.as_deref());
        return Ok(Some(SuffixFetch {
            bytes: rr.bytes,
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            start,
            total_size,
            validator,
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            from_suffix: false,
        }));
    }
    Err(IoError::SourceChanged {
        url: uri.to_string(),
    })
}

/// Keep using a shard index from before the last TTL expiry if its shard has not changed since.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
async fn renew_shard_index<S: ZarrByteStore>(
    store: &S,
    caches: &ZarrCaches,
    uri: &str,
    index_key: &Arc<str>,
    generation: u64,
    flight: &super::cache::OwnedTailFlight<'_>,
) {
    if caches
        .shard_indexes
        .get_confirmed(index_key, generation)
        .is_some()
    {
        return;
    }
    if let Some((index, total_size, token)) = caches.shard_indexes.get_with_validator(index_key)
        && let Some(validator) = strong_validator(token.as_deref())
        && store.zarr_is_unchanged(uri, &validator).await
    {
        flight.put_index_if_fresh(Arc::clone(index_key), index, total_size, token);
    }
}

/// Unified singleflight election, TTL-generation renewal, speculative tail probing, and
/// `size+range` fallback shared by `get_suffix_with_size_and_validator` and
/// `get_shard_index_tail` (#1628, #1966).
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
async fn resolve_or_claim_shard_tail_flight<S: ZarrByteStore>(
    store: &S,
    caches: &ZarrCaches,
    uri: &str,
    key_owned: String,
    revision: Option<&ZarrSourceRevision>,
    index_bytes: u64,
    speculative: Option<SpeculativeTailParams>,
) -> Result<Option<(Bytes, u64, u64, Option<String>)>, ZarrError> {
    use super::cache::{TailClaim, TailFlightOutcome};

    let full_scope = revision.map(ZarrSourceRevision::cache_scope_key);
    let root_scope = revision.map(ZarrSourceRevision::root_scope_key);
    let generation = revision.map_or(0, ZarrSourceRevision::data_generation_u64);
    let size_key = scoped_cache_key(uri, full_scope.as_deref());
    let canonical_key: Arc<str> =
        Arc::from(scoped_suffix_cache_key(uri, full_scope.as_deref(), index_bytes));
    let index_key: Arc<str> =
        Arc::from(scoped_suffix_cache_key(uri, root_scope.as_deref(), index_bytes));

    let resolve_confirmed = |footer: Bytes, total_size: u64, validator: Option<String>| {
        if speculative.is_some()
            && let Some((tail, start, tail_val)) = cached_speculative_tail(
                caches,
                uri,
                revision,
                index_bytes,
                total_size,
                validator.as_deref(),
            )
        {
            return (tail, start, total_size, tail_val);
        }
        let start = total_size.saturating_sub(footer.len() as u64);
        (footer, start, total_size, validator)
    };

    loop {
        if let Some((footer, total_size, validator)) =
            caches.shard_indexes.get_confirmed(&index_key, generation)
        {
            return Ok(Some(resolve_confirmed(footer, total_size, validator)));
        }

        match caches.shard_indexes.claim_tail_flight(&canonical_key) {
            TailClaim::Owner(flight) => {
                let flight = flight.confirming(generation);
                let remote_epoch = caches.remote_chunks.clear_epoch();
                let size_epoch = caches.remote_chunks.size_clear_epoch();
                renew_shard_index(store, caches, uri, &index_key, generation, &flight).await;

                let outcome: TailFlightOutcome = if let Some((footer, total_size, validator)) =
                    caches.shard_indexes.get_confirmed(&index_key, generation)
                {
                    Ok(Some(resolve_confirmed(footer, total_size, validator)))
                } else {
                    let (probe_bytes, credit, array_size_hint_key) = if let Some(spec) = speculative
                    {
                        let hint_key = uri
                            .rsplit_once("/c/")
                            .or_else(|| uri.rsplit_once('/'))
                            .map(|(prefix, _)| {
                                let base = format!("{prefix}/#shard_size_hint");
                                scoped_cache_key(&base, root_scope.as_deref())
                            });
                        let known_or_hint_sz =
                            caches.remote_chunks.cached_size(&size_key).or_else(|| {
                                hint_key
                                    .as_deref()
                                    .and_then(|k| caches.remote_chunks.cached_size(k))
                            });
                        let desired_probe = if let Some(known_sz) = known_or_hint_sz {
                            if known_sz <= SPECULATIVE_MAX_BYTES {
                                known_sz.max(index_bytes)
                            } else {
                                index_bytes
                            }
                        } else if (spec.uncompressed_shard_bytes <= SMALL_UNCOMPRESSED_SHARD_CAP
                            && spec.demanded_chunks >= 1)
                            || (spec.demanded_chunks >= 4
                                && spec.total_inner_chunks > 0
                                && spec.demanded_chunks.saturating_mul(4)
                                    >= spec.total_inner_chunks)
                        {
                            SPECULATIVE_MAX_BYTES.saturating_add(index_bytes)
                        } else {
                            index_bytes
                        };
                        let extra = desired_probe.saturating_sub(index_bytes);
                        let credit = (extra > 0)
                            .then(|| {
                                caches
                                    .shard_indexes
                                    .try_reserve_speculative(extra, SPECULATIVE_INFLIGHT_BUDGET)
                            })
                            .flatten();
                        let probe_bytes = if credit.is_some() {
                            desired_probe
                        } else {
                            index_bytes
                        };
                        (probe_bytes, credit, hint_key)
                    } else {
                        (index_bytes, None, None)
                    };

                    match fetch_suffix_with_size_retry(store, uri, probe_bytes, index_bytes, credit)
                        .await
                    {
                        Ok(Some(SuffixFetch {
                            bytes,
                            start,
                            total_size,
                            validator,
                            from_suffix,
                        })) => {
                            if flight.is_fresh() {
                                caches.remote_chunks.record_size_if_epoch(
                                    &size_key,
                                    Some(total_size),
                                    size_epoch,
                                );
                                if from_suffix
                                    && let Some(ref hint_key) = array_size_hint_key
                                {
                                    caches.remote_chunks.record_size_if_epoch(
                                        hint_key,
                                        Some(total_size),
                                        size_epoch,
                                    );
                                }
                                // Write packed speculative record BEFORE the footer so concurrent
                                // readers hitting shard_indexes immediately see the matching tail.
                                if (bytes.len() as u64) > index_bytes
                                    && (bytes.len() as u64)
                                        <= SPECULATIVE_MAX_BYTES.saturating_add(index_bytes)
                                {
                                    let packed = pack_speculative_tail(
                                        &bytes,
                                        start,
                                        total_size,
                                        validator.as_deref(),
                                    );
                                    caches.remote_chunks.put_if_epoch(
                                        Arc::from(scoped_whole_shard_cache_key(
                                            uri,
                                            revision,
                                            validator.as_deref(),
                                        )),
                                        packed,
                                        remote_epoch,
                                    );
                                }
                                // Copy only the complete compact footer into durable shard_indexes
                                // so it never pins a wider speculative payload buffer or caches a
                                // transiently truncated shard.
                                if (bytes.len() as u64) >= index_bytes {
                                    let footer_start = bytes.len() - index_bytes as usize;
                                    let compact_footer =
                                        Bytes::copy_from_slice(&bytes[footer_start..]);
                                    flight.put_index_if_fresh(
                                        Arc::clone(&index_key),
                                        compact_footer,
                                        total_size,
                                        validator.clone(),
                                    );
                                }
                            }
                            Ok(Some((bytes, start, total_size, validator)))
                        }
                        Ok(None) => Ok(None),
                        Err(err) => Err(Arc::new(err)),
                    }
                };

                flight.finish(outcome.clone());
                return match outcome {
                    Ok(val) => Ok(val),
                    Err(shared) => map_io_err(key_owned, IoError::Shared(shared)),
                };
            }
            TailClaim::Follower(rx) => match wait_for_publication(rx).await {
                Some(Ok(val)) => return Ok(val),
                Some(Err(shared)) => return map_io_err(key_owned, IoError::Shared(shared)),
                // Owner cancelled before completing: restart election.
                None => continue,
            },
        }
    }
}

fn join_uri(base_uri: &str, key: &str) -> String {
    format!("{base_uri}/{}", key.trim_start_matches('/'))
}

fn fill_range_slots(out: &mut [Option<Vec<u8>>], slots: &[usize], raw: Vec<u8>) {
    if let Some((&last, rest)) = slots.split_last() {
        for &s in rest {
            out[s] = Some(raw.clone());
        }
        out[last] = Some(raw);
    }
}

fn byte_range_overflow_err(uri: &str, start: u64, len: u64) -> ZarrError {
    ZarrError::Codec {
        codec: "byte_range".into(),
        chunk_key: cogzilla_io::redact_http_url(uri),
        detail: format!("byte range {start}+{len} overflows u64"),
    }
}

fn map_range_fetch_err(
    uri: &str,
    allow_not_found: bool,
    len: usize,
    err: IoError,
) -> Result<Vec<Option<Vec<u8>>>, ZarrError> {
    let redacted = cogzilla_io::redact_http_url(uri);
    let mapped = if allow_not_found {
        map_io_err::<Vec<u8>>(redacted, err)
    } else {
        map_io_err_external::<Vec<u8>>(redacted, err)
    };
    match mapped {
        Ok(None) => Ok(vec![None; len]),
        Err(e) => Err(e),
        Ok(Some(_)) => unreachable!(),
    }
}

async fn fetch_ranges_or_invalidate<S: ZarrByteStore>(
    store: &S,
    caches: &ZarrCaches,
    uri: &str,
    revision: Option<&ZarrSourceRevision>,
    ranges: &[(u64, u64)],
    validator: Option<&str>,
) -> Result<Vec<Option<Vec<u8>>>, ZarrError> {
    match store_get_ranges_validated(store, caches, uri, revision, ranges, true, validator).await {
        Ok(out) => Ok(out),
        Err(err @ ZarrError::SourceChanged { .. }) => {
            caches.shard_indexes.remove_uri(uri);
            let full_scope = revision.map(ZarrSourceRevision::cache_scope_key);
            let size_key = scoped_cache_key(uri, full_scope.as_deref());
            caches.remote_chunks.remove_size(&size_key);
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            {
                let whole_key = scoped_whole_shard_cache_key(uri, revision, validator);
                caches.remote_chunks.remove(&whole_key);
            }
            Err(err)
        }
        Err(err) => Err(err),
    }
}

async fn store_get_ranges<S: ZarrByteStore>(
    store: &S,
    caches: &ZarrCaches,
    uri: &str,
    revision: Option<&ZarrSourceRevision>,
    ranges: &[(u64, u64)],
    allow_not_found: bool,
) -> Result<Vec<Option<Vec<u8>>>, ZarrError> {
    store_get_ranges_validated(store, caches, uri, revision, ranges, allow_not_found, None).await
}

async fn store_get_ranges_validated<S: ZarrByteStore>(
    store: &S,
    caches: &ZarrCaches,
    uri: &str,
    revision: Option<&ZarrSourceRevision>,
    ranges: &[(u64, u64)],
    allow_not_found: bool,
    validator: Option<&str>,
) -> Result<Vec<Option<Vec<u8>>>, ZarrError> {
    if ranges.is_empty() {
        return Ok(Vec::new());
    }
    let remote_val = validator.and_then(decode_remote_validator);
    let combined_scope = combine_cache_scope(revision, validator);
    let cache_scope = combined_scope.as_deref();
    let mut out: Vec<Option<Vec<u8>>> = vec![None; ranges.len()];

    // Deduplicate exact non-empty (start, len) ranges while preserving caller output slots.
    let mut unique_ranges: Vec<(u64, u64, Arc<str>, Vec<usize>)> = Vec::with_capacity(ranges.len());
    let mut range_to_unique: std::collections::HashMap<(u64, u64), usize> =
        std::collections::HashMap::with_capacity(ranges.len());
    for (idx, &(start, len)) in ranges.iter().enumerate() {
        if len == 0 {
            out[idx] = Some(Vec::new());
            continue;
        }
        let end = start
            .checked_add(len)
            .ok_or_else(|| byte_range_overflow_err(uri, start, len))?;
        if let Some(&u_idx) = range_to_unique.get(&(start, len)) {
            unique_ranges[u_idx].3.push(idx);
        } else {
            let u_idx = unique_ranges.len();
            range_to_unique.insert((start, len), u_idx);
            let cache_key: Arc<str> =
                Arc::from(scoped_range_cache_key(uri, cache_scope, start, end));
            unique_ranges.push((start, len, cache_key, vec![idx]));
        }
    }

    if unique_ranges.is_empty() {
        return Ok(out);
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    {
        use super::cache::RangeClaim;
        let stripe_key = scoped_cache_key(uri, cache_scope);
        let mut pending: Vec<usize> = (0..unique_ranges.len()).collect();

        while !pending.is_empty() {
            let keys: Vec<Arc<str>> = pending
                .iter()
                .map(|&u| Arc::clone(&unique_ranges[u].2))
                .collect();
            let claims = caches.remote_chunks.claim_many(&stripe_key, &keys);

            let mut owned = Vec::new();
            let mut followers = Vec::new();

            for (&u_idx, claim) in pending.iter().zip(claims) {
                match claim {
                    RangeClaim::Hit(bytes) => {
                        fill_range_slots(&mut out, &unique_ranges[u_idx].3, bytes.to_vec());
                    }
                    RangeClaim::Owner(flight) => owned.push((u_idx, flight)),
                    RangeClaim::Follower(rx) => followers.push((u_idx, rx)),
                }
            }

            // Submit ALL newly owned misses in ONE coalesced batch BEFORE awaiting followers.
            if !owned.is_empty() {
                let reqs: Vec<(u64, u64)> = owned
                    .iter()
                    .map(|(u, _)| (unique_ranges[*u].0, unique_ranges[*u].1))
                    .collect();
                match store
                    .zarr_fetch_ranges_validated(uri, &reqs, remote_val.as_ref())
                    .await
                {
                    Ok(fetched) => {
                        if fetched.len() != owned.len() {
                            let err = Arc::new(IoError::Fs(std::io::Error::new(
                                std::io::ErrorKind::UnexpectedEof,
                                format!(
                                    "zarr_fetch_ranges returned {} items for {} requested ranges",
                                    fetched.len(),
                                    owned.len()
                                ),
                            )));
                            for (_, flight) in owned {
                                flight.finish_err(Arc::clone(&err));
                            }
                            return Err(ZarrError::Io {
                                key: cogzilla_io::redact_http_url(uri),
                                message: err.to_string(),
                            });
                        }
                        for ((u_idx, flight), data) in owned.into_iter().zip(fetched) {
                            let expected_len = unique_ranges[u_idx].1;
                            if data.len() as u64 != expected_len {
                                let err = Arc::new(IoError::Fs(std::io::Error::new(
                                    std::io::ErrorKind::UnexpectedEof,
                                    format!(
                                        "range response length mismatch: got {} bytes, expected {expected_len}",
                                        data.len()
                                    ),
                                )));
                                flight.finish_err(Arc::clone(&err));
                                return Err(ZarrError::Io {
                                    key: cogzilla_io::redact_http_url(uri),
                                    message: err.to_string(),
                                });
                            }
                            // Retention boundary: create one tight Bytes allocation so caching a
                            // child slice never pins a multi-MiB coalesced span response in RAM.
                            let compact = Bytes::copy_from_slice(&data);
                            let raw = compact.to_vec();
                            flight.finish_ok(compact);
                            fill_range_slots(&mut out, &unique_ranges[u_idx].3, raw);
                        }
                    }
                    Err(err) => {
                        if allow_not_found && is_not_found_io_err(&err) {
                            for (_, flight) in owned {
                                flight.finish_missing();
                            }
                            // Leave these slots as None so callers distinguish missing objects.
                        } else {
                            let shared_err = Arc::new(err);
                            for (_, flight) in owned {
                                flight.finish_err(Arc::clone(&shared_err));
                            }
                            return map_range_fetch_err(
                                uri,
                                allow_not_found,
                                ranges.len(),
                                IoError::Shared(shared_err),
                            );
                        }
                    }
                }
            }

            // Await any joined follower flights; if an owner was cancelled before publishing,
            // re-queue those ranges for another claim pass.
            let mut retry = Vec::new();
            for (u_idx, mut rx) in followers {
                let outcome = loop {
                    if let Some(res) = rx.borrow().clone() {
                        break Some(res);
                    }
                    if rx.changed().await.is_err() {
                        break None;
                    }
                };
                match outcome {
                    Some(Ok(Some(bytes))) => {
                        fill_range_slots(&mut out, &unique_ranges[u_idx].3, bytes.to_vec());
                    }
                    Some(Ok(None)) => {
                        if !allow_not_found {
                            return Err(ZarrError::UpstreamError {
                                key: cogzilla_io::redact_http_url(uri),
                                detail: "HTTP 404 Not Found".to_string(),
                            });
                        }
                        // Missing object/range — leave slots as None.
                    }
                    Some(Err(shared_err)) => {
                        return map_range_fetch_err(
                            uri,
                            allow_not_found,
                            ranges.len(),
                            IoError::Shared(shared_err),
                        );
                    }
                    None => {
                        // Owner was dropped/cancelled before publishing: re-claim cleanly.
                        retry.push(u_idx);
                    }
                }
            }

            pending = retry;
        }
        Ok(out)
    }

    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    {
        let mut misses: Vec<usize> = Vec::new();
        for (u_idx, (_, _, cache_key, slots)) in unique_ranges.iter().enumerate() {
            if let Some(hit) = caches.remote_chunks.get(cache_key) {
                fill_range_slots(&mut out, slots, hit.to_vec());
            } else {
                misses.push(u_idx);
            }
        }
        if !misses.is_empty() {
            let remote_epoch = caches.remote_chunks.clear_epoch();
            let reqs: Vec<(u64, u64)> = misses
                .iter()
                .map(|&u| (unique_ranges[u].0, unique_ranges[u].1))
                .collect();
            match store
                .zarr_fetch_ranges_validated(uri, &reqs, remote_val.as_ref())
                .await
            {
                Ok(fetched) => {
                    for (u_idx, data) in misses.into_iter().zip(fetched) {
                        let compact = Bytes::copy_from_slice(&data);
                        let raw = compact.to_vec();
                        caches.remote_chunks.put_if_epoch(
                            Arc::clone(&unique_ranges[u_idx].2),
                            compact,
                            remote_epoch,
                        );
                        fill_range_slots(&mut out, &unique_ranges[u_idx].3, raw);
                    }
                }
                Err(err) => {
                    return map_range_fetch_err(uri, allow_not_found, ranges.len(), err);
                }
            }
        }
        Ok(out)
    }
}

async fn store_get_object<S: ZarrByteStore>(
    store: &S,
    caches: &ZarrCaches,
    uri: &str,
    revision: Option<&ZarrSourceRevision>,
    max_bytes: usize,
) -> Result<Option<Vec<u8>>, ZarrError> {
    let scope = revision.map(ZarrSourceRevision::cache_scope_key);
    let cache_key = scoped_cache_key(uri, scope.as_deref());
    caches
        .remote_chunks
        .get_or_fetch(&cache_key, || async {
            match store.get_bytes_capped(uri, max_bytes).await {
                Ok(bytes) => Ok(Some(bytes)),
                Err(err) => map_io_err_external(cogzilla_io::redact_http_url(uri), err),
            }
        })
        .await
}

impl<S: ZarrByteStore> ByteStoreZarrAdapter<S> {
    /// Construct a [`ByteStoreZarrAdapter`] from a store URL/path, `ByteStore`, and [`ZarrCaches`].
    ///
    /// Enforces `COGZILLA_ALLOWED_URL_PREFIXES` via [`cogzilla_io::check_uri_allowed`] on native
    /// targets when the `native-io` feature is enabled (without `native-io`, the allowlist check
    /// is a no-op), routes local filesystem paths through `FsStore` when `store.zarr_is_local_fs()`
    /// is true, and routes all other URIs (`http://`, `s3://`, `gs://`, `az://`, `mem://`, etc.)
    /// through `ByteStore`.
    pub fn from_url(raw_url: &str, store: S, caches: Arc<ZarrCaches>) -> Result<Self, ZarrError> {
        let trimmed = raw_url.trim();
        if trimmed.is_empty() {
            return Err(ZarrError::InvalidSelection {
                detail: "missing required 'url' parameter".into(),
            });
        }
        if cogzilla_io::check_uri_allowed(trimmed).is_err() {
            return Err(ZarrError::Forbidden(cogzilla_io::redact_http_url(trimmed)));
        }
        if is_remote_zarr_uri(trimmed) {
            return Ok(Self::ByteStore {
                base_uri: trimmed.trim_end_matches('/').to_string(),
                store,
                caches,
                is_remote: true,
                revision: None,
            });
        }
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        if store.zarr_is_local_fs() {
            if let Some(scheme_pos) = trimmed.find("://") {
                let scheme = &trimmed[..scheme_pos];
                if scheme != "file" {
                    return Err(ZarrError::InvalidSelection {
                        detail: format!("unsupported Zarr URL scheme '{scheme}://'"),
                    });
                }
            }
            let local_path = match cogzilla_io::strip_file_uri_prefix(trimmed) {
                Ok(Some(p)) => p,
                Ok(None) => trimmed,
                Err(_) => {
                    return Err(ZarrError::InvalidSelection {
                        detail: format!(
                            "invalid file:// URI {:?}",
                            cogzilla_io::redact_http_url(trimmed)
                        ),
                    });
                }
            };
            let p = PathBuf::from(local_path);
            if !p.exists() {
                return Err(ZarrError::NotFound {
                    key: cogzilla_io::redact_http_url(trimmed),
                });
            }
            if p.is_file() {
                let root = p
                    .parent()
                    .filter(|parent| !parent.as_os_str().is_empty())
                    .unwrap_or_else(|| std::path::Path::new("."));
                return Ok(Self::Local {
                    fs: FsStore::new(root),
                    store,
                    caches,
                    single_file: Some(p),
                });
            }
            return Ok(Self::Local {
                fs: FsStore::new(p),
                store,
                caches,
                single_file: None,
            });
        }
        // Generic ByteStore (e.g. MemoryByteStore `mem://...`, FetchByteStore, etc.)
        Ok(Self::ByteStore {
            base_uri: trimmed.trim_end_matches('/').to_string(),
            store,
            caches,
            is_remote: false,
            revision: None,
        })
    }
}

/// Icechunk mutable repository objects (`repo` in spec v2, `refs/...` in spec v1, and
/// `config.yaml` virtual-chunk-container configuration) must never be cached in the unscoped
/// URL-keyed `remote_chunks` cache so ref advances and config updates are always observed (#1703).
/// Snapshots, manifests, and chunks are content-addressed and remain cached in `remote_chunks`.
pub(crate) fn is_mutable_icechunk_ref_key(key: &str) -> bool {
    let trimmed = key.trim_start_matches('/');
    trimmed == "repo" || trimmed == "config.yaml" || trimmed.starts_with("refs/")
}

/// Borrowed view of [`ByteStoreZarrAdapter`] whose [`ZarrStore::get`] bypasses the URL-keyed
/// `remote_chunks` cache so mutable Icechunk ref resolution and probing always read fresh bytes
/// from origin.
pub(crate) struct UncachedByteStoreZarrAdapter<'a, S: ByteStore>(&'a ByteStoreZarrAdapter<S>);

impl<S: ByteStore> ByteStoreZarrAdapter<S> {
    pub(crate) fn uncached(&self) -> UncachedByteStoreZarrAdapter<'_, S> {
        UncachedByteStoreZarrAdapter(self)
    }

    /// Return a clone of this adapter whose `remote_chunks`, `shard_indexes`, and `decoded_chunks`
    /// cache keys are scoped to `rev`.
    ///
    /// Carrying the typed [`ZarrSourceRevision`] keeps root metadata identity, mutable data
    /// generations, and immutable snapshots distinct without string-encoding or parsing suffixes.
    pub(crate) fn with_revision(&self, rev: &ZarrSourceRevision) -> Self {
        let mut cloned = self.clone();
        if let Self::ByteStore { revision, .. } = &mut cloned {
            *revision = Some(Arc::new(rev.clone()));
        }
        cloned
    }
}

impl<S: ZarrByteStore> ZarrStore for UncachedByteStoreZarrAdapter<'_, S> {
    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        match self.0 {
            ByteStoreZarrAdapter::ByteStore {
                base_uri, store, ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let store = store.clone();
                let key_owned = key.to_string();
                Box::pin(async move {
                    match store
                        .get_bytes_capped(&uri, cogzilla_zarr::MAX_DECODED_CHUNK_BYTES)
                        .await
                    {
                        Ok(bytes) => Ok(Some(bytes.to_vec())),
                        Err(err) => map_io_err(key_owned, err),
                    }
                })
            }
            other => other.get(key),
        }
    }

    fn get_range<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.0.get_range(key, start, end)
    }

    fn size<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<u64>, ZarrError>> {
        self.0.size(key)
    }

    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        self.0.list_dir(prefix)
    }

    fn list_prefix_objects<'a>(
        &'a self,
        prefix: &'a str,
        max_keys: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        self.0.list_prefix_objects(prefix, max_keys)
    }

    fn is_remote_store(&self) -> bool {
        self.0.is_remote_store()
    }
}

/// Compute a local filesystem freshness stamp (`mtime_ns`, `len`, and Unix `ino`) for `path`.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) fn local_path_stamp(path: &std::path::Path) -> Option<String> {
    let m = std::fs::metadata(path).ok()?;
    Some(cogzilla_raster::LocalFileIdentity::from_metadata(&m).to_zarr_validator())
}

/// Owned backing adapter for [`super::kerchunk_parquet::ParquetRefStore`] that bypasses the
/// URL-keyed `remote_chunks` and `shard_indexes` caches when reading mutable `refs.<N>.parq`
/// partition files, while still using `remote_chunks` for external virtual-chunk targets.
///
/// Also implements [`super::kerchunk_parquet::ParquetKeyValidator`] so each cached partition file
/// can be revalidated independently via local `stat` (`mtime`, `len`, `ino`) or remote `HEAD` /
/// cloud metadata ETag probes.
pub(crate) struct ParquetRefInnerAdapter<S: ByteStore>(pub(crate) ByteStoreZarrAdapter<S>);

impl<S: ByteStore> Clone for ParquetRefInnerAdapter<S> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<S: ZarrByteStore> super::kerchunk_parquet::ParquetKeyValidator for ParquetRefInnerAdapter<S> {
    fn probe_key<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Option<String>> {
        let trimmed = key.trim_start_matches('/');
        match &self.0 {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            ByteStoreZarrAdapter::Local { fs, .. } => {
                let path = fs.root().join(trimmed);
                Box::pin(async move { local_path_stamp(&path) })
            }
            ByteStoreZarrAdapter::ByteStore {
                base_uri, store, ..
            } => {
                let uri = format!("{base_uri}/{trimmed}");
                let store = store.clone();
                Box::pin(async move { store.zarr_head_validator(&uri).await })
            }
            ByteStoreZarrAdapter::Virtual(_) => Box::pin(async { None }),
        }
    }
}

impl<S: ZarrByteStore> ZarrStore for ParquetRefInnerAdapter<S> {
    fn has_decoded_chunk_cache(&self) -> bool { self.0.has_decoded_chunk_cache() }
    fn decoded_chunk_token(&self) -> DecodedChunkToken { self.0.decoded_chunk_token() }
    fn get_decoded_chunk_at(&self, key: &str, token: DecodedChunkToken) -> Option<Arc<ValidatedChunkEntry>> { self.0.get_decoded_chunk_at(key, token) }
    fn put_decoded_chunk_at(&self, key: &str, token: DecodedChunkToken, entry: Arc<ValidatedChunkEntry>) { self.0.put_decoded_chunk_at(key, token, entry); }
    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> { self.0.get(key) }
    fn get_range<'a>(&'a self, key: &'a str, start: u64, end: u64) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> { self.get_range_validated(key, start, end, None) }
    fn get_range_with_validator<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<cogzilla_zarr::store::RangeWithValidator>, ZarrError>> {
        self.0.get_range_with_validator(key, start, end)
    }

    fn get_range_validated<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
        validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        match &self.0 {
            ByteStoreZarrAdapter::ByteStore { base_uri, store, .. } => {
                let uri = join_uri(base_uri, key);
                let store = store.clone();
                let key_owned = key.to_string();
                let remote_val = validator.and_then(decode_remote_validator);
                Box::pin(async move {
                    if start >= end {
                        return Ok(Some(Vec::new()));
                    }
                    match store.zarr_fetch_range_with_meta(&uri, start, end, remote_val.as_ref()).await {
                        Ok(rr) => Ok(Some(rr.bytes.to_vec())),
                        Err(err) => map_io_err(key_owned, err),
                    }
                })
            }
            other => other.get_range_validated(key, start, end, validator),
        }
    }

    fn size<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<u64>, ZarrError>> {
        match &self.0 {
            ByteStoreZarrAdapter::ByteStore { base_uri, store, .. } => {
                let uri = join_uri(base_uri, key);
                let store = store.clone();
                let key_owned = key.to_string();
                Box::pin(async move {
                    match store.zarr_fetch_size(&uri).await {
                        Ok(size) => Ok(size),
                        Err(err) => map_io_err(key_owned, err),
                    }
                })
            }
            other => other.size(key),
        }
    }

    fn get_suffix_with_size<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<(Vec<u8>, u64)>, ZarrError>> {
        Box::pin(async move {
            Ok(self.get_suffix_with_size_and_validator(key, suffix_bytes).await?.map(|(b, sz, _)| (b, sz)))
        })
    }

    fn get_suffix_with_size_and_validator<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<cogzilla_zarr::store::SuffixWithSizeAndValidator>, ZarrError>> {
        match &self.0 {
            ByteStoreZarrAdapter::ByteStore { base_uri, store, .. } => {
                let uri = join_uri(base_uri, key);
                let store = store.clone();
                let key_owned = key.to_string();
                Box::pin(async move {
                    match fetch_suffix_with_size_retry(
                        &store,
                        &uri,
                        suffix_bytes,
                        suffix_bytes,
                        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                        None,
                    )
                    .await
                    {
                        Ok(Some(f)) => Ok(Some((f.bytes.to_vec(), f.total_size, f.validator))),
                        Ok(None) => Ok(None),
                        Err(err) => map_io_err(key_owned, err),
                    }
                })
            }
            other => other.get_suffix_with_size_and_validator(key, suffix_bytes),
        }
    }

    fn get_ranges_for_key<'a>(&'a self, key: &'a str, ranges: &'a [(u64, u64)]) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        self.get_ranges_for_key_validated(key, ranges, None)
    }

    fn get_ranges_for_key_validated<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [(u64, u64)],
        validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        match &self.0 {
            ByteStoreZarrAdapter::ByteStore { base_uri, store, .. } => {
                let uri = join_uri(base_uri, key);
                let store = store.clone();
                let ranges_owned = ranges.to_vec();
                let remote_val = validator.and_then(decode_remote_validator);
                Box::pin(async move {
                    if ranges_owned.is_empty() {
                        return Ok(Vec::new());
                    }
                    let mut out: Vec<Option<Vec<u8>>> = vec![None; ranges_owned.len()];
                    let mut reqs: Vec<(usize, u64, u64)> = Vec::new();
                    for (idx, &(start, len)) in ranges_owned.iter().enumerate() {
                        if len == 0 {
                            out[idx] = Some(Vec::new());
                            continue;
                        }
                        if start.checked_add(len).is_none() {
                            return Err(byte_range_overflow_err(&uri, start, len));
                        }
                        reqs.push((idx, start, len));
                    }
                    if reqs.is_empty() {
                        return Ok(out);
                    }
                    let fetch_reqs: Vec<(u64, u64)> = reqs.iter().map(|&(_, s, l)| (s, l)).collect();
                    match store.zarr_fetch_ranges_validated(&uri, &fetch_reqs, remote_val.as_ref()).await {
                        Ok(fetched) => {
                            for ((idx, _, _), data) in reqs.into_iter().zip(fetched) {
                                out[idx] = Some(data.to_vec());
                            }
                            Ok(out)
                        }
                        Err(err) => map_range_fetch_err(&uri, true, ranges_owned.len(), err),
                    }
                })
            }
            other => other.get_ranges_for_key_validated(key, ranges, validator),
        }
    }

    fn list_dir<'a>(&'a self, prefix: &'a str) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> { self.0.list_dir(prefix) }
    fn list_prefix_objects<'a>(&'a self, prefix: &'a str, max_keys: usize) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> { self.0.list_prefix_objects(prefix, max_keys) }
    fn virtual_resolver(&self) -> Option<&dyn cogzilla_zarr::VirtualChunkResolver> { self.0.virtual_resolver() }
    fn is_remote_store(&self) -> bool { self.0.is_remote_store() }
    fn check_external_uri(&self, uri: &str) -> Result<(), ZarrError> { self.0.check_external_uri(uri) }
    fn get_external_ranges<'a>(&'a self, uri: &'a str, ranges: &'a [(u64, u64)]) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> { self.0.get_external_ranges(uri, ranges) }
    fn get_external_object<'a>(&'a self, uri: &'a str, max_bytes: usize) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> { self.0.get_external_object(uri, max_bytes) }
}

impl<S: ZarrByteStore> ZarrStore for ByteStoreZarrAdapter<S> {
    fn has_decoded_chunk_cache(&self) -> bool {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { .. } => false,
            Self::ByteStore { caches, .. } => caches.decoded_chunks.is_enabled(),
            Self::Virtual(vs) => vs.has_decoded_chunk_cache(),
        }
    }

    fn decoded_chunk_token(&self) -> DecodedChunkToken {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { .. } => DecodedChunkToken::default(),
            Self::ByteStore { caches, .. } => DecodedChunkToken {
                clear_epoch: caches.decoded_chunks.clear_epoch(),
                refs_generation: None,
            },
            Self::Virtual(vs) => vs.decoded_chunk_token(),
        }
    }

    fn get_decoded_chunk_at(&self, key: &str, token: DecodedChunkToken) -> Option<Arc<ValidatedChunkEntry>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { .. } => None,
            Self::ByteStore {
                base_uri,
                caches,
                revision,
                ..
            } => {
                if caches.decoded_chunks.clear_epoch() != token.clear_epoch {
                    return None;
                }
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let scope = revision.as_deref().map(ZarrSourceRevision::cache_scope_key);
                let cache_key = scoped_cache_key(&uri, scope.as_deref());
                caches.decoded_chunks.get(&cache_key)
            }
            Self::Virtual(vs) => vs.get_decoded_chunk_at(key, token),
        }
    }

    fn put_decoded_chunk_at(&self, key: &str, token: DecodedChunkToken, entry: Arc<ValidatedChunkEntry>) {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { .. } => {}
            Self::ByteStore {
                base_uri,
                caches,
                revision,
                ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let scope = revision.as_deref().map(ZarrSourceRevision::cache_scope_key);
                let cache_key = scoped_cache_key(&uri, scope.as_deref());
                caches
                    .decoded_chunks
                    .put_if_epoch(Arc::from(cache_key), entry, token.clear_epoch);
            }
            Self::Virtual(vs) => vs.put_decoded_chunk_at(key, token, entry),
        }
    }

    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.get(key),
            Self::ByteStore {
                base_uri,
                store,
                caches,
                revision,
                ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let root_scope = revision.as_deref().map(ZarrSourceRevision::root_scope_key);
                let generation = revision
                    .as_deref()
                    .map_or(0, ZarrSourceRevision::data_generation_u64);
                let cache_key = scoped_cache_key(&uri, root_scope.as_deref());
                let store = store.clone();
                let caches = Arc::clone(caches);
                let key_owned = key.to_string();
                let bypass_cache = is_mutable_icechunk_ref_key(key);
                Box::pin(async move {
                    if bypass_cache {
                        return match store
                            .get_bytes_capped(&uri, cogzilla_zarr::MAX_DECODED_CHUNK_BYTES)
                            .await
                        {
                            Ok(bytes) => Ok(Some(bytes.to_vec())),
                            Err(err) => map_io_err(key_owned, err),
                        };
                    }
                    caches
                        .remote_chunks
                        .get_or_revalidate(&cache_key, generation, |known| async move {
                            match store
                                .zarr_get_object(
                                    &uri,
                                    cogzilla_zarr::MAX_DECODED_CHUNK_BYTES,
                                    known.as_ref(),
                                )
                                .await
                            {
                                Ok(read) => Ok(Some(read)),
                                Err(err) => map_io_err(key_owned, err),
                            }
                        })
                        .await
                })
            }
            Self::Virtual(vs) => vs.get(key),
        }
    }

    fn get_resolved_store_key<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        match self {
            Self::Virtual(vs) => vs.get_resolved_store_key(key),
            _ => self.get(key),
        }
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
    ) -> BoxFuture<'a, Result<Option<cogzilla_zarr::store::RangeWithValidator>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.get_range_with_validator(key, start, end),
            Self::ByteStore {
                base_uri, store, ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let store = store.clone();
                let key_owned = key.to_string();
                Box::pin(async move {
                    if start >= end {
                        return Ok(Some((Vec::new(), None)));
                    }
                    match store.zarr_fetch_range_with_meta(&uri, start, end, None).await {
                        Ok(rr) => {
                            let val = encode_remote_validator(
                                rr.etag.as_deref(),
                                rr.last_modified.as_deref(),
                            );
                            Ok(Some((rr.bytes.to_vec(), val)))
                        }
                        Err(err) => map_io_err(key_owned, err),
                    }
                })
            }
            Self::Virtual(vs) => vs.get_range_with_validator(key, start, end),
        }
    }

    fn get_range_validated<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
        validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.get_range_validated(key, start, end, validator),
            Self::ByteStore {
                base_uri,
                store,
                caches,
                revision,
                ..
            } => {
                let uri = join_uri(base_uri, key);
                let revision = revision.clone();
                let store = store.clone();
                let caches = Arc::clone(caches);
                let validator_owned = validator.map(str::to_string);
                Box::pin(async move {
                    if start >= end {
                        return Ok(Some(Vec::new()));
                    }
                    let mut res = fetch_ranges_or_invalidate(
                        &store,
                        &caches,
                        &uri,
                        revision.as_deref(),
                        &[(start, end - start)],
                        validator_owned.as_deref(),
                    )
                    .await?;
                    Ok(res.pop().flatten())
                })
            }
            Self::Virtual(vs) => vs.get_range_validated(key, start, end, validator),
        }
    }

    fn size<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<u64>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.size(key),
            Self::ByteStore {
                base_uri,
                store,
                caches,
                revision,
                ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let full_scope = revision.as_deref().map(ZarrSourceRevision::cache_scope_key);
                let cache_key = scoped_cache_key(&uri, full_scope.as_deref());
                let store = store.clone();
                let caches = Arc::clone(caches);
                let key_owned = key.to_string();
                Box::pin(async move {
                    caches
                        .remote_chunks
                        .get_or_fetch_size(&cache_key, || async {
                            match store.zarr_fetch_size(&uri).await {
                                Ok(size) => Ok(size),
                                Err(err) => map_io_err(key_owned, err),
                            }
                        })
                        .await
                })
            }
            Self::Virtual(vs) => vs.size(key),
        }
    }

    fn get_suffix_with_size<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<(Vec<u8>, u64)>, ZarrError>> {
        Box::pin(async move {
            Ok(self
                .get_suffix_with_size_and_validator(key, suffix_bytes)
                .await?
                .map(|(raw, total_size, _)| (raw, total_size)))
        })
    }

    fn get_suffix_with_size_and_validator<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<cogzilla_zarr::store::SuffixWithSizeAndValidator>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.get_suffix_with_size_and_validator(key, suffix_bytes),
            Self::ByteStore {
                base_uri,
                store,
                caches,
                revision,
                ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
                let full_scope = revision.as_deref().map(ZarrSourceRevision::cache_scope_key);
                #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
                let cache_key =
                    scoped_suffix_cache_key(&uri, full_scope.as_deref(), suffix_bytes);
                #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
                let size_key = scoped_cache_key(&uri, full_scope.as_deref());
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                let revision = revision.clone();
                let store = store.clone();
                let caches = Arc::clone(caches);
                let key_owned = key.to_string();
                Box::pin(async move {
                    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                    {
                        Ok(resolve_or_claim_shard_tail_flight(
                            &store,
                            &caches,
                            &uri,
                            key_owned,
                            revision.as_deref(),
                            suffix_bytes,
                            None,
                        )
                        .await?
                        .map(|(tail, _start, total_size, validator)| {
                            // A speculative winner may broadcast a wider tail; slice the exact
                            // trailing `suffix_bytes` footer.
                            let keep = (tail.len() as u64).min(suffix_bytes) as usize;
                            (tail[tail.len() - keep..].to_vec(), total_size, validator)
                        }))
                    }
                    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
                    caches
                        .shard_indexes
                        .get_or_fetch_with_validator(&cache_key, || async {
                            let size_epoch = caches.remote_chunks.size_clear_epoch();
                            match store.zarr_fetch_suffix_with_meta(&uri, suffix_bytes).await {
                                Ok(Some(rr)) => {
                                    if let Some(total_size) = rr.total_size {
                                        caches.remote_chunks.record_size_if_epoch(
                                            &size_key,
                                            Some(total_size),
                                            size_epoch,
                                        );
                                        let val = encode_remote_validator(
                                            rr.etag.as_deref(),
                                            rr.last_modified.as_deref(),
                                        );
                                        return Ok(Some((rr.bytes, total_size, val)));
                                    }
                                }
                                Ok(None) => {}
                                Err(err) => return map_io_err(key_owned.clone(), err),
                            }
                            let Some(total_size) = caches
                                .remote_chunks
                                .get_or_fetch_size(&size_key, || async {
                                    match store.zarr_fetch_size(&uri).await {
                                        Ok(sz) => Ok(sz),
                                        Err(err) => map_io_err(key_owned.clone(), err),
                                    }
                                })
                                .await?
                            else {
                                return Ok(None);
                            };
                            let start = total_size.saturating_sub(suffix_bytes);
                            match store
                                .zarr_fetch_range_with_meta(&uri, start, total_size, None)
                                .await
                            {
                                Ok(rr) => {
                                    let val = encode_remote_validator(
                                        rr.etag.as_deref(),
                                        rr.last_modified.as_deref(),
                                    );
                                    Ok(Some((rr.bytes, total_size, val)))
                                }
                                Err(err) => map_io_err(key_owned, err),
                            }
                        })
                        .await
                })
            }
            Self::Virtual(vs) => vs.get_suffix_with_size_and_validator(key, suffix_bytes),
        }
    }

    fn get_shard_index_tail<'a>(
        &'a self,
        key: &'a str,
        index_bytes: u64,
        demanded_chunks: usize,
        total_inner_chunks: usize,
        uncompressed_shard_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<cogzilla_zarr::ShardIndexTail>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.get_shard_index_tail(
                key,
                index_bytes,
                demanded_chunks,
                total_inner_chunks,
                uncompressed_shard_bytes,
            ),
            Self::ByteStore {
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                base_uri,
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                store,
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                caches,
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                revision,
                ..
            } => {
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                let (uri, revision, store, caches) = (
                    format!("{base_uri}/{}", key.trim_start_matches('/')),
                    revision.clone(),
                    store.clone(),
                    Arc::clone(caches),
                );
                let key_owned = key.to_string();
                Box::pin(async move {
                    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                    {
                        Ok(resolve_or_claim_shard_tail_flight(
                            &store,
                            &caches,
                            &uri,
                            key_owned,
                            revision.as_deref(),
                            index_bytes,
                            Some(SpeculativeTailParams {
                                demanded_chunks,
                                total_inner_chunks,
                                uncompressed_shard_bytes,
                            }),
                        )
                        .await?
                        .map(|(bytes, start, total_size, validator)| {
                            cogzilla_zarr::ShardIndexTail {
                                raw: bytes.to_vec(),
                                start,
                                total_size,
                                validator,
                            }
                        }))
                    }

                    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
                    {
                        let Some((raw, total_size, validator)) = self
                            .get_suffix_with_size_and_validator(&key_owned, index_bytes)
                            .await?
                        else {
                            return Ok(None);
                        };
                        let start = total_size.saturating_sub(raw.len() as u64);
                        Ok(Some(cogzilla_zarr::ShardIndexTail {
                            raw,
                            start,
                            total_size,
                            validator,
                        }))
                    }
                })
            }
            Self::Virtual(vs) => vs.get_shard_index_tail(
                key,
                index_bytes,
                demanded_chunks,
                total_inner_chunks,
                uncompressed_shard_bytes,
            ),
        }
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
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.get_ranges_for_key_validated(key, ranges, validator),
            Self::ByteStore {
                base_uri,
                store,
                caches,
                revision,
                ..
            } => {
                let uri = join_uri(base_uri, key);
                let store = store.clone();
                let caches = Arc::clone(caches);
                let revision = revision.clone();
                let validator_owned = validator.map(str::to_string);
                Box::pin(async move {
                    fetch_ranges_or_invalidate(
                        &store,
                        &caches,
                        &uri,
                        revision.as_deref(),
                        ranges,
                        validator_owned.as_deref(),
                    )
                    .await
                })
            }
            Self::Virtual(vs) => vs.get_ranges_for_key_validated(key, ranges, validator),
        }
    }

    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.list_dir(prefix),
            Self::ByteStore { .. } => Box::pin(async { Ok(None) }),
            Self::Virtual(vs) => vs.list_dir(prefix),
        }
    }

    fn list_prefix_objects<'a>(
        &'a self,
        prefix: &'a str,
        max_keys: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        match self {
            Self::Virtual(s) => s.list_prefix_objects(prefix, max_keys),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.list_prefix_objects(prefix, max_keys),
            Self::ByteStore {
                base_uri, store, ..
            } => {
                let p = prefix.trim_start_matches('/');
                let uri_prefix = if p.is_empty() {
                    format!("{base_uri}/")
                } else {
                    format!("{base_uri}/{p}")
                };
                let store = store.clone();
                Box::pin(async move {
                    match store.zarr_list_prefix(&uri_prefix, max_keys).await {
                        Ok(list) => Ok(list),
                        Err(IoError::Unsupported(d)) => {
                            Err(ZarrError::UnsupportedOperation { detail: d })
                        }
                        Err(e) => map_io_err(cogzilla_io::redact_http_url(&uri_prefix), e),
                    }
                })
            }
        }
    }

    fn virtual_resolver(&self) -> Option<&dyn cogzilla_zarr::VirtualChunkResolver> {
        match self {
            Self::Virtual(vs) => vs.virtual_resolver(),
            _ => None,
        }
    }

    fn is_remote_store(&self) -> bool {
        match self {
            Self::ByteStore { is_remote, .. } => *is_remote,
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { .. } => false,
            Self::Virtual(vs) => vs.is_remote_store(),
        }
    }

    fn check_external_uri(&self, uri: &str) -> Result<(), ZarrError> {
        if self.is_remote_store() && cogzilla_zarr::is_local_or_non_remote_uri(uri) {
            return Err(ZarrError::Forbidden(cogzilla_io::redact_http_url(uri)));
        }
        if cogzilla_io::check_uri_allowed(uri).is_err() {
            return Err(ZarrError::Forbidden(cogzilla_io::redact_http_url(uri)));
        }
        if let Self::Virtual(vs) = self {
            vs.check_external_uri(uri)?;
        }
        Ok(())
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local {
                fs, store, caches, ..
            } => {
                let store = store.clone();
                let caches = Arc::clone(caches);
                Box::pin(async move {
                    self.check_external_uri(uri)?;
                    if is_remote_zarr_uri(uri) {
                        store_get_ranges(&store, &caches, uri, None, ranges, false).await
                    } else {
                        fs.get_external_ranges(uri, ranges).await
                    }
                })
            }
            Self::ByteStore {
                store,
                caches,
                revision,
                ..
            } => {
                let store = store.clone();
                let caches = Arc::clone(caches);
                let revision = revision.clone();
                Box::pin(async move {
                    self.check_external_uri(uri)?;
                    store_get_ranges(&store, &caches, uri, revision.as_deref(), ranges, false)
                        .await
                })
            }
            Self::Virtual(vs) => vs.get_external_ranges(uri, ranges),
        }
    }

    fn get_external_object<'a>(
        &'a self,
        uri: &'a str,
        max_bytes: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local {
                fs, store, caches, ..
            } => {
                let store = store.clone();
                let caches = Arc::clone(caches);
                Box::pin(async move {
                    self.check_external_uri(uri)?;
                    if is_remote_zarr_uri(uri) {
                        store_get_object(&store, &caches, uri, None, max_bytes).await
                    } else {
                        fs.get_external_object(uri, max_bytes).await
                    }
                })
            }
            Self::ByteStore {
                store,
                caches,
                revision,
                ..
            } => {
                let store = store.clone();
                let caches = Arc::clone(caches);
                let revision = revision.clone();
                Box::pin(async move {
                    self.check_external_uri(uri)?;
                    store_get_object(&store, &caches, uri, revision.as_deref(), max_bytes).await
                })
            }
            Self::Virtual(vs) => vs.get_external_object(uri, max_bytes),
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
