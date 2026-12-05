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
use cogzilla_zarr::{DecodedChunkToken, ZarrError, ZarrStore};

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
        let reqs_res: Result<Vec<TileByteReq>, IoError> = ranges
            .iter()
            .enumerate()
            .map(|(slot, &(offset, len))| {
                if offset.checked_add(len).is_none() {
                    return Err(IoError::InvalidUri(format!(
                        "byte range {offset}+{len} overflows u64 for {}",
                        cogzilla_io::redact_http_url(&uri_owned)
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
            .collect();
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
        let reqs_res: Result<Vec<TileByteReq>, IoError> = ranges
            .iter()
            .enumerate()
            .map(|(slot, &(offset, len))| {
                if offset.checked_add(len).is_none() {
                    return Err(IoError::InvalidUri(format!(
                        "byte range {offset}+{len} overflows u64 for {}",
                        cogzilla_io::redact_http_url(&uri_owned)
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
            .collect();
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

impl ZarrByteStore for MemoryByteStore {}

#[cfg(target_arch = "wasm32")]
impl ZarrByteStore for cogzilla_io::FetchByteStore {}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl ZarrByteStore for cogzilla_io::CogSource {}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl ZarrByteStore for cogzilla_io::CogStore {
    fn zarr_list_prefix(
        &self,
        uri_prefix: &str,
        max_keys: usize,
    ) -> impl Future<Output = Result<Option<Vec<String>>, IoError>> + MaybeSend {
        let io = self.clone();
        let prefix = uri_prefix.to_string();
        async move { io.list_uri_prefix(&prefix, max_keys).await.map(Some) }
    }

    fn zarr_head_validator(
        &self,
        uri: &str,
    ) -> impl Future<Output = Option<String>> + MaybeSend {
        let io = self.clone();
        let uri_owned = uri.to_string();
        async move { io.head_uri_validator(&uri_owned).await }
    }

    fn zarr_get_object(
        &self,
        uri: &str,
        max_bytes: usize,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<ConditionalBytes, IoError>> + MaybeSend {
        let io = self.clone();
        let uri_owned = uri.to_string();
        let val = validator.cloned();
        async move {
            io.fetch_uri_bytes_conditional(&uri_owned, max_bytes, val.as_ref())
                .await
        }
    }

    fn zarr_is_unchanged(
        &self,
        uri: &str,
        validator: &RemoteValidator,
    ) -> impl Future<Output = bool> + MaybeSend {
        let io = self.clone();
        let uri_owned = uri.to_string();
        let val = validator.clone();
        async move { io.revalidate_uri(&uri_owned, &val).await.unwrap_or(false) }
    }

    fn zarr_remote_cache_ttl(&self) -> Duration {
        self.remote_cache_ttl()
    }

    fn zarr_max_open_uris(&self) -> usize {
        self.max_open_uris()
    }

    fn zarr_is_local_fs(&self) -> bool {
        true
    }

    fn zarr_fetch_ranges(
        &self,
        uri: &str,
        ranges: &[(u64, u64)],
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        let io = self.clone();
        let uri_owned = uri.to_string();
        let reqs = ranges.to_vec();
        async move { io.fetch_uri_ranges(&uri_owned, &reqs).await }
    }

    fn zarr_fetch_ranges_validated(
        &self,
        uri: &str,
        ranges: &[(u64, u64)],
        validator: Option<&cogzilla_io::RemoteValidator>,
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        let io = self.clone();
        let uri_owned = uri.to_string();
        let reqs = ranges.to_vec();
        let val = validator.cloned();
        async move {
            io.fetch_uri_ranges_validated(&uri_owned, &reqs, val.as_ref())
                .await
        }
    }

    fn zarr_fetch_suffix_with_meta(
        &self,
        uri: &str,
        suffix_bytes: u64,
    ) -> impl Future<Output = Result<Option<cogzilla_io::RangeResponse>, IoError>> + MaybeSend {
        let io = self.clone();
        let uri_owned = uri.to_string();
        async move { io.fetch_uri_suffix_with_meta(&uri_owned, suffix_bytes).await }
    }

    fn zarr_fetch_range_with_meta(
        &self,
        uri: &str,
        start: u64,
        end: u64,
        validator: Option<&cogzilla_io::RemoteValidator>,
    ) -> impl Future<Output = Result<cogzilla_io::RangeResponse, IoError>> + MaybeSend {
        let io = self.clone();
        let uri_owned = uri.to_string();
        let val = validator.cloned();
        async move {
            let len = end.saturating_sub(start);
            io.get_range_validated(&uri_owned, start, len, val.as_ref())
                .await
        }
    }

    fn zarr_fetch_suffix_with_size(
        &self,
        uri: &str,
        suffix_bytes: u64,
    ) -> impl Future<Output = Result<Option<(Bytes, u64)>, IoError>> + MaybeSend {
        let io = self.clone();
        let uri_owned = uri.to_string();
        async move { io.fetch_uri_suffix_with_size(&uri_owned, suffix_bytes).await }
    }

    fn zarr_fetch_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        let io = self.clone();
        let uri_owned = uri.to_string();
        async move { io.fetch_uri_size(&uri_owned).await }
    }

    fn zarr_fetch_range(
        &self,
        uri: &str,
        start: u64,
        end: u64,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        let io = self.clone();
        let uri_owned = uri.to_string();
        async move { io.fetch_uri_range(&uri_owned, start, end).await }
    }
}

impl<T: ZarrByteStore> ZarrByteStore for Arc<T> {
    fn zarr_list_prefix(
        &self,
        uri_prefix: &str,
        max_keys: usize,
    ) -> impl Future<Output = Result<Option<Vec<String>>, IoError>> + MaybeSend {
        (**self).zarr_list_prefix(uri_prefix, max_keys)
    }

    fn zarr_head_validator(
        &self,
        uri: &str,
    ) -> impl Future<Output = Option<String>> + MaybeSend {
        (**self).zarr_head_validator(uri)
    }

    fn zarr_get_object(
        &self,
        uri: &str,
        max_bytes: usize,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<ConditionalBytes, IoError>> + MaybeSend {
        (**self).zarr_get_object(uri, max_bytes, validator)
    }

    fn zarr_is_unchanged(
        &self,
        uri: &str,
        validator: &RemoteValidator,
    ) -> impl Future<Output = bool> + MaybeSend {
        (**self).zarr_is_unchanged(uri, validator)
    }

    fn zarr_remote_cache_ttl(&self) -> Duration {
        (**self).zarr_remote_cache_ttl()
    }

    fn zarr_max_open_uris(&self) -> usize {
        (**self).zarr_max_open_uris()
    }

    fn zarr_is_local_fs(&self) -> bool {
        (**self).zarr_is_local_fs()
    }

    fn zarr_fetch_ranges(
        &self,
        uri: &str,
        ranges: &[(u64, u64)],
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        (**self).zarr_fetch_ranges(uri, ranges)
    }

    fn zarr_fetch_ranges_validated(
        &self,
        uri: &str,
        ranges: &[(u64, u64)],
        validator: Option<&cogzilla_io::RemoteValidator>,
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        (**self).zarr_fetch_ranges_validated(uri, ranges, validator)
    }

    fn zarr_fetch_suffix_with_meta(
        &self,
        uri: &str,
        suffix_bytes: u64,
    ) -> impl Future<Output = Result<Option<cogzilla_io::RangeResponse>, IoError>> + MaybeSend {
        (**self).zarr_fetch_suffix_with_meta(uri, suffix_bytes)
    }

    fn zarr_fetch_range_with_meta(
        &self,
        uri: &str,
        start: u64,
        end: u64,
        validator: Option<&cogzilla_io::RemoteValidator>,
    ) -> impl Future<Output = Result<cogzilla_io::RangeResponse, IoError>> + MaybeSend {
        (**self).zarr_fetch_range_with_meta(uri, start, end, validator)
    }

    fn zarr_fetch_suffix_with_size(
        &self,
        uri: &str,
        suffix_bytes: u64,
    ) -> impl Future<Output = Result<Option<(Bytes, u64)>, IoError>> + MaybeSend {
        (**self).zarr_fetch_suffix_with_size(uri, suffix_bytes)
    }

    fn zarr_fetch_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        (**self).zarr_fetch_size(uri)
    }

    fn zarr_fetch_range(
        &self,
        uri: &str,
        start: u64,
        end: u64,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        (**self).zarr_fetch_range(uri, start, end)
    }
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
fn redact_urls_in_text(text: &str) -> String {
    if !text.contains("://") {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(scheme_pos) = rest.find("://") {
        let prefix = &rest[..scheme_pos];
        let scheme_start = prefix
            .char_indices()
            .rfind(|&(_, c)| !(c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')))
            .map_or(0, |(i, c)| i + c.len_utf8());
        out.push_str(&rest[..scheme_start]);
        let url_slice = &rest[scheme_start..];
        let url_end = url_slice
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ')' | ']' | '>' | ','))
            .unwrap_or(url_slice.len());
        let token = &url_slice[..url_end];
        out.push_str(&cogzilla_io::redact_http_url(token));
        rest = &url_slice[url_end..];
    }
    out.push_str(rest);
    out
}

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
        ZarrError::UnsupportedOperation { detail } => {
            TilerError::NotImplemented(format!("unsupported store operation: {detail}"))
        }
        e @ ZarrError::UnsupportedCodecId { .. } => TilerError::NotImplemented(e.to_string()),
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
        let end = start.checked_add(len).ok_or_else(|| ZarrError::Codec {
            codec: "byte_range".into(),
            chunk_key: cogzilla_io::redact_http_url(uri),
            detail: format!("byte range {start}+{len} overflows u64"),
        })?;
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
                        let raw = bytes.to_vec();
                        if let Some((last, rest)) = unique_ranges[u_idx].3.split_last() {
                            for &s in rest {
                                out[s] = Some(raw.clone());
                            }
                            out[*last] = Some(raw);
                        }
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
                            if let Some((last, rest)) = unique_ranges[u_idx].3.split_last() {
                                for &s in rest {
                                    out[s] = Some(raw.clone());
                                }
                                out[*last] = Some(raw);
                            }
                        }
                    }
                    Err(err) => {
                        let redacted = cogzilla_io::redact_http_url(uri);
                        let is_missing = matches!(
                            &err,
                            IoError::HttpStatus { status: 404, .. }
                        ) || matches!(
                            &err,
                            IoError::Fs(io_e) if io_e.kind() == std::io::ErrorKind::NotFound
                        );
                        if allow_not_found && is_missing {
                            for (_, flight) in owned {
                                flight.finish_missing();
                            }
                            // Leave these slots as None so callers distinguish missing objects.
                        } else {
                            let shared_err = Arc::new(err);
                            for (_, flight) in owned {
                                flight.finish_err(Arc::clone(&shared_err));
                            }
                            let mapped = if allow_not_found {
                                map_io_err::<Vec<u8>>(redacted, IoError::Shared(shared_err))
                            } else {
                                map_io_err_external::<Vec<u8>>(
                                    redacted,
                                    IoError::Shared(shared_err),
                                )
                            };
                            return match mapped {
                                Ok(None) => Ok(vec![None; ranges.len()]),
                                Err(e) => Err(e),
                                Ok(Some(_)) => unreachable!(),
                            };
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
                        let raw = bytes.to_vec();
                        if let Some((last, rest)) = unique_ranges[u_idx].3.split_last() {
                            for &s in rest {
                                out[s] = Some(raw.clone());
                            }
                            out[*last] = Some(raw);
                        }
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
                        let redacted = cogzilla_io::redact_http_url(uri);
                        let mapped = if allow_not_found {
                            map_io_err::<Vec<u8>>(redacted, IoError::Shared(shared_err))
                        } else {
                            map_io_err_external::<Vec<u8>>(redacted, IoError::Shared(shared_err))
                        };
                        return match mapped {
                            Ok(None) => Ok(vec![None; ranges.len()]),
                            Err(e) => Err(e),
                            Ok(Some(_)) => unreachable!(),
                        };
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
                let raw = hit.to_vec();
                if let Some((last, rest)) = slots.split_last() {
                    for &s in rest {
                        out[s] = Some(raw.clone());
                    }
                    out[*last] = Some(raw);
                }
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
                        if let Some((last, rest)) = unique_ranges[u_idx].3.split_last() {
                            for &s in rest {
                                out[s] = Some(raw.clone());
                            }
                            out[*last] = Some(raw);
                        }
                    }
                }
                Err(err) => {
                    let mapped = if allow_not_found {
                        map_io_err::<Vec<u8>>(cogzilla_io::redact_http_url(uri), err)
                    } else {
                        map_io_err_external::<Vec<u8>>(cogzilla_io::redact_http_url(uri), err)
                    };
                    match mapped {
                        Ok(None) => return Ok(vec![None; ranges.len()]),
                        Err(e) => return Err(e),
                        Ok(Some(_)) => unreachable!(),
                    }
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
    fn has_decoded_chunk_cache(&self) -> bool {
        self.0.has_decoded_chunk_cache()
    }

    fn decoded_chunk_token(&self) -> DecodedChunkToken {
        self.0.decoded_chunk_token()
    }

    fn get_decoded_chunk_at(&self, key: &str, token: DecodedChunkToken) -> Option<Arc<Vec<u8>>> {
        self.0.get_decoded_chunk_at(key, token)
    }

    fn put_decoded_chunk_at(&self, key: &str, token: DecodedChunkToken, bytes: Arc<Vec<u8>>) {
        self.0.put_decoded_chunk_at(key, token, bytes);
    }

    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.0.get(key)
    }

    fn get_range<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.get_range_validated(key, start, end, None)
    }

    fn get_range_validated<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
        validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        match &self.0 {
            ByteStoreZarrAdapter::ByteStore {
                base_uri, store, ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let store = store.clone();
                let key_owned = key.to_string();
                let remote_val = validator.and_then(decode_remote_validator);
                Box::pin(async move {
                    if start >= end {
                        return Ok(Some(Vec::new()));
                    }
                    match store
                        .zarr_fetch_range_with_meta(&uri, start, end, remote_val.as_ref())
                        .await
                    {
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
            ByteStoreZarrAdapter::ByteStore {
                base_uri, store, ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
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
            Ok(self
                .get_suffix_with_size_and_validator(key, suffix_bytes)
                .await?
                .map(|(b, sz, _)| (b, sz)))
        })
    }

    fn get_suffix_with_size_and_validator<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<cogzilla_zarr::store::SuffixWithSizeAndValidator>, ZarrError>> {
        match &self.0 {
            ByteStoreZarrAdapter::ByteStore {
                base_uri, store, ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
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
                        Ok(Some(fetched)) => {
                            Ok(Some((fetched.bytes.to_vec(), fetched.total_size, fetched.validator)))
                        }
                        Ok(None) => Ok(None),
                        Err(err) => map_io_err(key_owned, err),
                    }
                })
            }
            other => other.get_suffix_with_size_and_validator(key, suffix_bytes),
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
        match &self.0 {
            ByteStoreZarrAdapter::ByteStore {
                base_uri, store, ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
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
                            return Err(ZarrError::Codec {
                                codec: "byte_range".into(),
                                chunk_key: cogzilla_io::redact_http_url(&uri),
                                detail: format!("byte range {start}+{len} overflows u64"),
                            });
                        }
                        reqs.push((idx, start, len));
                    }
                    if reqs.is_empty() {
                        return Ok(out);
                    }
                    let fetch_reqs: Vec<(u64, u64)> =
                        reqs.iter().map(|&(_, s, l)| (s, l)).collect();
                    match store
                        .zarr_fetch_ranges_validated(&uri, &fetch_reqs, remote_val.as_ref())
                        .await
                    {
                        Ok(fetched) => {
                            for ((idx, _, _), data) in reqs.into_iter().zip(fetched) {
                                out[idx] = Some(data.to_vec());
                            }
                            Ok(out)
                        }
                        Err(err) => {
                            match map_io_err::<Vec<u8>>(cogzilla_io::redact_http_url(&uri), err) {
                                Ok(None) => Ok(vec![None; ranges_owned.len()]),
                                Err(e) => Err(e),
                                Ok(Some(_)) => unreachable!(),
                            }
                        }
                    }
                })
            }
            other => other.get_ranges_for_key_validated(key, ranges, validator),
        }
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

    fn virtual_resolver(&self) -> Option<&dyn cogzilla_zarr::VirtualChunkResolver> {
        self.0.virtual_resolver()
    }

    fn is_remote_store(&self) -> bool {
        self.0.is_remote_store()
    }

    fn check_external_uri(&self, uri: &str) -> Result<(), ZarrError> {
        self.0.check_external_uri(uri)
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        self.0.get_external_ranges(uri, ranges)
    }

    fn get_external_object<'a>(
        &'a self,
        uri: &'a str,
        max_bytes: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.0.get_external_object(uri, max_bytes)
    }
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

    fn get_decoded_chunk_at(&self, key: &str, token: DecodedChunkToken) -> Option<Arc<Vec<u8>>> {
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

    fn put_decoded_chunk_at(&self, key: &str, token: DecodedChunkToken, bytes: Arc<Vec<u8>>) {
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
                    .put_if_epoch(Arc::from(cache_key), bytes, token.clear_epoch);
            }
            Self::Virtual(vs) => vs.put_decoded_chunk_at(key, token, bytes),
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
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let revision = revision.clone();
                let store = store.clone();
                let caches = Arc::clone(caches);
                let validator_owned = validator.map(str::to_string);
                Box::pin(async move {
                    if start >= end {
                        return Ok(Some(Vec::new()));
                    }
                    match store_get_ranges_validated(
                        &store,
                        &caches,
                        &uri,
                        revision.as_deref(),
                        &[(start, end - start)],
                        true,
                        validator_owned.as_deref(),
                    )
                    .await
                    {
                        Ok(mut res) => Ok(res.pop().flatten()),
                        Err(err @ ZarrError::SourceChanged { .. }) => {
                            caches.shard_indexes.remove_uri(&uri);
                            let full_scope =
                                revision.as_deref().map(ZarrSourceRevision::cache_scope_key);
                            let size_key = scoped_cache_key(&uri, full_scope.as_deref());
                            caches.remote_chunks.remove_size(&size_key);
                            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                            {
                                let whole_key = scoped_whole_shard_cache_key(
                                    &uri,
                                    revision.as_deref(),
                                    validator_owned.as_deref(),
                                );
                                caches.remote_chunks.remove(&whole_key);
                            }
                            Err(err)
                        }
                        Err(err) => Err(err),
                    }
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
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let store = store.clone();
                let caches = Arc::clone(caches);
                let revision = revision.clone();
                let validator_owned = validator.map(str::to_string);
                Box::pin(async move {
                    match store_get_ranges_validated(
                        &store,
                        &caches,
                        &uri,
                        revision.as_deref(),
                        ranges,
                        true,
                        validator_owned.as_deref(),
                    )
                    .await
                    {
                        Ok(out) => Ok(out),
                        Err(err @ ZarrError::SourceChanged { .. }) => {
                            caches.shard_indexes.remove_uri(&uri);
                            let full_scope =
                                revision.as_deref().map(ZarrSourceRevision::cache_scope_key);
                            let size_key = scoped_cache_key(&uri, full_scope.as_deref());
                            caches.remote_chunks.remove_size(&size_key);
                            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                            {
                                let whole_key = scoped_whole_shard_cache_key(
                                    &uri,
                                    revision.as_deref(),
                                    validator_owned.as_deref(),
                                );
                                caches.remote_chunks.remove(&whole_key);
                            }
                            Err(err)
                        }
                        Err(err) => Err(err),
                    }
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
mod tests {
    use super::*;

    #[tokio::test]
    async fn zarr_fetch_ranges_rejects_range_exceeding_u32_max() {
        let store = MemoryByteStore::new();
        let data: Vec<u8> = (0u8..16).collect();
        store.insert("mem://bucket/shard.bin", data);

        let oversized_len = u64::from(u32::MAX) + 1;
        let err = store
            .zarr_fetch_ranges("mem://bucket/shard.bin", &[(0, oversized_len)])
            .await
            .expect_err("range > u32::MAX must return an error instead of truncating");

        match err {
            IoError::ResponseTooLarge { limit, actual } => {
                assert_eq!(limit, usize::try_from(u32::MAX).unwrap_or(usize::MAX));
                assert_eq!(actual, Some(oversized_len));
            }
            other => panic!("expected IoError::ResponseTooLarge, got {other:?}"),
        }
        assert_eq!(
            store.requests(),
            0,
            "oversized range must be rejected before issuing any ByteStore request"
        );
    }

    #[tokio::test]
    async fn zarr_fetch_ranges_rejects_u64_offset_len_overflow() {
        let store = MemoryByteStore::new();
        store.insert("mem://bucket/shard.bin", vec![0u8; 8]);

        let err = store
            .zarr_fetch_ranges("mem://bucket/shard.bin", &[(u64::MAX - 4, 10)])
            .await
            .expect_err("offset + len overflow must return an error");

        assert!(
            matches!(err, IoError::InvalidUri(_)),
            "expected IoError::InvalidUri, got {err:?}"
        );
        assert_eq!(store.requests(), 0);
    }

    #[tokio::test]
    async fn adapter_get_ranges_for_key_rejects_range_exceeding_u32_max() {
        let store = MemoryByteStore::new();
        let data: Vec<u8> = (0u8..16).collect();
        store.insert("mem://bucket/shard.bin", data);

        let caches = Arc::new(ZarrCaches::default());
        let adapter =
            ByteStoreZarrAdapter::from_url("mem://bucket", store.clone(), caches).unwrap();

        let oversized_len = u64::from(u32::MAX) + 1;
        let err = adapter
            .get_ranges_for_key("shard.bin", &[(0, oversized_len)])
            .await
            .expect_err("ZarrStore::get_ranges_for_key must reject ranges > u32::MAX");

        match err {
            ZarrError::CapExceeded {
                kind,
                computed,
                cap,
            } => {
                assert_eq!(kind, "remote_response_bytes");
                assert_eq!(cap, usize::try_from(u32::MAX).unwrap_or(usize::MAX));
                assert!(computed > cap);
            }
            other => panic!("expected ZarrError::CapExceeded, got {other:?}"),
        }
        assert_eq!(store.requests(), 0);

        // Sanity check: valid range still succeeds.
        let ok = adapter
            .get_ranges_for_key("shard.bin", &[(2, 4)])
            .await
            .unwrap();
        assert_eq!(ok, vec![Some(vec![2, 3, 4, 5])]);
    }

    #[tokio::test]
    async fn signed_urls_are_redacted_in_zarr_errors_and_debug_output() {
        let signed = "https://user:secret@example.com/store.zarr?X-Amz-Signature=TOPSECRET#frag";
        let expected_clean = "https://example.com/store.zarr";

        let assert_redacted = |msg: &str, ctx: &str| {
            assert!(
                !msg.contains("TOPSECRET"),
                "{ctx}: leaked query signature in {msg:?}"
            );
            assert!(
                !msg.contains("secret"),
                "{ctx}: leaked password in {msg:?}"
            );
            assert!(
                !msg.contains("X-Amz-Signature"),
                "{ctx}: leaked query key in {msg:?}"
            );
            assert!(
                msg.contains(expected_clean),
                "{ctx}: expected clean URL {expected_clean:?} in {msg:?}"
            );
        };

        // 1. map_io_err: 403 -> UpstreamRefused, Forbidden -> Forbidden, 500 -> UpstreamError.
        let refused = map_io_err::<()>(
            signed.to_string(),
            IoError::HttpStatus {
                status: 403,
                url: cogzilla_io::redact_http_url(signed),
            },
        )
        .unwrap_err();
        assert!(matches!(refused, ZarrError::UpstreamRefused { status: 403, .. }));
        assert_redacted(&refused.to_string(), "map_io_err 403");

        let forbidden = map_io_err::<()>(
            signed.to_string(),
            IoError::Forbidden(cogzilla_io::redact_http_url(signed)),
        )
        .unwrap_err();
        assert!(matches!(forbidden, ZarrError::Forbidden(_)));
        assert_redacted(&forbidden.to_string(), "map_io_err Forbidden");

        let upstream = map_io_err::<()>(
            signed.to_string(),
            IoError::HttpStatus {
                status: 500,
                url: cogzilla_io::redact_http_url(signed),
            },
        )
        .unwrap_err();
        assert_redacted(&upstream.to_string(), "map_io_err 500");

        // 2. store_get_ranges overflow & fetch failure redact external URI.
        #[derive(Clone)]
        struct RefusingByteStore;

        impl ByteStore for RefusingByteStore {
            async fn get_range(
                &self,
                uri: &str,
                _offset: u64,
                _len: u64,
            ) -> Result<cogzilla_io::RangeResponse, IoError> {
                Err(IoError::HttpStatus {
                    status: 403,
                    url: cogzilla_io::redact_http_url(uri),
                })
            }

            async fn get_suffix(
                &self,
                uri: &str,
                _suffix_len: u64,
            ) -> Result<Option<cogzilla_io::RangeResponse>, IoError> {
                Err(IoError::HttpStatus {
                    status: 403,
                    url: cogzilla_io::redact_http_url(uri),
                })
            }

            async fn get_size(&self, uri: &str) -> Result<Option<u64>, IoError> {
                Err(IoError::HttpStatus {
                    status: 403,
                    url: cogzilla_io::redact_http_url(uri),
                })
            }

            async fn get_ranges(
                &self,
                uri: &str,
                _reqs: &[TileByteReq],
                _max_concurrency: usize,
            ) -> Result<Vec<Bytes>, IoError> {
                Err(IoError::HttpStatus {
                    status: 403,
                    url: cogzilla_io::redact_http_url(uri),
                })
            }

            async fn get_bytes_capped(
                &self,
                uri: &str,
                _max_bytes: usize,
            ) -> Result<Bytes, IoError> {
                Err(IoError::HttpStatus {
                    status: 500,
                    url: cogzilla_io::redact_http_url(uri),
                })
            }
        }
        impl ZarrByteStore for RefusingByteStore {}

        let store = MemoryByteStore::new();
        let caches = Arc::new(ZarrCaches::default());
        let overflow_err =
            store_get_ranges(&store, &caches, signed, None, &[(u64::MAX - 2, 10)], false)
                .await
                .unwrap_err();
        assert_redacted(&overflow_err.to_string(), "store_get_ranges overflow");

        let fetch_err =
            store_get_ranges(&RefusingByteStore, &caches, signed, None, &[(0, 4)], false)
                .await
                .unwrap_err();
        assert_redacted(&fetch_err.to_string(), "store_get_ranges fetch failure");

        let obj_err = store_get_object(&RefusingByteStore, &caches, signed, None, 1024)
            .await
            .unwrap_err();
        assert_redacted(&obj_err.to_string(), "store_get_object fetch failure");

        // 3. zarr_fetch_ranges overflow redacts URI in IoError::InvalidUri.
        let io_overflow = store
            .zarr_fetch_ranges(signed, &[(u64::MAX - 2, 10)])
            .await
            .unwrap_err();
        assert_redacted(&io_overflow.to_string(), "zarr_fetch_ranges overflow");

        // 4. ByteStoreZarrAdapter Debug output redacts base_uri.
        let adapter = ByteStoreZarrAdapter::from_url(signed, store, caches).unwrap();
        let dbg = format!("{adapter:?}");
        assert_redacted(&dbg, "ByteStoreZarrAdapter Debug");

        // 5. check_external_uri refusal on non-remote URI from remote store redacts query/creds.
        let local_with_secret = "file://user:secret@localhost/etc/passwd?sig=TOPSECRET";
        let ext_err = adapter.check_external_uri(local_with_secret).unwrap_err();
        let ext_msg = ext_err.to_string();
        assert!(!ext_msg.contains("TOPSECRET"), "check_external_uri leaked query: {ext_msg:?}");
        assert!(!ext_msg.contains("secret"), "check_external_uri leaked password: {ext_msg:?}");

        // 6. zarr_err_to_tiler_err defense-in-depth redaction.
        for err in [
            ZarrError::Forbidden(signed.to_string()),
            ZarrError::UpstreamRefused {
                key: signed.to_string(),
                status: 403,
            },
            ZarrError::UpstreamError {
                key: signed.to_string(),
                detail: "truncated".into(),
            },
            ZarrError::UpstreamTimeout {
                key: signed.to_string(),
                detail: "timed out".into(),
            },
            ZarrError::NotFound {
                key: signed.to_string(),
            },
        ] {
            let tiler_err = zarr_err_to_tiler_err(err);
            assert_redacted(&tiler_err.to_string(), "zarr_err_to_tiler_err");
        }
    }

    #[test]
    fn zarr_err_to_tiler_err_preserves_error_classes_and_fatality() {
        let forbidden = zarr_err_to_tiler_err(ZarrError::Forbidden("s3://blocked/store".into()));
        assert!(matches!(forbidden, TilerError::Io(IoError::Forbidden(_))));
        assert!(forbidden.is_fatal(), "Forbidden must remain fatal");

        let refused = zarr_err_to_tiler_err(ZarrError::UpstreamRefused {
            key: "s3://private/store".into(),
            status: 403,
        });
        assert!(matches!(refused, TilerError::Io(IoError::Forbidden(_))));
        assert!(refused.is_fatal(), "UpstreamRefused must remain fatal");

        let timeout = zarr_err_to_tiler_err(ZarrError::UpstreamTimeout {
            key: "https://example.com/c/0/0".into(),
            detail: "timed out".into(),
        });
        assert!(
            matches!(
                timeout,
                TilerError::Io(IoError::Fs(ref io_e)) if io_e.kind() == std::io::ErrorKind::TimedOut
            ),
            "UpstreamTimeout must map to Io(Fs(TimedOut)) -> 504, got {timeout:?}"
        );

        assert!(matches!(
            zarr_err_to_tiler_err(ZarrError::UnsupportedCodec {
                codec: "mystery".into(),
                chunk_key: "c/0/0".into(),
                supported: cogzilla_zarr::SUPPORTED_CODECS,
            }),
            TilerError::NotImplemented(_)
        ));
        assert!(matches!(
            zarr_err_to_tiler_err(ZarrError::UnsupportedOperation {
                detail: "branch lookup".into(),
            }),
            TilerError::NotImplemented(_)
        ));

        for err in [
            ZarrError::MissingChunk {
                chunk_key: "c/0/0".into(),
            },
            ZarrError::Codec {
                codec: "zstd".into(),
                chunk_key: "c/0/0".into(),
                detail: "corrupt".into(),
            },
            ZarrError::Io {
                key: "c/0/0".into(),
                message: "eof".into(),
            },
            ZarrError::UpstreamError {
                key: "c/0/0".into(),
                detail: "502".into(),
            },
        ] {
            let mapped = zarr_err_to_tiler_err(err);
            assert!(
                matches!(mapped, TilerError::BadGateway(_)),
                "expected BadGateway, got {mapped:?}"
            );
        }

        assert!(matches!(
            zarr_err_to_tiler_err(ZarrError::NotFound {
                key: "missing.zarr".into(),
            }),
            TilerError::NotFound(_)
        ));

        for err in [
            ZarrError::CapExceeded {
                kind: "chunks",
                computed: 512,
                cap: 256,
            },
            ZarrError::ChunkTooLarge {
                chunk_key: "c/0/0".into(),
                bytes: 999,
                cap: 100,
            },
            ZarrError::GroupNotFound {
                path: "missing".into(),
            },
            ZarrError::VariableNotFound {
                requested: "nope".into(),
                available: vec!["temp".into()],
            },
            ZarrError::InvalidSelection {
                detail: "bad".into(),
            },
        ] {
            let mapped = zarr_err_to_tiler_err(err);
            assert!(
                matches!(mapped, TilerError::BadRequest(_)),
                "expected BadRequest, got {mapped:?}"
            );
        }
    }

    #[test]
    fn map_io_err_preserves_upstream_timeouts() {
        for io_err in [
            IoError::HttpStatus {
                status: 504,
                url: "https://example.com/a".into(),
            },
            IoError::HttpStatus {
                status: 408,
                url: "https://example.com/a".into(),
            },
            IoError::Fs(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "timed out",
            )),
        ] {
            let err = map_io_err::<()>("https://example.com/a".into(), io_err).unwrap_err();
            assert!(
                matches!(err, ZarrError::UpstreamTimeout { .. }),
                "expected UpstreamTimeout, got {err:?}"
            );
        }
    }

    #[tokio::test]
    async fn icechunk_ref_keys_bypass_remote_chunk_cache_while_immutable_objects_stay_cached() {
        let store = MemoryByteStore::new();
        store.insert("mem://repo/repo", b"repo-v1".to_vec());
        store.insert("mem://repo/refs/branch.main/ref.json", b"ref-v1".to_vec());
        store.insert("mem://repo/snapshots/SNAP1", b"snap-v1".to_vec());
        store.insert("mem://repo/manifests/MAN1", b"man-v1".to_vec());
        store.insert("mem://repo/chunks/CHK1", b"chk-v1".to_vec());

        let caches = Arc::new(ZarrCaches::default());
        let adapter =
            ByteStoreZarrAdapter::from_url("mem://repo", store.clone(), Arc::clone(&caches))
                .expect("adapter");

        assert_eq!(adapter.get("repo").await.unwrap().as_deref(), Some(b"repo-v1".as_slice()));
        assert_eq!(
            adapter.get("refs/branch.main/ref.json").await.unwrap().as_deref(),
            Some(b"ref-v1".as_slice())
        );
        assert_eq!(
            adapter.get("snapshots/SNAP1").await.unwrap().as_deref(),
            Some(b"snap-v1".as_slice())
        );
        assert_eq!(
            adapter.get("manifests/MAN1").await.unwrap().as_deref(),
            Some(b"man-v1".as_slice())
        );
        assert_eq!(
            adapter.get("chunks/CHK1").await.unwrap().as_deref(),
            Some(b"chk-v1".as_slice())
        );

        // Mutate origin objects: mutable ref objects must bypass remote_chunks and see v2,
        // while content-addressed snapshot/manifest/chunk objects remain cached.
        store.insert("mem://repo/repo", b"repo-v2".to_vec());
        store.insert("mem://repo/refs/branch.main/ref.json", b"ref-v2".to_vec());
        store.insert("mem://repo/snapshots/SNAP1", b"snap-mutated".to_vec());
        store.insert("mem://repo/manifests/MAN1", b"man-mutated".to_vec());
        store.insert("mem://repo/chunks/CHK1", b"chk-mutated".to_vec());

        let reqs_before = store.requests();
        assert_eq!(adapter.get("repo").await.unwrap().as_deref(), Some(b"repo-v2".as_slice()));
        assert_eq!(
            adapter.get("refs/branch.main/ref.json").await.unwrap().as_deref(),
            Some(b"ref-v2".as_slice())
        );
        assert_eq!(
            store.requests(),
            reqs_before + 2,
            "mutable Icechunk ref reads must hit origin"
        );

        let reqs_before_imm = store.requests();
        assert_eq!(
            adapter.get("snapshots/SNAP1").await.unwrap().as_deref(),
            Some(b"snap-v1".as_slice())
        );
        assert_eq!(
            adapter.get("manifests/MAN1").await.unwrap().as_deref(),
            Some(b"man-v1".as_slice())
        );
        assert_eq!(
            adapter.get("chunks/CHK1").await.unwrap().as_deref(),
            Some(b"chk-v1".as_slice())
        );
        assert_eq!(
            store.requests(),
            reqs_before_imm,
            "immutable Icechunk snapshot/manifest/chunk objects must stay cached"
        );
    }

    #[tokio::test]
    async fn ttl_expiry_keeps_unchanged_shard_bytes_and_notices_overwritten_ones() {
        let store = MemoryByteStore::new();
        store.insert("mem://zarr/c/0", b"payload1idx1".to_vec());
        let caches = Arc::new(ZarrCaches::default());
        let base = ByteStoreZarrAdapter::from_url("mem://zarr", store.clone(), caches).unwrap();
        let root = crate::zarr::cache::ZarrRootRevision::Remote {
            object: crate::zarr::cache::RootObject::ZarrJson,
            validator: Arc::from("\"root#mgen:999\""),
        };
        let read = async |generation| {
            let rev = ZarrSourceRevision::Mutable {
                root: root.clone(),
                data_generation: crate::zarr::cache::DataGeneration(generation),
            };
            let adapter = base.with_revision(&rev);
            let (index, _, etag) = adapter
                .get_suffix_with_size_and_validator("c/0", 4)
                .await
                .unwrap()
                .unwrap();
            let payload = adapter.get_range_validated("c/0", 0, 8, etag.as_deref()).await;
            (index, payload.unwrap().unwrap())
        };

        let first = read(1).await;
        let downloaded = store.bytes_read();
        assert_eq!(read(2).await, first);
        assert_eq!(store.bytes_read() - downloaded, 4, "only the index is read again");

        store.insert("mem://zarr/c/0", b"payload2idx2".to_vec());
        assert_eq!(read(3).await, (b"idx2".to_vec(), b"payload2".to_vec()));
    }

    #[tokio::test]
    async fn cache_scope_isolates_cached_objects_ranges_sizes_and_shards_across_generations() {
        let store = MemoryByteStore::new();
        store.insert("mem://zarr/data/c/0/0", b"gen1-chunk".to_vec());
        store.insert("mem://zarr/shard/c/0", b"0123456789abcdef".to_vec());
        store.insert("mem://zarr/tailshard/c/0", b"0123456789abcdef".to_vec());

        let caches = Arc::new(ZarrCaches::default());
        let base =
            ByteStoreZarrAdapter::from_url("mem://zarr", store.clone(), Arc::clone(&caches))
                .expect("adapter");
        let rev1 = ZarrSourceRevision::Mutable {
            root: crate::zarr::cache::ZarrRootRevision::Remote {
                object: crate::zarr::cache::RootObject::ZarrJson,
                validator: Arc::from("\"etag-1#mgen:99\""),
            },
            data_generation: crate::zarr::cache::DataGeneration(1),
        };
        let rev2 = ZarrSourceRevision::Mutable {
            root: crate::zarr::cache::ZarrRootRevision::Remote {
                object: crate::zarr::cache::RootObject::ZarrJson,
                validator: Arc::from("\"etag-2\""),
            },
            data_generation: crate::zarr::cache::DataGeneration(1),
        };
        let gen1 = base.with_revision(&rev1);
        let gen2 = base.with_revision(&rev2);

        // Populate gen1 caches (object, single range, multi range, size, suffix/shard index,
        // and speculative shard index tail + whole_shard + #shard_size_hint).
        assert_eq!(
            gen1.get("data/c/0/0").await.unwrap().as_deref(),
            Some(b"gen1-chunk".as_slice())
        );
        assert_eq!(
            gen1.get_range("shard/c/0", 0, 4).await.unwrap().as_deref(),
            Some(b"0123".as_slice())
        );
        assert_eq!(
            gen1.get_ranges_for_key("shard/c/0", &[(4, 4)])
                .await
                .unwrap(),
            vec![Some(b"4567".to_vec())]
        );
        assert_eq!(gen1.size("shard/c/0").await.unwrap(), Some(16));
        assert_eq!(
            gen1.get_suffix_with_size("shard/c/0", 4).await.unwrap(),
            Some((b"cdef".to_vec(), 16))
        );
        let tail1 = gen1
            .get_shard_index_tail("tailshard/c/0", 4, 2, 4, 16)
            .await
            .unwrap()
            .expect("gen1 tail");
        assert_eq!(tail1.total_size, 16);
        assert!(tail1.raw.ends_with(b"cdef"));

        // Mutate underlying origin bytes.
        store.insert("mem://zarr/data/c/0/0", b"gen2-chunk-updated".to_vec());
        store.insert(
            "mem://zarr/shard/c/0",
            b"ABCDEFGHIJKLMNOPQRST".to_vec(),
        );
        store.insert(
            "mem://zarr/tailshard/c/0",
            b"ABCDEFGHIJKLMNOPQRST".to_vec(),
        );

        // Same generation still hits cache with 0 origin requests.
        let reqs_before_gen1 = store.requests();
        assert_eq!(
            gen1.get("data/c/0/0").await.unwrap().as_deref(),
            Some(b"gen1-chunk".as_slice())
        );
        assert_eq!(
            gen1.get_range("shard/c/0", 0, 4).await.unwrap().as_deref(),
            Some(b"0123".as_slice())
        );
        assert_eq!(
            gen1.get_ranges_for_key("shard/c/0", &[(4, 4)])
                .await
                .unwrap(),
            vec![Some(b"4567".to_vec())]
        );
        assert_eq!(gen1.size("shard/c/0").await.unwrap(), Some(16));
        assert_eq!(
            gen1.get_suffix_with_size("shard/c/0", 4).await.unwrap(),
            Some((b"cdef".to_vec(), 16))
        );
        let tail1_hit = gen1
            .get_shard_index_tail("tailshard/c/0", 4, 2, 4, 16)
            .await
            .unwrap()
            .expect("gen1 tail hit");
        assert_eq!(tail1_hit.total_size, 16);
        assert!(tail1_hit.raw.ends_with(b"cdef"));
        assert_eq!(
            store.requests(),
            reqs_before_gen1,
            "same generation must serve all cached reads without origin requests"
        );

        // New generation bypasses gen1 entries and fetches fresh bytes/sizes/suffixes/tails.
        assert_eq!(
            gen2.get("data/c/0/0").await.unwrap().as_deref(),
            Some(b"gen2-chunk-updated".as_slice())
        );
        assert_eq!(
            gen2.get_range("shard/c/0", 0, 4).await.unwrap().as_deref(),
            Some(b"ABCD".as_slice())
        );
        assert_eq!(
            gen2.get_ranges_for_key("shard/c/0", &[(4, 4)])
                .await
                .unwrap(),
            vec![Some(b"EFGH".to_vec())]
        );
        assert_eq!(gen2.size("shard/c/0").await.unwrap(), Some(20));
        assert_eq!(
            gen2.get_suffix_with_size("shard/c/0", 4).await.unwrap(),
            Some((b"QRST".to_vec(), 20))
        );
        let tail2 = gen2
            .get_shard_index_tail("tailshard/c/0", 4, 2, 4, 20)
            .await
            .unwrap()
            .expect("gen2 tail");
        assert_eq!(tail2.total_size, 20);
        assert!(tail2.raw.ends_with(b"QRST"));

        // Repeat gen2 reads stay cached with 0 additional origin requests.
        let reqs_before_gen2_hit = store.requests();
        assert_eq!(
            gen2.get("data/c/0/0").await.unwrap().as_deref(),
            Some(b"gen2-chunk-updated".as_slice())
        );
        assert_eq!(
            gen2.get_suffix_with_size("shard/c/0", 4).await.unwrap(),
            Some((b"QRST".to_vec(), 20))
        );
        let tail2_hit = gen2
            .get_shard_index_tail("tailshard/c/0", 4, 2, 4, 20)
            .await
            .unwrap()
            .expect("gen2 tail hit");
        assert_eq!(tail2_hit.total_size, 20);
        assert!(tail2_hit.raw.ends_with(b"QRST"));
        assert_eq!(
            store.requests(),
            reqs_before_gen2_hit,
            "repeat reads within gen2 must hit cache"
        );
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn store_get_ranges_does_not_pin_parent_span_allocation() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct TrackedBuf {
            data: Vec<u8>,
            dropped: Arc<AtomicBool>,
        }
        impl AsRef<[u8]> for TrackedBuf {
            fn as_ref(&self) -> &[u8] {
                &self.data
            }
        }
        impl Drop for TrackedBuf {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::SeqCst);
            }
        }

        #[derive(Clone)]
        struct SlicedSpanStore {
            dropped: Arc<AtomicBool>,
        }
        impl ByteStore for SlicedSpanStore {
            async fn get_range(&self, _uri: &str, _offset: u64, _len: u64) -> Result<cogzilla_io::RangeResponse, IoError> {
                unreachable!()
            }
            async fn get_suffix(&self, _uri: &str, _suffix_len: u64) -> Result<Option<cogzilla_io::RangeResponse>, IoError> {
                unreachable!()
            }
            async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
                unreachable!()
            }
            async fn get_ranges(
                &self,
                _uri: &str,
                reqs: &[TileByteReq],
                _max_concurrency: usize,
            ) -> Result<Vec<Bytes>, IoError> {
                // Simulate a 4 MiB coalesced HTTP response sliced into a 4 KiB child.
                let mut buf = vec![0x5Au8; 4 * 1024 * 1024];
                for (i, b) in buf[..4096].iter_mut().enumerate() {
                    *b = (i & 0xFF) as u8;
                }
                let parent = Bytes::from_owner(TrackedBuf {
                    data: buf,
                    dropped: Arc::clone(&self.dropped),
                });
                Ok(reqs
                    .iter()
                    .map(|r| parent.slice(r.offset as usize..(r.offset as usize + r.len as usize)))
                    .collect())
            }
            async fn get_bytes_capped(&self, _uri: &str, _max_bytes: usize) -> Result<Bytes, IoError> {
                unreachable!()
            }
        }
        impl ZarrByteStore for SlicedSpanStore {}

        let dropped = Arc::new(AtomicBool::new(false));
        let store = SlicedSpanStore {
            dropped: Arc::clone(&dropped),
        };
        let caches = ZarrCaches::new();
        let uri = "https://example.com/shard/c/0/0";
        let got = store_get_ranges(&store, &caches, uri, None, &[(0, 4096)], true)
            .await
            .expect("fetch");
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].as_ref().unwrap().len(), 4096);
        drop(got);

        // Parent 4 MiB allocation MUST have been dropped while the 4 KiB child stays cached.
        assert!(
            dropped.load(Ordering::SeqCst),
            "4 MiB parent allocation was pinned by cached 4 KiB child slice"
        );
        let cached = caches
            .remote_chunks
            .get(&format!("{uri}#r:0-4096"))
            .expect("4 KiB child should remain cached");
        assert_eq!(cached.len(), 4096);
        assert_eq!(cached[42], 42);
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn store_get_ranges_singleflight_deduplicates_and_recovers_on_cancel() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::sync::Notify;

        #[derive(Clone)]
        struct GatedStore {
            calls: Arc<AtomicUsize>,
            entered: Arc<Notify>,
            release: Arc<Notify>,
        }
        impl ByteStore for GatedStore {
            async fn get_range(&self, _uri: &str, _offset: u64, _len: u64) -> Result<cogzilla_io::RangeResponse, IoError> {
                unreachable!()
            }
            async fn get_suffix(&self, _uri: &str, _suffix_len: u64) -> Result<Option<cogzilla_io::RangeResponse>, IoError> {
                unreachable!()
            }
            async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
                unreachable!()
            }
            async fn get_ranges(
                &self,
                _uri: &str,
                reqs: &[TileByteReq],
                _max_concurrency: usize,
            ) -> Result<Vec<Bytes>, IoError> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                self.entered.notify_waiters();
                if n == 0 {
                    self.release.notified().await;
                }
                Ok(reqs
                    .iter()
                    .map(|r| Bytes::from(vec![(r.offset as u8).wrapping_add(1); r.len as usize]))
                    .collect())
            }
            async fn get_bytes_capped(&self, _uri: &str, _max_bytes: usize) -> Result<Bytes, IoError> {
                unreachable!()
            }
        }
        impl ZarrByteStore for GatedStore {}

        // 1. Two concurrent identical 4-range callers -> exactly ONE zarr_fetch_ranges call.
        let store = GatedStore {
            calls: Arc::new(AtomicUsize::new(0)),
            entered: Arc::new(Notify::new()),
            release: Arc::new(Notify::new()),
        };
        let caches = Arc::new(ZarrCaches::new());
        let uri = "https://example.com/shard/c/0/0";
        let ranges = vec![(0, 16), (16, 16), (32, 16), (48, 16)];

        let t1 = {
            let s = store.clone();
            let c = Arc::clone(&caches);
            let r = ranges.clone();
            tokio::spawn(async move { store_get_ranges(&s, &c, uri, None, &r, true).await })
        };
        store.entered.notified().await;
        let t2 = {
            let s = store.clone();
            let c = Arc::clone(&caches);
            let r = ranges.clone();
            tokio::spawn(async move { store_get_ranges(&s, &c, uri, None, &r, true).await })
        };
        tokio::task::yield_now().await;
        store.release.notify_waiters();

        let (r1, r2) = tokio::join!(t1, t2);
        assert_eq!(r1.unwrap().unwrap(), r2.unwrap().unwrap());
        assert_eq!(
            store.calls.load(Ordering::SeqCst),
            1,
            "overlapping identical batches must coalesce into 1 upstream fetch"
        );

        // 2. Owner cancelled mid-flight -> follower wakes up, re-claims, and succeeds.
        let store2 = GatedStore {
            calls: Arc::new(AtomicUsize::new(0)),
            entered: Arc::new(Notify::new()),
            release: Arc::new(Notify::new()),
        };
        let caches2 = Arc::new(ZarrCaches::new());
        let owner = {
            let s = store2.clone();
            let c = Arc::clone(&caches2);
            let r = ranges.clone();
            tokio::spawn(async move { store_get_ranges(&s, &c, uri, None, &r, true).await })
        };
        store2.entered.notified().await;
        let follower = {
            let s = store2.clone();
            let c = Arc::clone(&caches2);
            let r = ranges.clone();
            tokio::spawn(async move { store_get_ranges(&s, &c, uri, None, &r, true).await })
        };
        tokio::task::yield_now().await;
        owner.abort();
        let res = follower.await.unwrap().expect("follower must recover after owner abort");
        assert_eq!(res.len(), 4);
        assert_eq!(store2.calls.load(Ordering::SeqCst), 2);
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn speculative_tail_clear_epoch_does_not_pair_stale_tail_with_fresh_validator_1703() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::sync::Notify;

        #[derive(Clone)]
        struct TwoRevTailStore {
            calls: Arc<AtomicUsize>,
            entered_a: Arc<Notify>,
            release_a: Arc<Notify>,
        }
        impl ByteStore for TwoRevTailStore {
            async fn get_range(
                &self,
                _uri: &str,
                _offset: u64,
                _len: u64,
            ) -> Result<cogzilla_io::RangeResponse, IoError> {
                unreachable!()
            }
            async fn get_suffix(
                &self,
                _uri: &str,
                _suffix_len: u64,
            ) -> Result<Option<cogzilla_io::RangeResponse>, IoError> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    // Revision A (equal size 16 bytes, distinct payload & validator).
                    self.entered_a.notify_one();
                    self.release_a.notified().await;
                    Ok(Some(cogzilla_io::RangeResponse {
                        bytes: Bytes::from_static(b"AAAA_PAYLOAD_IDX"),
                        total_size: Some(16),
                        etag: Some("\"rev-A\"".to_string()),
                        last_modified: None,
                    }))
                } else {
                    // Revision B (equal size 16 bytes, distinct payload & validator).
                    Ok(Some(cogzilla_io::RangeResponse {
                        bytes: Bytes::from_static(b"BBBB_PAYLOAD_IDX"),
                        total_size: Some(16),
                        etag: Some("\"rev-B\"".to_string()),
                        last_modified: None,
                    }))
                }
            }
            async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
                Ok(Some(16))
            }
            async fn get_ranges(
                &self,
                _uri: &str,
                _reqs: &[TileByteReq],
                _max_concurrency: usize,
            ) -> Result<Vec<Bytes>, IoError> {
                unreachable!()
            }
            async fn get_bytes_capped(&self, _uri: &str, _max_bytes: usize) -> Result<Bytes, IoError> {
                unreachable!()
            }
        }
        impl ZarrByteStore for TwoRevTailStore {}

        let store = TwoRevTailStore {
            calls: Arc::new(AtomicUsize::new(0)),
            entered_a: Arc::new(Notify::new()),
            release_a: Arc::new(Notify::new()),
        };
        let caches = Arc::new(ZarrCaches::new());
        let adapter = ByteStoreZarrAdapter::from_url(
            "https://example.com/sharded",
            store.clone(),
            Arc::clone(&caches),
        )
        .unwrap();

        // Start flight A and pause before it returns.
        let a_adapter = adapter.clone();
        let task_a = tokio::spawn(async move {
            a_adapter
                .get_shard_index_tail("c/0", 4, 2, 4, 16)
                .await
                .unwrap()
                .expect("tail A")
        });
        store.entered_a.notified().await;

        // Clear caches while A is in flight, then run B to completion FIRST.
        caches.clear();
        let tail_b = adapter
            .get_shard_index_tail("c/0", 4, 2, 4, 16)
            .await
            .unwrap()
            .expect("tail B");
        assert_eq!(tail_b.raw, b"BBBB_PAYLOAD_IDX");
        assert_eq!(tail_b.validator.as_deref(), Some("e:\"rev-B\""));

        // Now let stale equal-sized flight A finish LAST.
        store.release_a.notify_one();
        let tail_a = task_a.await.unwrap();
        assert_eq!(tail_a.raw, b"AAAA_PAYLOAD_IDX");

        // Subsequent reader MUST see B's payload + B's validator, NEVER A's tail paired with B's validator!
        let calls_before = store.calls.load(Ordering::SeqCst);
        let warm = adapter
            .get_shard_index_tail("c/0", 4, 2, 4, 16)
            .await
            .unwrap()
            .expect("warm tail");
        assert_eq!(store.calls.load(Ordering::SeqCst), calls_before);
        assert_eq!(warm.raw, b"BBBB_PAYLOAD_IDX");
        assert_eq!(warm.validator.as_deref(), Some("e:\"rev-B\""));
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn clear_epoch_gates_full_object_get_size_and_decoded_writes_1703() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::sync::Notify;

        #[derive(Clone)]
        struct PausedFullObjStore {
            calls: Arc<AtomicUsize>,
            entered_a: Arc<Notify>,
            release_a: Arc<Notify>,
        }
        impl ByteStore for PausedFullObjStore {
            async fn get_range(
                &self,
                _uri: &str,
                _offset: u64,
                _len: u64,
            ) -> Result<cogzilla_io::RangeResponse, IoError> {
                unreachable!()
            }
            async fn get_suffix(
                &self,
                _uri: &str,
                _suffix_len: u64,
            ) -> Result<Option<cogzilla_io::RangeResponse>, IoError> {
                Ok(None)
            }
            async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
                Ok(Some(8))
            }
            async fn get_ranges(
                &self,
                _uri: &str,
                _reqs: &[TileByteReq],
                _max_concurrency: usize,
            ) -> Result<Vec<Bytes>, IoError> {
                unreachable!()
            }
            async fn get_bytes_capped(&self, _uri: &str, _max_bytes: usize) -> Result<Bytes, IoError> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    self.entered_a.notify_one();
                    self.release_a.notified().await;
                    Ok(Bytes::from_static(b"OLD_FULL"))
                } else {
                    Ok(Bytes::from_static(b"NEW_FULL"))
                }
            }
        }
        impl ZarrByteStore for PausedFullObjStore {}

        let store = PausedFullObjStore {
            calls: Arc::new(AtomicUsize::new(0)),
            entered_a: Arc::new(Notify::new()),
            release_a: Arc::new(Notify::new()),
        };
        let caches = Arc::new(ZarrCaches::new());
        let adapter = ByteStoreZarrAdapter::from_url(
            "https://example.com/unsharded",
            store.clone(),
            Arc::clone(&caches),
        )
        .unwrap();

        let pre_clear_decoded_tok = adapter.decoded_chunk_token();

        // Pause loader A inside ZarrStore::get across caches.clear().
        let a_adapter = adapter.clone();
        let task_a = tokio::spawn(async move { a_adapter.get("c/0/0").await.unwrap() });
        store.entered_a.notified().await;

        caches.clear();

        // Loader B runs after clear() without waiting on detached A and populates NEW_FULL.
        let got_b = adapter.get("c/0/0").await.unwrap();
        assert_eq!(got_b.as_deref(), Some(b"NEW_FULL".as_slice()));

        // Release stale loader A; it must NOT overwrite NEW_FULL in remote_chunks.
        store.release_a.notify_one();
        let got_a = task_a.await.unwrap();
        assert_eq!(got_a.as_deref(), Some(b"OLD_FULL".as_slice()));

        let calls_before = store.calls.load(Ordering::SeqCst);
        let warm = adapter.get("c/0/0").await.unwrap();
        assert_eq!(store.calls.load(Ordering::SeqCst), calls_before);
        assert_eq!(warm.as_deref(), Some(b"NEW_FULL".as_slice()));

        // Pre-clear decoded write on ZarrStoreAdapter must be dropped after clear().
        adapter.put_decoded_chunk_at(
            "c/0/0",
            pre_clear_decoded_tok,
            Arc::new(b"STALE_DECODED".to_vec()),
        );
        assert!(adapter.get_decoded_chunk("c/0/0").is_none());
        let post_clear_tok = adapter.decoded_chunk_token();
        assert_ne!(pre_clear_decoded_tok, post_clear_tok);
        adapter.put_decoded_chunk_at(
            "c/0/0",
            post_clear_tok,
            Arc::new(b"FRESH_DECODED".to_vec()),
        );
        assert_eq!(
            adapter
                .get_decoded_chunk_at("c/0/0", post_clear_tok)
                .as_deref()
                .map(Vec::as_slice),
            Some(b"FRESH_DECODED".as_slice())
        );
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn size_plus_range_fallback_retries_on_total_size_or_length_disagreement_1703() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Clone)]
        struct FallbackResizeStore {
            size_calls: Arc<AtomicUsize>,
            range_calls: Arc<AtomicUsize>,
        }
        impl ByteStore for FallbackResizeStore {
            async fn get_range(
                &self,
                _uri: &str,
                _offset: u64,
                _len: u64,
            ) -> Result<cogzilla_io::RangeResponse, IoError> {
                let n = self.range_calls.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    // First attempt: total_size disagrees (20 != 16 from get_size).
                    Ok(cogzilla_io::RangeResponse {
                        bytes: Bytes::from_static(b"BAD1"),
                        total_size: Some(20),
                        etag: Some("\"v1\"".to_string()),
                        last_modified: None,
                    })
                } else {
                    // Retry attempt: total_size agrees (20 == 20) and length matches (4).
                    Ok(cogzilla_io::RangeResponse {
                        bytes: Bytes::from_static(b"OK20"),
                        total_size: Some(20),
                        etag: Some("\"v2\"".to_string()),
                        last_modified: None,
                    })
                }
            }
            async fn get_suffix(
                &self,
                _uri: &str,
                _suffix_len: u64,
            ) -> Result<Option<cogzilla_io::RangeResponse>, IoError> {
                // Simulate origin without suffix-range support.
                Ok(None)
            }
            async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
                let n = self.size_calls.fetch_add(1, Ordering::SeqCst);
                Ok(Some(if n == 0 { 16 } else { 20 }))
            }
            async fn get_ranges(
                &self,
                _uri: &str,
                _reqs: &[TileByteReq],
                _max_concurrency: usize,
            ) -> Result<Vec<Bytes>, IoError> {
                unreachable!()
            }
            async fn get_bytes_capped(&self, _uri: &str, _max_bytes: usize) -> Result<Bytes, IoError> {
                unreachable!()
            }
        }
        impl ZarrByteStore for FallbackResizeStore {}

        let store = FallbackResizeStore {
            size_calls: Arc::new(AtomicUsize::new(0)),
            range_calls: Arc::new(AtomicUsize::new(0)),
        };
        let caches = Arc::new(ZarrCaches::new());
        let adapter = ByteStoreZarrAdapter::from_url(
            "https://example.com/fallback",
            store.clone(),
            Arc::clone(&caches),
        )
        .unwrap();

        let tail = adapter
            .get_shard_index_tail("c/0", 4, 1, 4, 20)
            .await
            .expect("retry should succeed on consistent second attempt")
            .expect("tail present");
        assert_eq!(store.size_calls.load(Ordering::SeqCst), 2);
        assert_eq!(store.range_calls.load(Ordering::SeqCst), 2);
        assert_eq!(tail.total_size, 20);
        assert_eq!(tail.raw, b"OK20");
        assert_eq!(tail.validator.as_deref(), Some("e:\"v2\""));
    }

    #[tokio::test]
    async fn virtual_adapter_forwards_get_resolved_store_key_without_double_resolution() {
        use cogzilla_zarr::virtual_store::{
            ChunkLocation, VirtualChunkResolver, VirtualZarrStore, fetch_chunk_payloads,
        };
        use cogzilla_zarr::MemoryStore;

        struct AliasResolver;
        impl VirtualChunkResolver for AliasResolver {
            fn resolve_chunk<'a>(
                &'a self,
                key: &'a str,
            ) -> BoxFuture<'a, Result<Option<ChunkLocation>, ZarrError>> {
                let loc = match key {
                    "A" => Some(ChunkLocation::StoreKey("B".into())),
                    "B" => Some(ChunkLocation::Inline(b"inline-decoy-at-B".to_vec())),
                    _ => None,
                };
                Box::pin(async move { Ok(loc) })
            }
        }

        let mut mem = MemoryStore::new();
        mem.insert("B", b"backing-bytes-at-B".to_vec());
        let vstore: Arc<dyn ZarrStore> = Arc::new(VirtualZarrStore::new(mem, AliasResolver, false));
        let adapter: ByteStoreZarrAdapter<cogzilla_io::MemoryByteStore> =
            ByteStoreZarrAdapter::Virtual(vstore);

        assert_eq!(
            adapter.get_resolved_store_key("B").await.unwrap().as_deref(),
            Some(b"backing-bytes-at-B".as_slice())
        );
        assert_eq!(
            adapter.get("B").await.unwrap().as_deref(),
            Some(b"inline-decoy-at-B".as_slice())
        );
        let fetched = fetch_chunk_payloads(&adapter, &["A".to_string()], false, 1)
            .await
            .unwrap();
        assert_eq!(fetched[0].as_deref(), Some(b"backing-bytes-at-B".as_slice()));
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn wait_for_publication_distinguishes_published_outcomes_from_aborted_owner() {
        // Already-published value is returned immediately without awaiting `changed()`.
        let (tx, rx) = tokio::sync::watch::channel(Some(Ok(None)));
        drop(tx);
        assert!(matches!(wait_for_publication(rx).await, Some(Ok(None))));

        // Published Err completes the call rather than restarting election.
        let (tx, rx) = tokio::sync::watch::channel(None);
        let err = Arc::new(IoError::InvalidUri("boom".into()));
        tx.send_replace(Some(Err(Arc::clone(&err))));
        drop(tx);
        assert!(matches!(wait_for_publication(rx).await, Some(Err(_))));

        // Channel closed without publication returns None so follower restarts election.
        let (tx, rx) = tokio::sync::watch::channel(None);
        drop(tx);
        assert!(wait_for_publication(rx).await.is_none());
    }

    #[tokio::test]
    async fn mutable_generation_advance_reuses_strong_etag_and_rejects_weak_lm_or_absent_1986() {
        use std::collections::HashMap;
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use crate::zarr::cache::{DataGeneration, RootObject, ZarrRootRevision};

        #[derive(Clone)]
        struct ObjEntry {
            bytes: Vec<u8>,
            etag: Option<String>,
            last_modified: Option<String>,
        }

        #[derive(Clone, Default)]
        struct CountingValidatorStore {
            objs: Arc<Mutex<HashMap<String, ObjEntry>>>,
            payload_gets: Arc<AtomicUsize>,
            not_modified_304s: Arc<AtomicUsize>,
            unchanged_checks: Arc<AtomicUsize>,
        }

        impl CountingValidatorStore {
            fn put(&self, uri: &str, bytes: &[u8], etag: Option<&str>, lm: Option<&str>) {
                self.objs.lock().unwrap().insert(
                    uri.to_string(),
                    ObjEntry {
                        bytes: bytes.to_vec(),
                        etag: etag.map(str::to_string),
                        last_modified: lm.map(str::to_string),
                    },
                );
            }
        }

        impl ByteStore for CountingValidatorStore {
            async fn get_range(
                &self,
                uri: &str,
                offset: u64,
                len: u64,
            ) -> Result<cogzilla_io::RangeResponse, IoError> {
                self.payload_gets.fetch_add(1, Ordering::SeqCst);
                let map = self.objs.lock().unwrap();
                let entry = map.get(uri).ok_or_else(|| IoError::HttpStatus {
                    url: uri.to_string(),
                    status: 404,
                })?;
                let s = offset as usize;
                let e = (offset + len).min(entry.bytes.len() as u64) as usize;
                Ok(cogzilla_io::RangeResponse {
                    bytes: Bytes::copy_from_slice(&entry.bytes[s..e]),
                    total_size: Some(entry.bytes.len() as u64),
                    etag: entry.etag.clone(),
                    last_modified: entry.last_modified.clone(),
                })
            }

            async fn get_suffix(
                &self,
                uri: &str,
                suffix_len: u64,
            ) -> Result<Option<cogzilla_io::RangeResponse>, IoError> {
                self.payload_gets.fetch_add(1, Ordering::SeqCst);
                let map = self.objs.lock().unwrap();
                let Some(entry) = map.get(uri) else {
                    return Ok(None);
                };
                let total = entry.bytes.len() as u64;
                let keep = suffix_len.min(total) as usize;
                Ok(Some(cogzilla_io::RangeResponse {
                    bytes: Bytes::copy_from_slice(&entry.bytes[entry.bytes.len() - keep..]),
                    total_size: Some(total),
                    etag: entry.etag.clone(),
                    last_modified: entry.last_modified.clone(),
                }))
            }

            async fn get_size(&self, uri: &str) -> Result<Option<u64>, IoError> {
                Ok(self
                    .objs
                    .lock()
                    .unwrap()
                    .get(uri)
                    .map(|e| e.bytes.len() as u64))
            }

            async fn get_ranges(
                &self,
                uri: &str,
                reqs: &[TileByteReq],
                _max_concurrency: usize,
            ) -> Result<Vec<Bytes>, IoError> {
                self.payload_gets.fetch_add(1, Ordering::SeqCst);
                let map = self.objs.lock().unwrap();
                let entry = map.get(uri).ok_or_else(|| IoError::HttpStatus {
                    url: uri.to_string(),
                    status: 404,
                })?;
                Ok(reqs
                    .iter()
                    .map(|r| {
                        let s = r.offset as usize;
                        let e = (r.offset + u64::from(r.len)).min(entry.bytes.len() as u64) as usize;
                        Bytes::copy_from_slice(&entry.bytes[s..e])
                    })
                    .collect())
            }

            async fn get_bytes_capped(
                &self,
                uri: &str,
                _max_bytes: usize,
            ) -> Result<Bytes, IoError> {
                self.payload_gets.fetch_add(1, Ordering::SeqCst);
                self.objs
                    .lock()
                    .unwrap()
                    .get(uri)
                    .map(|e| Bytes::from(e.bytes.clone()))
                    .ok_or_else(|| IoError::HttpStatus {
                        url: uri.to_string(),
                        status: 404,
                    })
            }
        }

        impl ZarrByteStore for CountingValidatorStore {
            async fn zarr_get_object(
                &self,
                uri: &str,
                _max_bytes: usize,
                if_none_match: Option<&RemoteValidator>,
            ) -> Result<ConditionalBytes, IoError> {
                let map = self.objs.lock().unwrap();
                let entry = map.get(uri).ok_or_else(|| IoError::HttpStatus {
                    url: uri.to_string(),
                    status: 404,
                })?;
                if let Some(known) = if_none_match
                    && let Some(req_etag) = known.strong_etag()
                    && entry.etag.as_deref() == Some(req_etag)
                {
                    self.not_modified_304s.fetch_add(1, Ordering::SeqCst);
                    return Ok(ConditionalBytes::NotModified);
                }
                self.payload_gets.fetch_add(1, Ordering::SeqCst);
                let rv = RemoteValidator {
                    etag: entry.etag.clone(),
                    last_modified: entry.last_modified.clone(),
                };
                Ok(ConditionalBytes::Modified {
                    bytes: Bytes::from(entry.bytes.clone()),
                    validator: rv.is_present().then_some(rv),
                })
            }

            async fn zarr_is_unchanged(&self, uri: &str, known: &RemoteValidator) -> bool {
                self.unchanged_checks.fetch_add(1, Ordering::SeqCst);
                let Some(req_etag) = known.strong_etag() else {
                    return false;
                };
                self.objs
                    .lock()
                    .unwrap()
                    .get(uri)
                    .and_then(|e| e.etag.as_deref())
                    == Some(req_etag)
            }
        }

        let store = CountingValidatorStore::default();
        let caches = Arc::new(ZarrCaches::default());
        let base = ByteStoreZarrAdapter::from_url(
            "https://example.test/zarr",
            store.clone(),
            Arc::clone(&caches),
        )
        .unwrap();
        let fixed_root = ZarrRootRevision::Remote {
            object: RootObject::ZarrJson,
            validator: Arc::from("\"root#mgen:7\""),
        };
        let rev = |g: u64| ZarrSourceRevision::Mutable {
            root: fixed_root.clone(),
            data_generation: DataGeneration(g),
        };

        // 1. Unsharded + sharded with STRONG ETag: cold -> warm -> gen advance (unchanged) -> changed.
        store.put("https://example.test/zarr/u/0", b"UNSHARD_A", Some("\"s-a\""), None);
        store.put("https://example.test/zarr/s/0", b"SHARD__AidxA", Some("\"sh-a\""), None);

        let a1 = base.with_revision(&rev(1));
        assert_eq!(a1.get("u/0").await.unwrap().as_deref(), Some(b"UNSHARD_A".as_slice()));
        let (idx1, _, val1) = a1.get_suffix_with_size_and_validator("s/0", 4).await.unwrap().unwrap();
        assert_eq!(idx1, b"idxA");
        assert_eq!(a1.get_range_validated("s/0", 0, 8, val1.as_deref()).await.unwrap().as_deref(), Some(b"SHARD__A".as_slice()));
        let gets_after_cold = store.payload_gets.load(Ordering::SeqCst);
        assert_eq!(gets_after_cold, 3);

        // Warm same generation: 0 additional origin requests.
        assert_eq!(a1.get("u/0").await.unwrap().as_deref(), Some(b"UNSHARD_A".as_slice()));
        let (_, _, val1_warm) = a1.get_suffix_with_size_and_validator("s/0", 4).await.unwrap().unwrap();
        assert_eq!(a1.get_range_validated("s/0", 0, 8, val1_warm.as_deref()).await.unwrap().as_deref(), Some(b"SHARD__A".as_slice()));
        assert_eq!(store.payload_gets.load(Ordering::SeqCst), gets_after_cold);

        // Advance generation with unchanged strong ETag: revalidates with 0 extra payload GETs!
        let a2 = base.with_revision(&rev(2));
        assert_eq!(a2.get("u/0").await.unwrap().as_deref(), Some(b"UNSHARD_A".as_slice()));
        let (idx2, _, val2) = a2.get_suffix_with_size_and_validator("s/0", 4).await.unwrap().unwrap();
        assert_eq!(idx2, b"idxA");
        assert_eq!(a2.get_range_validated("s/0", 0, 8, val2.as_deref()).await.unwrap().as_deref(), Some(b"SHARD__A".as_slice()));
        assert_eq!(store.payload_gets.load(Ordering::SeqCst), gets_after_cold, "unchanged strong ETag must reuse payload bytes across generation advance");
        assert_eq!(store.not_modified_304s.load(Ordering::SeqCst), 1);
        assert_eq!(store.unchanged_checks.load(Ordering::SeqCst), 1);

        // Changed strong ETag across generation advance: fetches fresh B bytes.
        store.put("https://example.test/zarr/u/0", b"UNSHARD_B", Some("\"s-b\""), None);
        store.put("https://example.test/zarr/s/0", b"SHARD__BidxB", Some("\"sh-b\""), None);
        let a3 = base.with_revision(&rev(3));
        assert_eq!(a3.get("u/0").await.unwrap().as_deref(), Some(b"UNSHARD_B".as_slice()));
        let (idx3, _, val3) = a3.get_suffix_with_size_and_validator("s/0", 4).await.unwrap().unwrap();
        assert_eq!(idx3, b"idxB");
        assert_eq!(a3.get_range_validated("s/0", 0, 8, val3.as_deref()).await.unwrap().as_deref(), Some(b"SHARD__B".as_slice()));
        assert_eq!(store.payload_gets.load(Ordering::SeqCst), gets_after_cold + 3);

        // 2. Weak ETag, Last-Modified-only, and absent validator must NEVER authorize reuse across generation advance.
        for (idx, (tag, lm)) in [
            (Some("W/\"weak-same\""), None),
            (None, Some("Wed, 21 Oct 2015 07:28:00 GMT")),
            (None, None),
        ]
        .into_iter()
        .enumerate()
        {
            let u_key = format!("weak_u/{idx}");
            let s_key = format!("weak_s/{idx}");
            let u_uri = format!("https://example.test/zarr/{u_key}");
            let s_uri = format!("https://example.test/zarr/{s_key}");
            store.put(&u_uri, b"EQUAL_A!", tag, lm);
            store.put(&s_uri, b"PAYL_AAAidx1", tag, lm);

            let g_a = base.with_revision(&rev(10 + idx as u64 * 2));
            assert_eq!(g_a.get(&u_key).await.unwrap().as_deref(), Some(b"EQUAL_A!".as_slice()));
            let (_, _, sv_a) = g_a.get_suffix_with_size_and_validator(&s_key, 4).await.unwrap().unwrap();
            assert_eq!(g_a.get_range_validated(&s_key, 0, 8, sv_a.as_deref()).await.unwrap().as_deref(), Some(b"PAYL_AAA".as_slice()));

            // Replace with equal-length B keeping the exact same weak/LM/absent headers.
            store.put(&u_uri, b"EQUAL_B!", tag, lm);
            store.put(&s_uri, b"PAYL_BBBidx1", tag, lm);

            let gets_before = store.payload_gets.load(Ordering::SeqCst);
            let g_b = base.with_revision(&rev(11 + idx as u64 * 2));
            assert_eq!(g_b.get(&u_key).await.unwrap().as_deref(), Some(b"EQUAL_B!".as_slice()));
            let (_, _, sv_b) = g_b.get_suffix_with_size_and_validator(&s_key, 4).await.unwrap().unwrap();
            assert_eq!(g_b.get_range_validated(&s_key, 0, 8, sv_b.as_deref()).await.unwrap().as_deref(), Some(b"PAYL_BBB".as_slice()));
            assert_eq!(
                store.payload_gets.load(Ordering::SeqCst),
                gets_before + 3,
                "weak/LM/absent validator case {idx} must re-fetch unsharded + shard index + shard payload"
            );
        }
    }

    #[tokio::test]
    async fn decoded_chunk_publication_rejects_stale_clear_epoch_and_stale_source_revision_1986() {
        use crate::zarr::cache::{DataGeneration, RootObject, ZarrRootRevision};

        let store = MemoryByteStore::new();
        let caches = Arc::new(ZarrCaches::default());
        let base = ByteStoreZarrAdapter::from_url(
            "https://example.test/zarr",
            store,
            Arc::clone(&caches),
        )
        .unwrap();
        let root = ZarrRootRevision::Remote {
            object: RootObject::ZarrJson,
            validator: Arc::from("\"etag-fixed\""),
        };
        let rev1 = ZarrSourceRevision::Mutable {
            root: root.clone(),
            data_generation: DataGeneration(1),
        };
        let rev2 = ZarrSourceRevision::Mutable {
            root,
            data_generation: DataGeneration(2),
        };
        let a1 = base.with_revision(&rev1);
        let a2 = base.with_revision(&rev2);

        // 1. Clear-only race (same source revision): barrier-held decode must not refill cleared cache.
        let tok_before_clear = a1.decoded_chunk_token();
        let entered = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let a1_task = a1.clone();
        let entered_t = Arc::clone(&entered);
        let release_t = Arc::clone(&release);
        let worker = tokio::spawn(async move {
            entered_t.notify_one();
            release_t.notified().await;
            a1_task.put_decoded_chunk_at("c/0/0", tok_before_clear, Arc::new(b"OLD_EPOCH".to_vec()));
        });
        entered.notified().await;
        caches.decoded_chunks.clear();
        release.notify_one();
        worker.await.unwrap();
        assert!(
            a1.get_decoded_chunk("c/0/0").is_none(),
            "stale clear-epoch write must not refill cleared cache even on identical revision"
        );

        // 2. Source-revision advance without cache clear: old revision completion cannot populate new revision.
        let epoch_before = caches.decoded_chunks.clear_epoch();
        let tok_r1 = a1.decoded_chunk_token();
        let tok_r2 = a2.decoded_chunk_token();
        assert_eq!(tok_r1.clear_epoch, tok_r2.clear_epoch);
        a1.put_decoded_chunk_at("c/0/0", tok_r1, Arc::new(b"REV1_BYTES".to_vec()));
        assert_eq!(caches.decoded_chunks.clear_epoch(), epoch_before);
        assert!(
            a2.get_decoded_chunk_at("c/0/0", tok_r2).is_none(),
            "rev1 decoded publication must not become visible in rev2"
        );
    }
}
