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
use cogzilla_zarr::{ZarrError, ZarrStore};

use crate::error::TilerError;
use crate::zarr::cache::ZarrCaches;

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
        cache_scope: Option<Arc<str>>,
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
                cache_scope,
                ..
            } => f
                .debug_struct("ByteStore")
                .field("base_uri", &cogzilla_io::redact_http_url(base_uri))
                .field("is_remote", is_remote)
                .field("cache_scope", cache_scope)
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
                cache_scope,
            } => Self::ByteStore {
                base_uri: base_uri.clone(),
                store: store.clone(),
                caches: Arc::clone(caches),
                is_remote: *is_remote,
                cache_scope: cache_scope.clone(),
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

/// Cache scope of a mutable store: `root` identifies its root metadata, and `generation` advances
/// each time the TTL expires.
pub(crate) fn data_generation_scope(root: &str, generation: u64) -> String {
    format!("{root}#mgen:{generation}")
}

/// Split a scope made by [`data_generation_scope`]. Other scopes never expire (generation `0`).
fn split_data_generation(scope: Option<&str>) -> (Option<&str>, u64) {
    scope
        .and_then(|s| s.rsplit_once("#mgen:"))
        .and_then(|(root, generation)| Some((Some(root), generation.parse().ok()?)))
        .unwrap_or((scope, 0))
}

/// The validator in `token`, if it is a strong `ETag` and so identifies an object's exact bytes
/// (`Last-Modified` misses a second write within the same second).
fn strong_validator(token: Option<&str>) -> Option<RemoteValidator> {
    token
        .and_then(decode_remote_validator)
        .filter(|v| v.strong_etag().is_some())
}

/// Cache scope for bytes read from one revision of an object. Bytes identified by a strong `ETag`
/// stay usable when the data generation advances, so it is left out of their scope.
fn combine_cache_scope(scope: Option<&str>, object_validator: Option<&str>) -> Option<String> {
    let scope = match strong_validator(object_validator) {
        Some(_) => split_data_generation(scope).0,
        None => scope,
    };
    match (
        scope.filter(|s| !s.is_empty()),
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
    scope: Option<&str>,
    object_validator: Option<&str>,
) -> String {
    let scope = combine_cache_scope(scope, object_validator);
    format!("{}#whole_shard", scoped_cache_key(uri, scope.as_deref()))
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

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
type ShardTailPayload = (Bytes, u64, u64, Option<String>);

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
enum ShardTailFlightResolution<'a> {
    Ready(super::cache::TailFlightOutcome),
    Owner {
        flight: super::cache::OwnedTailFlight<'a>,
        remote_epoch: u64,
        size_epoch: u64,
    },
}

/// Wait for an in-flight shard-tail owner to publish a terminal outcome.
///
/// Returns `Some(outcome)` when the owner publishes `Ok(Some(_))`, `Ok(None)` (missing), or
/// `Err(shared)`, and `None` only when the owner drops/cancels before publishing so the caller
/// can re-enter election.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
async fn wait_for_publication(
    mut rx: tokio::sync::watch::Receiver<Option<super::cache::TailFlightOutcome>>,
) -> Option<super::cache::TailFlightOutcome> {
    loop {
        if let Some(res) = rx.borrow().clone() {
            return Some(res);
        }
        if rx.changed().await.is_err() {
            return None;
        }
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
enum ColdSuffixFetch {
    /// Returned directly by `zarr_fetch_suffix_with_meta` (may be wider than
    /// `fallback_suffix_bytes` when `probe_bytes > fallback_suffix_bytes`).
    Direct(ShardTailPayload),
    /// Returned by the bounded `size + range` fallback (always exact `fallback_suffix_bytes`).
    Fallback(ShardTailPayload),
    /// Object is absent (404 / NotFound on direct suffix GET, or `zarr_fetch_size` returned `None`).
    Missing,
}

/// Shared shard-tail singleflight election, TTL renewal, and clear-epoch capture loop used by
/// both exact suffix reads (`get_suffix_with_size_and_validator`) and speculative shard-tail reads
/// (`get_shard_index_tail`).
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
async fn resolve_or_claim_shard_tail_flight<'a, S: ZarrByteStore>(
    store: &S,
    caches: &'a ZarrCaches,
    uri: &str,
    canonical_key: &Arc<str>,
    index_key: &Arc<str>,
    generation: u64,
    cached_payload: impl Fn(u64, Option<&str>) -> Option<(Bytes, u64)>,
) -> ShardTailFlightResolution<'a> {
    use super::cache::TailClaim;
    let select_confirmed = |footer: Bytes, total_size: u64, validator: Option<String>| {
        if let Some((tail, start)) = cached_payload(total_size, validator.as_deref()) {
            (tail, start, total_size, validator)
        } else {
            let start = total_size.saturating_sub(footer.len() as u64);
            (footer, start, total_size, validator)
        }
    };
    loop {
        if let Some((footer, total_size, validator)) =
            caches.shard_indexes.get_confirmed(index_key, generation)
        {
            return ShardTailFlightResolution::Ready(Ok(Some(select_confirmed(
                footer, total_size, validator,
            ))));
        }
        match caches.shard_indexes.claim_tail_flight(canonical_key) {
            TailClaim::Owner(flight) => {
                // Capture remote/size clear epochs before awaiting renewal so a `clear()` during
                // `renew_shard_index` fences any subsequent cold-fetch cache writes from this
                // detached flight.
                let remote_epoch = caches.remote_chunks.clear_epoch();
                let size_epoch = caches.remote_chunks.size_clear_epoch();
                let flight = flight.confirming(generation);
                renew_shard_index(store, caches, uri, index_key, generation, &flight).await;
                // Re-check cache after claiming/renewal in case a predecessor just finished
                // or `renew_shard_index` confirmed the previous generation's index.
                if let Some((footer, total_size, validator)) =
                    caches.shard_indexes.get_confirmed(index_key, generation)
                {
                    let resolved = select_confirmed(footer, total_size, validator);
                    flight.finish(Ok(Some(resolved.clone())));
                    return ShardTailFlightResolution::Ready(Ok(Some(resolved)));
                }
                return ShardTailFlightResolution::Owner {
                    flight,
                    remote_epoch,
                    size_epoch,
                };
            }
            TailClaim::Follower(rx) => {
                if let Some(outcome) = wait_for_publication(rx).await {
                    return ShardTailFlightResolution::Ready(outcome);
                }
                // Owner cancelled/dropped before publication: retry election.
            }
        }
    }
}

/// Cold shard-tail fetch: issue a suffix GET for `probe_bytes` (releasing any speculative credit
/// immediately after the suffix GET), and if the origin lacks suffix-range support or omits
/// `total_size`, fall back to `size + range` for `fallback_suffix_bytes` with a bounded 2-attempt
/// resize-retry loop when reported `total_size` or returned byte length disagree (`#1703`).
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
async fn fetch_suffix_with_size_retry<S: ZarrByteStore>(
    store: &S,
    uri: &str,
    probe_bytes: u64,
    fallback_suffix_bytes: u64,
    credit: Option<super::cache::SpeculativeCreditGuard<'_>>,
) -> Result<ColdSuffixFetch, IoError> {
    let fetched = store.zarr_fetch_suffix_with_meta(uri, probe_bytes).await;
    drop(credit);
    match fetched {
        Ok(Some(rr)) if rr.total_size.is_some() => {
            let total_size = rr.total_size.unwrap_or(0);
            let start = total_size.saturating_sub(rr.bytes.len() as u64);
            let validator =
                encode_remote_validator(rr.etag.as_deref(), rr.last_modified.as_deref());
            return Ok(ColdSuffixFetch::Direct((
                rr.bytes, start, total_size, validator,
            )));
        }
        Ok(_) => {}
        Err(err) => {
            let is_missing = matches!(&err, IoError::HttpStatus { status: 404, .. })
                || matches!(&err, IoError::Fs(io_e) if io_e.kind() == std::io::ErrorKind::NotFound);
            if is_missing {
                return Ok(ColdSuffixFetch::Missing);
            }
            return Err(err);
        }
    }

    for attempt in 0..2 {
        let Some(total_size) = store.zarr_fetch_size(uri).await? else {
            return Ok(ColdSuffixFetch::Missing);
        };
        let start = total_size.saturating_sub(fallback_suffix_bytes);
        let expected_len = total_size.saturating_sub(start);
        let rr = store
            .zarr_fetch_range_with_meta(uri, start, total_size, None)
            .await?;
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
        return Ok(ColdSuffixFetch::Fallback((
            rr.bytes, start, total_size, validator,
        )));
    }
    Err(IoError::SourceChanged {
        url: uri.to_string(),
    })
}

/// Pack `(total_size, start, validator, tail_bytes)` as one revision-owned record so speculative
/// tails can never be paired with a different revision's validator (`#1703`).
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
        _ => {
            packed.extend_from_slice(&u32::MAX.to_le_bytes());
        }
    }
    packed.extend_from_slice(tail);
    Bytes::from(packed)
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn cached_speculative_tail(
    caches: &ZarrCaches,
    whole_shard_key: &str,
    index_bytes: u64,
    expected_total_size: u64,
    expected_validator: Option<&str>,
) -> Option<(Bytes, u64)> {
    let packed = caches.remote_chunks.get(whole_shard_key)?;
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
        (Some(vstr), vend)
    };
    if rec_total != expected_total_size || rec_validator != expected_validator {
        return None;
    }
    let payload = packed.slice(payload_offset..);
    if start.checked_add(payload.len() as u64) == Some(rec_total)
        && (payload.len() as u64) >= index_bytes
    {
        Some((payload, start))
    } else {
        None
    }
}

async fn store_get_ranges<S: ZarrByteStore>(
    store: &S,
    caches: &ZarrCaches,
    uri: &str,
    cache_scope: Option<&str>,
    ranges: &[(u64, u64)],
    allow_not_found: bool,
) -> Result<Vec<Option<Vec<u8>>>, ZarrError> {
    store_get_ranges_validated(store, caches, uri, cache_scope, ranges, allow_not_found, None).await
}

async fn store_get_ranges_validated<S: ZarrByteStore>(
    store: &S,
    caches: &ZarrCaches,
    uri: &str,
    cache_scope: Option<&str>,
    ranges: &[(u64, u64)],
    allow_not_found: bool,
    validator: Option<&str>,
) -> Result<Vec<Option<Vec<u8>>>, ZarrError> {
    if ranges.is_empty() {
        return Ok(Vec::new());
    }
    let remote_val = validator.and_then(decode_remote_validator);
    let combined_scope = combine_cache_scope(cache_scope, validator);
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
                        caches
                            .remote_chunks
                            .put(Arc::clone(&unique_ranges[u_idx].2), compact);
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
    cache_scope: Option<&str>,
    max_bytes: usize,
) -> Result<Option<Vec<u8>>, ZarrError> {
    let cache_key = scoped_cache_key(uri, cache_scope);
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
                cache_scope: None,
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
            cache_scope: None,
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

    /// Return a clone of this adapter whose `remote_chunks` and `shard_indexes` cache keys are
    /// scoped to `scope` (typically the store's root metadata validator or generation token).
    ///
    /// Scoping cache keys by store generation ensures that when a remote Zarr store's root
    /// metadata validator changes, subsequent metadata, chunk, range, size, and shard-index reads
    /// bypass stale entries from prior generations without locking or affecting other stores.
    pub(crate) fn with_cache_scope(&self, scope: &str) -> Self {
        let mut cloned = self.clone();
        if let Self::ByteStore { cache_scope, .. } = &mut cloned {
            *cache_scope = (!scope.is_empty()).then(|| Arc::<str>::from(scope));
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

    fn decoded_chunk_generation(&self) -> u64 {
        self.0.decoded_chunk_generation()
    }

    fn get_decoded_chunk(&self, key: &str) -> Option<Arc<Vec<u8>>> {
        self.0.get_decoded_chunk(key)
    }

    fn get_decoded_chunk_at(&self, key: &str, generation: u64) -> Option<Arc<Vec<u8>>> {
        self.0.get_decoded_chunk_at(key, generation)
    }

    fn put_decoded_chunk(&self, key: &str, bytes: Arc<Vec<u8>>) {
        self.0.put_decoded_chunk(key, bytes);
    }

    fn put_decoded_chunk_at(&self, key: &str, generation: u64, bytes: Arc<Vec<u8>>) {
        self.0.put_decoded_chunk_at(key, generation, bytes);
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
                    match store.zarr_fetch_suffix_with_meta(&uri, suffix_bytes).await {
                        Ok(Some(rr)) => {
                            if let Some(total_size) = rr.total_size {
                                let val = encode_remote_validator(
                                    rr.etag.as_deref(),
                                    rr.last_modified.as_deref(),
                                );
                                return Ok(Some((rr.bytes.to_vec(), total_size, val)));
                            }
                        }
                        Ok(None) => {}
                        Err(err) => return map_io_err(key_owned, err),
                    }
                    for attempt in 0..2 {
                        let total_size = match store.zarr_fetch_size(&uri).await {
                            Ok(Some(sz)) => sz,
                            Ok(None) => return Ok(None),
                            Err(err) => return map_io_err(key_owned, err),
                        };
                        let start = total_size.saturating_sub(suffix_bytes);
                        let expected_len = total_size.saturating_sub(start);
                        match store
                            .zarr_fetch_range_with_meta(&uri, start, total_size, None)
                            .await
                        {
                            Ok(rr) => {
                                let total_ok =
                                    rr.total_size.is_none_or(|actual| actual == total_size);
                                let len_ok = rr.bytes.len() as u64 == expected_len;
                                if !total_ok || !len_ok {
                                    if attempt == 0 {
                                        continue;
                                    }
                                    return Err(ZarrError::SourceChanged { key: key_owned });
                                }
                                let val = encode_remote_validator(
                                    rr.etag.as_deref(),
                                    rr.last_modified.as_deref(),
                                );
                                return Ok(Some((rr.bytes.to_vec(), total_size, val)));
                            }
                            Err(err) => return map_io_err(key_owned, err),
                        }
                    }
                    Err(ZarrError::SourceChanged { key: key_owned })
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

    fn decoded_chunk_generation(&self) -> u64 {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { .. } => 0,
            Self::ByteStore { caches, .. } => caches.decoded_chunks.clear_epoch(),
            Self::Virtual(vs) => vs.decoded_chunk_generation(),
        }
    }

    fn get_decoded_chunk(&self, key: &str) -> Option<Arc<Vec<u8>>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { .. } => None,
            Self::ByteStore {
                base_uri,
                caches,
                cache_scope,
                ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let cache_key = scoped_cache_key(&uri, cache_scope.as_deref());
                caches.decoded_chunks.get(&cache_key)
            }
            Self::Virtual(vs) => vs.get_decoded_chunk(key),
        }
    }

    fn get_decoded_chunk_at(&self, key: &str, generation: u64) -> Option<Arc<Vec<u8>>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { .. } => None,
            Self::ByteStore { caches, .. } => {
                if caches.decoded_chunks.clear_epoch() != generation {
                    return None;
                }
                self.get_decoded_chunk(key)
            }
            Self::Virtual(vs) => vs.get_decoded_chunk_at(key, generation),
        }
    }

    fn put_decoded_chunk(&self, key: &str, bytes: Arc<Vec<u8>>) {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { .. } => {}
            Self::ByteStore {
                base_uri,
                caches,
                cache_scope,
                ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let cache_key = scoped_cache_key(&uri, cache_scope.as_deref());
                caches.decoded_chunks.put(Arc::from(cache_key), bytes);
            }
            Self::Virtual(vs) => vs.put_decoded_chunk(key, bytes),
        }
    }

    fn put_decoded_chunk_at(&self, key: &str, generation: u64, bytes: Arc<Vec<u8>>) {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { .. } => {}
            Self::ByteStore {
                base_uri,
                caches,
                cache_scope,
                ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let cache_key = scoped_cache_key(&uri, cache_scope.as_deref());
                caches
                    .decoded_chunks
                    .put_if_epoch(Arc::from(cache_key), bytes, generation);
            }
            Self::Virtual(vs) => vs.put_decoded_chunk_at(key, generation, bytes),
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
                cache_scope,
                ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let (root_scope, generation) = split_data_generation(cache_scope.as_deref());
                let cache_key = scoped_cache_key(&uri, root_scope);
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
                cache_scope,
                ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let cache_scope = cache_scope.clone();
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
                        cache_scope.as_deref(),
                        &[(start, end - start)],
                        true,
                        validator_owned.as_deref(),
                    )
                    .await
                    {
                        Ok(mut res) => Ok(res.pop().flatten()),
                        Err(err @ ZarrError::SourceChanged { .. }) => {
                            caches.shard_indexes.remove_uri(&uri);
                            let size_key = scoped_cache_key(&uri, cache_scope.as_deref());
                            caches.remote_chunks.remove_size(&size_key);
                            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                            {
                                let whole_key = scoped_whole_shard_cache_key(
                                    &uri,
                                    cache_scope.as_deref(),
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
                cache_scope,
                ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let cache_key = scoped_cache_key(&uri, cache_scope.as_deref());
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
                cache_scope,
                ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let cache_key =
                    scoped_suffix_cache_key(&uri, cache_scope.as_deref(), suffix_bytes);
                let size_key = scoped_cache_key(&uri, cache_scope.as_deref());
                let store = store.clone();
                let caches = Arc::clone(caches);
                let key_owned = key.to_string();
                Box::pin(async move {
                    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                    {
                        // Elect on the same canonical `(uri, cache_scope, suffix_bytes)` tail
                        // flight as `get_shard_index_tail` so a single-shard footer read and a
                        // speculative batch read never issue two cold suffix GETs (#1628).
                        let canonical_key: Arc<str> = Arc::from(cache_key.as_str());
                        let (root_scope, generation) =
                            split_data_generation(cache_scope.as_deref());
                        let index_key: Arc<str> =
                            Arc::from(scoped_suffix_cache_key(&uri, root_scope, suffix_bytes));
                        let (flight, size_epoch) = match resolve_or_claim_shard_tail_flight(
                            &store,
                            &caches,
                            &uri,
                            &canonical_key,
                            &index_key,
                            generation,
                            |_, _| None,
                        )
                        .await
                        {
                            ShardTailFlightResolution::Ready(Ok(Some((
                                tail,
                                _start,
                                total_size,
                                validator,
                            )))) => {
                                // A speculative winner may return a wider tail; slice the exact
                                // trailing `suffix_bytes` footer.
                                let keep = (tail.len() as u64).min(suffix_bytes) as usize;
                                let footer = tail.slice(tail.len() - keep..);
                                return Ok(Some((footer.to_vec(), total_size, validator)));
                            }
                            ShardTailFlightResolution::Ready(Ok(None)) => return Ok(None),
                            ShardTailFlightResolution::Ready(Err(err)) => {
                                return map_io_err(key_owned, IoError::Shared(err));
                            }
                            ShardTailFlightResolution::Owner {
                                flight, size_epoch, ..
                            } => (flight, size_epoch),
                        };

                        match fetch_suffix_with_size_retry(
                            &store,
                            &uri,
                            suffix_bytes,
                            suffix_bytes,
                            None,
                        )
                        .await
                        {
                            Ok(
                                ColdSuffixFetch::Direct((bytes, start, total_size, validator))
                                | ColdSuffixFetch::Fallback((bytes, start, total_size, validator)),
                            ) => {
                                caches.remote_chunks.record_size_if_epoch(
                                    &size_key,
                                    Some(total_size),
                                    size_epoch,
                                );
                                flight.put_index_if_fresh(
                                    Arc::clone(&index_key),
                                    bytes.clone(),
                                    total_size,
                                    validator.clone(),
                                );
                                let out = bytes.to_vec();
                                flight.finish(Ok(Some((
                                    bytes,
                                    start,
                                    total_size,
                                    validator.clone(),
                                ))));
                                Ok(Some((out, total_size, validator)))
                            }
                            Ok(ColdSuffixFetch::Missing) => {
                                flight.finish(Ok(None));
                                Ok(None)
                            }
                            Err(err) => {
                                let shared = Arc::new(err);
                                flight.finish(Err(Arc::clone(&shared)));
                                map_io_err(key_owned, IoError::Shared(shared))
                            }
                        }
                    }
                    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
                    caches
                        .shard_indexes
                        .get_or_fetch_with_validator(&cache_key, || async {
                            match store.zarr_fetch_suffix_with_meta(&uri, suffix_bytes).await {
                                Ok(Some(rr)) => {
                                    if let Some(total_size) = rr.total_size {
                                        caches
                                            .remote_chunks
                                            .record_size(&size_key, Some(total_size));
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
                cache_scope,
                ..
            } => {
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                let (uri, cache_scope, store, caches) = (
                    format!("{base_uri}/{}", key.trim_start_matches('/')),
                    cache_scope.clone(),
                    store.clone(),
                    Arc::clone(caches),
                );
                let key_owned = key.to_string();
                Box::pin(async move {
                    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                    {
                        let size_key = scoped_cache_key(&uri, cache_scope.as_deref());
                        let canonical_key: Arc<str> = Arc::from(scoped_suffix_cache_key(
                            &uri,
                            cache_scope.as_deref(),
                            index_bytes,
                        ));
                        let (root_scope, generation) =
                            split_data_generation(cache_scope.as_deref());
                        let index_key: Arc<str> =
                            Arc::from(scoped_suffix_cache_key(&uri, root_scope, index_bytes));
                        let whole_shard_key = |validator: Option<&str>| {
                            scoped_whole_shard_cache_key(&uri, cache_scope.as_deref(), validator)
                        };

                        const SPECULATIVE_MAX_BYTES: u64 = 256 * 1024;
                        const SPECULATIVE_INFLIGHT_BUDGET: u64 = 1024 * 1024;
                        const SMALL_UNCOMPRESSED_SHARD_CAP: u64 = 2 * 1024 * 1024;

                        let (flight, remote_epoch, size_epoch) =
                            match resolve_or_claim_shard_tail_flight(
                                &store,
                                &caches,
                                &uri,
                                &canonical_key,
                                &index_key,
                                generation,
                                |total_size, validator| {
                                    cached_speculative_tail(
                                        &caches,
                                        &whole_shard_key(validator),
                                        index_bytes,
                                        total_size,
                                        validator,
                                    )
                                },
                            )
                            .await
                            {
                                ShardTailFlightResolution::Ready(Ok(Some((
                                    bytes,
                                    start,
                                    total_size,
                                    validator,
                                )))) => {
                                    return Ok(Some(cogzilla_zarr::ShardIndexTail {
                                        raw: bytes.to_vec(),
                                        start,
                                        total_size,
                                        validator,
                                    }));
                                }
                                ShardTailFlightResolution::Ready(Ok(None)) => return Ok(None),
                                ShardTailFlightResolution::Ready(Err(shared)) => {
                                    return map_io_err(key_owned, IoError::Shared(shared));
                                }
                                ShardTailFlightResolution::Owner {
                                    flight,
                                    remote_epoch,
                                    size_epoch,
                                } => (flight, remote_epoch, size_epoch),
                            };

                        // Per-array prefix (strip trailing chunk coordinates after `/c/`,
                        // or fall back to stripping the final path segment for `.`-separated
                        // chunk keys) so once one shard reveals its size, sibling shards
                        // know whether speculative suffix fetch fits or should be suppressed.
                        let array_size_hint_key = uri
                            .rsplit_once("/c/")
                            .or_else(|| uri.rsplit_once('/'))
                            .map(|(prefix, _)| {
                                let base = format!("{prefix}/#shard_size_hint");
                                scoped_cache_key(&base, root_scope)
                            });

                        // Decide speculative probe width under nonblocking credit budget.
                        let known_or_hint_sz = caches
                            .remote_chunks
                            .cached_size(&size_key)
                            .or_else(|| {
                                array_size_hint_key
                                    .as_deref()
                                    .and_then(|k| caches.remote_chunks.cached_size(k))
                            });
                        let desired_probe = if let Some(known_sz) = known_or_hint_sz {
                            if known_sz <= SPECULATIVE_MAX_BYTES {
                                known_sz.max(index_bytes)
                            } else {
                                // Learned large shard: suppress speculative over-fetch.
                                index_bytes
                            }
                        } else if (uncompressed_shard_bytes <= SMALL_UNCOMPRESSED_SHARD_CAP
                            && demanded_chunks >= 1)
                            || (demanded_chunks >= 4
                                && total_inner_chunks > 0
                                && demanded_chunks.saturating_mul(4) >= total_inner_chunks)
                        {
                            SPECULATIVE_MAX_BYTES.saturating_add(index_bytes)
                        } else {
                            index_bytes
                        };

                        let extra = desired_probe.saturating_sub(index_bytes);
                        let credit = if extra > 0 {
                            caches
                                .shard_indexes
                                .try_reserve_speculative(extra, SPECULATIVE_INFLIGHT_BUDGET)
                        } else {
                            None
                        };
                        let probe_bytes = if credit.is_some() {
                            desired_probe
                        } else {
                            index_bytes
                        };

                        match fetch_suffix_with_size_retry(
                            &store,
                            &uri,
                            probe_bytes,
                            index_bytes,
                            credit,
                        )
                        .await
                        {
                            Ok(ColdSuffixFetch::Direct((
                                bytes,
                                tail_start,
                                total_size,
                                validator,
                            ))) => {
                                if flight.is_fresh() {
                                    caches.remote_chunks.record_size_if_epoch(
                                        &size_key,
                                        Some(total_size),
                                        size_epoch,
                                    );
                                    if let Some(ref hint_key) = array_size_hint_key {
                                        caches.remote_chunks.record_size_if_epoch(
                                            hint_key,
                                            Some(total_size),
                                            size_epoch,
                                        );
                                    }
                                    // Publish speculative tail (whole small shard or partial tail
                                    // up to SPECULATIVE_MAX_BYTES + index_bytes) as ONE
                                    // revision-owned record gated on flight epoch BEFORE publishing
                                    // the footer.
                                    if (bytes.len() as u64) > index_bytes
                                        && (bytes.len() as u64)
                                            <= SPECULATIVE_MAX_BYTES.saturating_add(index_bytes)
                                    {
                                        let packed = pack_speculative_tail(
                                            &bytes,
                                            tail_start,
                                            total_size,
                                            validator.as_deref(),
                                        );
                                        caches.remote_chunks.put_if_epoch(
                                            Arc::from(whole_shard_key(validator.as_deref())),
                                            packed,
                                            remote_epoch,
                                        );
                                    }
                                    // Retain ONLY the compact footer in durable shard_indexes so
                                    // speculative payload bytes are never pinned there.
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
                                let raw = bytes.to_vec();
                                flight.finish(Ok(Some((
                                    bytes,
                                    tail_start,
                                    total_size,
                                    validator.clone(),
                                ))));
                                Ok(Some(cogzilla_zarr::ShardIndexTail {
                                    raw,
                                    start: tail_start,
                                    total_size,
                                    validator,
                                }))
                            }
                            Ok(ColdSuffixFetch::Fallback((bytes, start, total_size, validator))) => {
                                let compact = Bytes::copy_from_slice(&bytes);
                                if flight.is_fresh() {
                                    caches.remote_chunks.record_size_if_epoch(
                                        &size_key,
                                        Some(total_size),
                                        size_epoch,
                                    );
                                    flight.put_index_if_fresh(
                                        Arc::clone(&index_key),
                                        compact.clone(),
                                        total_size,
                                        validator.clone(),
                                    );
                                }
                                let raw = compact.to_vec();
                                flight.finish(Ok(Some((
                                    compact,
                                    start,
                                    total_size,
                                    validator.clone(),
                                ))));
                                Ok(Some(cogzilla_zarr::ShardIndexTail {
                                    raw,
                                    start,
                                    total_size,
                                    validator,
                                }))
                            }
                            Ok(ColdSuffixFetch::Missing) => {
                                flight.finish(Ok(None));
                                Ok(None)
                            }
                            Err(err) => {
                                let shared = Arc::new(err);
                                flight.finish(Err(Arc::clone(&shared)));
                                map_io_err(key_owned, IoError::Shared(shared))
                            }
                        }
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
                cache_scope,
                ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let store = store.clone();
                let caches = Arc::clone(caches);
                let cache_scope = cache_scope.clone();
                let validator_owned = validator.map(str::to_string);
                Box::pin(async move {
                    match store_get_ranges_validated(
                        &store,
                        &caches,
                        &uri,
                        cache_scope.as_deref(),
                        ranges,
                        true,
                        validator_owned.as_deref(),
                    )
                    .await
                    {
                        Ok(out) => Ok(out),
                        Err(err @ ZarrError::SourceChanged { .. }) => {
                            caches.shard_indexes.remove_uri(&uri);
                            let size_key = scoped_cache_key(&uri, cache_scope.as_deref());
                            caches.remote_chunks.remove_size(&size_key);
                            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                            {
                                let whole_key = scoped_whole_shard_cache_key(
                                    &uri,
                                    cache_scope.as_deref(),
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
                cache_scope,
                ..
            } => {
                let store = store.clone();
                let caches = Arc::clone(caches);
                let cache_scope = cache_scope.clone();
                Box::pin(async move {
                    self.check_external_uri(uri)?;
                    store_get_ranges(&store, &caches, uri, cache_scope.as_deref(), ranges, false)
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
                cache_scope,
                ..
            } => {
                let store = store.clone();
                let caches = Arc::clone(caches);
                let cache_scope = cache_scope.clone();
                Box::pin(async move {
                    self.check_external_uri(uri)?;
                    store_get_object(&store, &caches, uri, cache_scope.as_deref(), max_bytes).await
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
        let read = async |generation| {
            let adapter = base.with_cache_scope(&data_generation_scope("root", generation));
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
        let gen1 = base.with_cache_scope("zarr.json:\"etag-1\"");
        let gen2 = base.with_cache_scope("zarr.json:\"etag-2\"");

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

        let pre_clear_decoded_gen = adapter.decoded_chunk_generation();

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
            pre_clear_decoded_gen,
            Arc::new(b"STALE_DECODED".to_vec()),
        );
        assert!(adapter.get_decoded_chunk("c/0/0").is_none());
        let post_clear_gen = adapter.decoded_chunk_generation();
        assert_ne!(pre_clear_decoded_gen, post_clear_gen);
        adapter.put_decoded_chunk_at(
            "c/0/0",
            post_clear_gen,
            Arc::new(b"FRESH_DECODED".to_vec()),
        );
        assert_eq!(
            adapter
                .get_decoded_chunk_at("c/0/0", post_clear_gen)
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
    async fn poll_once_pending<F: std::future::Future + Unpin>(fut: &mut F) {
        let mut polled = false;
        std::future::poll_fn(|cx| {
            if polled {
                return std::task::Poll::Ready(());
            }
            polled = true;
            assert!(
                std::pin::Pin::new(&mut *fut).poll(cx).is_pending(),
                "expected follower future to park on in-flight owner"
            );
            std::task::Poll::Ready(())
        })
        .await;
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    type ScriptQueue<T> = Arc<std::sync::Mutex<std::collections::VecDeque<T>>>;

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[derive(Clone)]
    struct ScriptedTailStore {
        suffix_calls: Arc<std::sync::atomic::AtomicUsize>,
        size_calls: Arc<std::sync::atomic::AtomicUsize>,
        range_calls: Arc<std::sync::atomic::AtomicUsize>,
        unchanged_calls: Arc<std::sync::atomic::AtomicUsize>,
        requested_suffix_lens: Arc<std::sync::Mutex<Vec<u64>>>,
        requested_ranges: Arc<std::sync::Mutex<Vec<(u64, u64)>>>,
        suffix_script: ScriptQueue<Result<Option<cogzilla_io::RangeResponse>, IoError>>,
        size_script: ScriptQueue<Result<Option<u64>, IoError>>,
        range_script: ScriptQueue<Result<cogzilla_io::RangeResponse, IoError>>,
        unchanged_script: ScriptQueue<bool>,
        gate_suffix_call: Option<usize>,
        gate_unchanged_call: Option<usize>,
        entered: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    impl ScriptedTailStore {
        fn new() -> Self {
            Self {
                suffix_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                size_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                range_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                unchanged_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                requested_suffix_lens: Arc::new(std::sync::Mutex::new(Vec::new())),
                requested_ranges: Arc::new(std::sync::Mutex::new(Vec::new())),
                suffix_script: Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new())),
                size_script: Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new())),
                range_script: Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new())),
                unchanged_script: Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new())),
                gate_suffix_call: None,
                gate_unchanged_call: None,
                entered: Arc::new(tokio::sync::Notify::new()),
                release: Arc::new(tokio::sync::Notify::new()),
            }
        }

        fn counts(&self) -> (usize, usize, usize) {
            use std::sync::atomic::Ordering;
            (
                self.suffix_calls.load(Ordering::SeqCst),
                self.size_calls.load(Ordering::SeqCst),
                self.range_calls.load(Ordering::SeqCst),
            )
        }

        fn push_suffix(&self, resp: Result<Option<cogzilla_io::RangeResponse>, IoError>) {
            self.suffix_script.lock().unwrap().push_back(resp);
        }

        fn push_size(&self, resp: Result<Option<u64>, IoError>) {
            self.size_script.lock().unwrap().push_back(resp);
        }

        fn push_range(&self, resp: Result<cogzilla_io::RangeResponse, IoError>) {
            self.range_script.lock().unwrap().push_back(resp);
        }

        fn push_unchanged(&self, unchanged: bool) {
            self.unchanged_script.lock().unwrap().push_back(unchanged);
        }
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    impl ByteStore for ScriptedTailStore {
        async fn get_range(
            &self,
            _uri: &str,
            offset: u64,
            len: u64,
        ) -> Result<cogzilla_io::RangeResponse, IoError> {
            use std::sync::atomic::Ordering;
            self.range_calls.fetch_add(1, Ordering::SeqCst);
            self.requested_ranges
                .lock()
                .unwrap()
                .push((offset, offset + len));
            self.range_script
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected get_range call")
        }

        async fn get_suffix(
            &self,
            _uri: &str,
            suffix_len: u64,
        ) -> Result<Option<cogzilla_io::RangeResponse>, IoError> {
            use std::sync::atomic::Ordering;
            let n = self.suffix_calls.fetch_add(1, Ordering::SeqCst);
            self.requested_suffix_lens.lock().unwrap().push(suffix_len);
            let scripted = self
                .suffix_script
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected get_suffix call");
            if self.gate_suffix_call == Some(n) {
                self.entered.notify_one();
                self.release.notified().await;
            }
            // Honor requested suffix_len when a full object buffer was scripted.
            Ok(match scripted? {
                Some(mut rr) => {
                    let keep = (rr.bytes.len() as u64).min(suffix_len) as usize;
                    rr.bytes = rr.bytes.slice(rr.bytes.len() - keep..);
                    Some(rr)
                }
                None => None,
            })
        }

        async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
            use std::sync::atomic::Ordering;
            self.size_calls.fetch_add(1, Ordering::SeqCst);
            self.size_script
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected get_size call")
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

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    impl ZarrByteStore for ScriptedTailStore {
        fn zarr_is_unchanged(
            &self,
            _uri: &str,
            _validator: &cogzilla_io::RemoteValidator,
        ) -> impl Future<Output = bool> + MaybeSend {
            use std::sync::atomic::Ordering;
            let store = self.clone();
            async move {
                let n = store.unchanged_calls.fetch_add(1, Ordering::SeqCst);
                if store.gate_unchanged_call == Some(n) {
                    store.entered.notify_one();
                    store.release.notified().await;
                }
                store
                    .unchanged_script
                    .lock()
                    .unwrap()
                    .pop_front()
                    .unwrap_or(false)
            }
        }
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn shard_tail_cross_caller_joining_both_ownership_orders_1966() {
        // 1. Speculative owner -> exact-suffix follower:
        //    Speculative fetches full 16-byte shard; exact follower slices off just the 4-byte footer.
        {
            let mut store = ScriptedTailStore::new();
            store.gate_suffix_call = Some(0);
            store.push_suffix(Ok(Some(cogzilla_io::RangeResponse {
                bytes: Bytes::from_static(b"abcdefghijklWXYZ"),
                total_size: Some(16),
                etag: Some("\"v1\"".to_string()),
                last_modified: None,
            })));
            let caches = Arc::new(ZarrCaches::new());
            let adapter = ByteStoreZarrAdapter::from_url(
                "https://example.com/cross-spec-owner",
                store.clone(),
                Arc::clone(&caches),
            )
            .unwrap();

            let owner_adapter = adapter.clone();
            let owner = tokio::spawn(async move {
                owner_adapter
                    .get_shard_index_tail("c/0", 4, 2, 4, 16)
                    .await
                    .unwrap()
                    .expect("speculative owner tail")
            });
            store.entered.notified().await;

            let mut follower = std::pin::pin!(adapter.get_suffix_with_size_and_validator("c/0", 4));
            poll_once_pending(&mut follower).await;

            store.release.notify_one();
            let (spec_tail, exact_res) = tokio::join!(owner, follower);
            let spec_tail = spec_tail.unwrap();
            let (exact_footer, exact_total, exact_val) = exact_res.unwrap().expect("exact hit");

            assert_eq!(store.counts(), (1, 0, 0), "single cold suffix GET for pair");
            assert_eq!(exact_footer, b"WXYZ");
            assert_eq!(exact_total, 16);
            assert_eq!(exact_val.as_deref(), Some("e:\"v1\""));

            assert_eq!(spec_tail.raw, b"abcdefghijklWXYZ");
            assert_eq!(spec_tail.start, 0);
            assert_eq!(spec_tail.total_size, 16);
            assert_eq!(spec_tail.validator.as_deref(), Some("e:\"v1\""));
        }

        // 2. Exact-suffix owner -> speculative follower:
        //    Exact fetches 4-byte footer; speculative follower receives compact footer + start=12.
        {
            let mut store = ScriptedTailStore::new();
            store.gate_suffix_call = Some(0);
            store.push_suffix(Ok(Some(cogzilla_io::RangeResponse {
                bytes: Bytes::from_static(b"abcdefghijklWXYZ"),
                total_size: Some(16),
                etag: Some("\"v1\"".to_string()),
                last_modified: None,
            })));
            let caches = Arc::new(ZarrCaches::new());
            let adapter = ByteStoreZarrAdapter::from_url(
                "https://example.com/cross-exact-owner",
                store.clone(),
                Arc::clone(&caches),
            )
            .unwrap();

            let owner_adapter = adapter.clone();
            let owner = tokio::spawn(async move {
                owner_adapter
                    .get_suffix_with_size_and_validator("c/0", 4)
                    .await
                    .unwrap()
                    .expect("exact owner footer")
            });
            store.entered.notified().await;

            let mut follower =
                std::pin::pin!(adapter.get_shard_index_tail("c/0", 4, 2, 4, 16));
            poll_once_pending(&mut follower).await;

            store.release.notify_one();
            let (exact_res, spec_res) = tokio::join!(owner, follower);
            let (exact_footer, exact_total, exact_val) = exact_res.unwrap();
            let spec_tail = spec_res.unwrap().expect("speculative follower tail");

            assert_eq!(store.counts(), (1, 0, 0), "single cold suffix GET for pair");
            assert_eq!(*store.requested_suffix_lens.lock().unwrap(), vec![4]);
            assert_eq!(exact_footer, b"WXYZ");
            assert_eq!(exact_total, 16);
            assert_eq!(exact_val.as_deref(), Some("e:\"v1\""));

            assert_eq!(spec_tail.raw, b"WXYZ");
            assert_eq!(spec_tail.start, 12);
            assert_eq!(spec_tail.total_size, 16);
            assert_eq!(spec_tail.validator.as_deref(), Some("e:\"v1\""));
        }
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn shard_tail_post_claim_renewal_publishes_owner_selected_width_1966() {
        use std::sync::atomic::Ordering;

        // Seed generation 0 with strong ETag + wide packed record, then renew under generation 1.
        // Speculative owner publishes wide tail to speculative follower; exact owner publishes compact.
        for speculative_owner in [true, false] {
            let mut store = ScriptedTailStore::new();
            store.push_suffix(Ok(Some(cogzilla_io::RangeResponse {
                bytes: Bytes::from_static(b"abcdefghijklWXYZ"),
                total_size: Some(16),
                etag: Some("\"v1\"".to_string()),
                last_modified: None,
            })));
            store.gate_unchanged_call = Some(0);
            store.push_unchanged(true);

            let caches = Arc::new(ZarrCaches::new());
            let base = ByteStoreZarrAdapter::from_url(
                "https://example.com/renew-width",
                store.clone(),
                Arc::clone(&caches),
            )
            .unwrap();
            let gen0 = base.with_cache_scope("root#mgen:0");
            let seeded = gen0
                .get_shard_index_tail("c/0", 4, 2, 4, 16)
                .await
                .unwrap()
                .expect("seeded tail");
            assert_eq!(seeded.raw, b"abcdefghijklWXYZ");
            assert_eq!(store.counts(), (1, 0, 0));

            // Next generation re-uses the same root scope so `renew_shard_index` finds gen0's
            // footer, and the strong ETag keeps the packed speculative record usable across
            // generations.
            let gen1 = base.with_cache_scope("root#mgen:1");

            let owner_adapter = gen1.clone();
            let owner = tokio::spawn(async move {
                if speculative_owner {
                    let t = owner_adapter
                        .get_shard_index_tail("c/0", 4, 2, 4, 16)
                        .await
                        .unwrap()
                        .unwrap();
                    (t.raw, t.start)
                } else {
                    let (raw, total, _) = owner_adapter
                        .get_suffix_with_size_and_validator("c/0", 4)
                        .await
                        .unwrap()
                        .unwrap();
                    let start = total.saturating_sub(raw.len() as u64);
                    (raw, start)
                }
            });
            store.entered.notified().await;

            let mut follower = std::pin::pin!(gen1.get_shard_index_tail("c/0", 4, 2, 4, 16));
            poll_once_pending(&mut follower).await;

            store.release.notify_one();
            let (owner_res, follower_res) = tokio::join!(owner, follower);
            let (owner_raw, owner_start) = owner_res.unwrap();
            let follower_tail = follower_res.unwrap().expect("follower tail");

            assert_eq!(store.unchanged_calls.load(Ordering::SeqCst), 1);
            assert_eq!(store.counts(), (1, 0, 0), "no cold fetch after renewal");
            if speculative_owner {
                assert_eq!(owner_raw, b"abcdefghijklWXYZ");
                assert_eq!(owner_start, 0);
                assert_eq!(follower_tail.raw, b"abcdefghijklWXYZ");
                assert_eq!(follower_tail.start, 0);
            } else {
                assert_eq!(owner_raw, b"WXYZ");
                assert_eq!(owner_start, 12);
                assert_eq!(follower_tail.raw, b"WXYZ");
                assert_eq!(follower_tail.start, 12);
            }
        }
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn shard_tail_three_distinct_wakeups_missing_error_and_owner_drop_1966() {
        // 1. Published Ok(None) (missing): suffix unsupported -> size Ok(None).
        for speculative_owner in [true, false] {
            let mut store = ScriptedTailStore::new();
            store.gate_suffix_call = Some(0);
            store.push_suffix(Ok(None));
            store.push_size(Ok(None));
            let caches = Arc::new(ZarrCaches::new());
            let adapter = ByteStoreZarrAdapter::from_url(
                "https://example.com/wakeup-missing",
                store.clone(),
                Arc::clone(&caches),
            )
            .unwrap();

            let owner_adapter = adapter.clone();
            let owner = tokio::spawn(async move {
                if speculative_owner {
                    owner_adapter
                        .get_shard_index_tail("c/0", 4, 2, 4, 16)
                        .await
                        .unwrap()
                        .is_none()
                } else {
                    owner_adapter
                        .get_suffix_with_size_and_validator("c/0", 4)
                        .await
                        .unwrap()
                        .is_none()
                }
            });
            store.entered.notified().await;

            if speculative_owner {
                let mut follower =
                    std::pin::pin!(adapter.get_suffix_with_size_and_validator("c/0", 4));
                poll_once_pending(&mut follower).await;
                store.release.notify_one();
                let (o, f) = tokio::join!(owner, follower);
                assert!(o.unwrap());
                assert!(f.unwrap().is_none());
            } else {
                let mut follower =
                    std::pin::pin!(adapter.get_shard_index_tail("c/0", 4, 2, 4, 16));
                poll_once_pending(&mut follower).await;
                store.release.notify_one();
                let (o, f) = tokio::join!(owner, follower);
                assert!(o.unwrap());
                assert!(f.unwrap().is_none());
            }
            assert_eq!(store.counts(), (1, 1, 0), "no retry on published Ok(None)");
        }

        // 1b. Direct 404 on suffix -> both callers get Ok(None) with counts (1, 0, 0).
        for speculative_owner in [true, false] {
            let mut store = ScriptedTailStore::new();
            store.gate_suffix_call = Some(0);
            store.push_suffix(Err(IoError::HttpStatus {
                url: "https://example.com/wakeup-404/c/0".to_string(),
                status: 404,
            }));
            let caches = Arc::new(ZarrCaches::new());
            let adapter = ByteStoreZarrAdapter::from_url(
                "https://example.com/wakeup-404",
                store.clone(),
                Arc::clone(&caches),
            )
            .unwrap();

            let owner_adapter = adapter.clone();
            let owner = tokio::spawn(async move {
                if speculative_owner {
                    owner_adapter
                        .get_shard_index_tail("c/0", 4, 2, 4, 16)
                        .await
                        .unwrap()
                        .is_none()
                } else {
                    owner_adapter
                        .get_suffix_with_size_and_validator("c/0", 4)
                        .await
                        .unwrap()
                        .is_none()
                }
            });
            store.entered.notified().await;

            if speculative_owner {
                let mut follower =
                    std::pin::pin!(adapter.get_suffix_with_size_and_validator("c/0", 4));
                poll_once_pending(&mut follower).await;
                store.release.notify_one();
                let (o, f) = tokio::join!(owner, follower);
                assert!(o.unwrap());
                assert!(f.unwrap().is_none());
            } else {
                let mut follower =
                    std::pin::pin!(adapter.get_shard_index_tail("c/0", 4, 2, 4, 16));
                poll_once_pending(&mut follower).await;
                store.release.notify_one();
                let (o, f) = tokio::join!(owner, follower);
                assert!(o.unwrap());
                assert!(f.unwrap().is_none());
            }
            assert_eq!(store.counts(), (1, 0, 0), "single suffix 404 for pair");
        }

        // 2. Published upstream error (HTTP 504) reaches both callers with counts (1, 0, 0).
        for speculative_owner in [true, false] {
            let mut store = ScriptedTailStore::new();
            store.gate_suffix_call = Some(0);
            store.push_suffix(Err(IoError::HttpStatus {
                url: "https://example.com/wakeup-err/c/0".to_string(),
                status: 504,
            }));
            let caches = Arc::new(ZarrCaches::new());
            let adapter = ByteStoreZarrAdapter::from_url(
                "https://example.com/wakeup-err",
                store.clone(),
                Arc::clone(&caches),
            )
            .unwrap();

            let owner_adapter = adapter.clone();
            let owner = tokio::spawn(async move {
                if speculative_owner {
                    owner_adapter
                        .get_shard_index_tail("c/0", 4, 2, 4, 16)
                        .await
                        .unwrap_err()
                } else {
                    owner_adapter
                        .get_suffix_with_size_and_validator("c/0", 4)
                        .await
                        .unwrap_err()
                }
            });
            store.entered.notified().await;

            if speculative_owner {
                let mut follower =
                    std::pin::pin!(adapter.get_suffix_with_size_and_validator("c/0", 4));
                poll_once_pending(&mut follower).await;
                store.release.notify_one();
                let (o_err, f_err) = tokio::join!(owner, follower);
                assert!(matches!(o_err.unwrap(), ZarrError::UpstreamTimeout { .. }));
                assert!(matches!(f_err.unwrap_err(), ZarrError::UpstreamTimeout { .. }));
            } else {
                let mut follower =
                    std::pin::pin!(adapter.get_shard_index_tail("c/0", 4, 2, 4, 16));
                poll_once_pending(&mut follower).await;
                store.release.notify_one();
                let (o_err, f_err) = tokio::join!(owner, follower);
                assert!(matches!(o_err.unwrap(), ZarrError::UpstreamTimeout { .. }));
                assert!(matches!(f_err.unwrap_err(), ZarrError::UpstreamTimeout { .. }));
            }
            assert_eq!(store.counts(), (1, 0, 0), "single suffix GET on shared error");
        }

        // 3. Dropping/cancelling owner before publication lets follower win new election.
        for speculative_owner in [true, false] {
            let mut store = ScriptedTailStore::new();
            store.gate_suffix_call = Some(0);
            store.push_suffix(Ok(Some(cogzilla_io::RangeResponse {
                bytes: Bytes::from_static(b"CANCELLED_OWNER!"),
                total_size: Some(16),
                etag: Some("\"v0\"".to_string()),
                last_modified: None,
            })));
            store.push_suffix(Ok(Some(cogzilla_io::RangeResponse {
                bytes: Bytes::from_static(b"abcdefghijklWXYZ"),
                total_size: Some(16),
                etag: Some("\"v1\"".to_string()),
                last_modified: None,
            })));
            let caches = Arc::new(ZarrCaches::new());
            let adapter = ByteStoreZarrAdapter::from_url(
                "https://example.com/wakeup-drop",
                store.clone(),
                Arc::clone(&caches),
            )
            .unwrap();

            let owner_adapter = adapter.clone();
            let owner = tokio::spawn(async move {
                if speculative_owner {
                    let _ = owner_adapter.get_shard_index_tail("c/0", 4, 2, 4, 16).await;
                } else {
                    let _ = owner_adapter
                        .get_suffix_with_size_and_validator("c/0", 4)
                        .await;
                }
            });
            store.entered.notified().await;

            if speculative_owner {
                let mut follower =
                    std::pin::pin!(adapter.get_suffix_with_size_and_validator("c/0", 4));
                poll_once_pending(&mut follower).await;
                owner.abort();
                let _ = owner.await;
                let (footer, total, val) = follower.await.unwrap().expect("follower wins election");
                assert_eq!(footer, b"WXYZ");
                assert_eq!(total, 16);
                assert_eq!(val.as_deref(), Some("e:\"v1\""));
            } else {
                let mut follower =
                    std::pin::pin!(adapter.get_shard_index_tail("c/0", 4, 2, 4, 16));
                poll_once_pending(&mut follower).await;
                owner.abort();
                let _ = owner.await;
                let tail = follower.await.unwrap().expect("follower wins election");
                assert_eq!(tail.raw, b"abcdefghijklWXYZ");
                assert_eq!(tail.start, 0);
                assert_eq!(tail.total_size, 16);
                assert_eq!(tail.validator.as_deref(), Some("e:\"v1\""));
            }
            assert_eq!(
                store.counts(),
                (2, 0, 0),
                "1 aborted owner GET + 1 re-elected follower GET"
            );
        }
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn shard_tail_separate_clear_epoch_fences_size_footer_and_payload_1966() {
        // 1. Only `remote_chunks.clear()` during cold I/O:
        //    Index flight stays fresh (compact footer lands), while stale size, hint, and packed
        //    payload writes are rejected by `size_epoch` / `remote_epoch`.
        {
            let mut store = ScriptedTailStore::new();
            store.gate_suffix_call = Some(0);
            store.push_suffix(Ok(Some(cogzilla_io::RangeResponse {
                bytes: Bytes::from_static(b"AAAA_PAYLOAD_IDX"),
                total_size: Some(16),
                etag: Some("\"rev-A\"".to_string()),
                last_modified: None,
            })));
            let caches = Arc::new(ZarrCaches::new());
            let adapter = ByteStoreZarrAdapter::from_url(
                "https://example.com/fence-remote-only",
                store.clone(),
                Arc::clone(&caches),
            )
            .unwrap();

            let owner_adapter = adapter.clone();
            let task = tokio::spawn(async move {
                owner_adapter
                    .get_shard_index_tail("c/0", 4, 2, 4, 16)
                    .await
                    .unwrap()
                    .expect("tail")
            });
            store.entered.notified().await;

            caches.remote_chunks.clear();
            store.release.notify_one();
            let tail = task.await.unwrap();
            assert_eq!(tail.raw, b"AAAA_PAYLOAD_IDX");

            let uri = "https://example.com/fence-remote-only/c/0";
            let size_key = scoped_cache_key(uri, None);
            let hint_key =
                scoped_cache_key("https://example.com/fence-remote-only/#shard_size_hint", None);
            let whole_key = scoped_whole_shard_cache_key(uri, None, Some("e:\"rev-A\""));
            let index_key: Arc<str> = Arc::from(scoped_suffix_cache_key(uri, None, 4));

            assert!(
                caches.remote_chunks.cached_size(&size_key).is_none(),
                "stale size write must be fenced by size_epoch"
            );
            assert!(
                caches.remote_chunks.cached_size(&hint_key).is_none(),
                "stale sibling size hint must be fenced by size_epoch"
            );
            assert!(
                caches.remote_chunks.get(&whole_key).is_none(),
                "stale speculative payload must be fenced by remote_epoch"
            );
            assert!(
                caches.shard_indexes.get_confirmed(&index_key, 0).is_some(),
                "compact footer write remains fresh when only remote_chunks was cleared"
            );
        }

        // 2. Only `shard_indexes.clear()` during cold I/O:
        //    Compact footer write is rejected; speculative also suppresses size/hint/payload.
        {
            let mut store = ScriptedTailStore::new();
            store.gate_suffix_call = Some(0);
            store.push_suffix(Ok(Some(cogzilla_io::RangeResponse {
                bytes: Bytes::from_static(b"AAAA_PAYLOAD_IDX"),
                total_size: Some(16),
                etag: Some("\"rev-A\"".to_string()),
                last_modified: None,
            })));
            let caches = Arc::new(ZarrCaches::new());
            let adapter = ByteStoreZarrAdapter::from_url(
                "https://example.com/fence-index-only",
                store.clone(),
                Arc::clone(&caches),
            )
            .unwrap();

            let owner_adapter = adapter.clone();
            let task = tokio::spawn(async move {
                owner_adapter
                    .get_shard_index_tail("c/0", 4, 2, 4, 16)
                    .await
                    .unwrap()
                    .expect("tail")
            });
            store.entered.notified().await;

            caches.shard_indexes.clear();
            store.release.notify_one();
            let tail = task.await.unwrap();
            assert_eq!(tail.raw, b"AAAA_PAYLOAD_IDX");

            let uri = "https://example.com/fence-index-only/c/0";
            let size_key = scoped_cache_key(uri, None);
            let whole_key = scoped_whole_shard_cache_key(uri, None, Some("e:\"rev-A\""));
            let index_key: Arc<str> = Arc::from(scoped_suffix_cache_key(uri, None, 4));

            assert!(
                caches.shard_indexes.get_confirmed(&index_key, 0).is_none(),
                "compact footer write must be fenced by shard_indexes clear"
            );
            assert!(
                caches.remote_chunks.cached_size(&size_key).is_none(),
                "speculative path suppresses size write when flight is stale"
            );
            assert!(
                caches.remote_chunks.get(&whole_key).is_none(),
                "speculative path suppresses payload write when flight is stale"
            );
        }

        // 3. `caches.clear()` during TTL renewal (`zarr_is_unchanged`):
        //    Detached exact reader A pauses in renewal while `caches.clear()` runs, resumes
        //    (`false`), misses `get_confirmed`, and pauses in cold suffix GET. Replacement B then
        //    caches a 20-byte revision, and A finishes last with a stale 16-byte response.
        //    Neither cached size nor footer may revert to 16.
        {
            let mut store = ScriptedTailStore::new();
            store.push_suffix(Ok(Some(cogzilla_io::RangeResponse {
                bytes: Bytes::from_static(b"SEED_PAYLOAD_000"),
                total_size: Some(16),
                etag: Some("\"rev-0\"".to_string()),
                last_modified: None,
            })));
            store.gate_unchanged_call = Some(0);
            store.gate_suffix_call = Some(1);
            store.push_unchanged(false);
            // Detached A enters suffix call 1 (stale 16B), then replacement B runs suffix call 2 (20B).
            store.push_suffix(Ok(Some(cogzilla_io::RangeResponse {
                bytes: Bytes::from_static(b"AAAA_STALE_16B!!"),
                total_size: Some(16),
                etag: Some("\"rev-A\"".to_string()),
                last_modified: None,
            })));
            store.push_suffix(Ok(Some(cogzilla_io::RangeResponse {
                bytes: Bytes::from_static(b"BBBB_TWENTY_BYTE_REV"),
                total_size: Some(20),
                etag: Some("\"rev-B\"".to_string()),
                last_modified: None,
            })));

            let caches = Arc::new(ZarrCaches::new());
            let base = ByteStoreZarrAdapter::from_url(
                "https://example.com/fence-renewal-clear",
                store.clone(),
                Arc::clone(&caches),
            )
            .unwrap();
            let gen0 = base.with_cache_scope("root#mgen:0");
            let _ = gen0
                .get_suffix_with_size_and_validator("c/0", 4)
                .await
                .unwrap()
                .expect("seeded");

            let gen1 = base.with_cache_scope("root#mgen:1");
            let a_adapter = gen1.clone();
            let task_a = tokio::spawn(async move {
                a_adapter
                    .get_suffix_with_size_and_validator("c/0", 4)
                    .await
                    .unwrap()
                    .expect("detached A")
            });
            store.entered.notified().await;

            // Clear while A is paused in renewal, then let A proceed into its cold suffix GET.
            caches.clear();
            store.release.notify_one();
            store.entered.notified().await;

            // Now run replacement B to completion while A is paused in its cold suffix GET.
            let (b_footer, b_total, b_val) = gen1
                .get_suffix_with_size_and_validator("c/0", 4)
                .await
                .unwrap()
                .expect("replacement B");
            assert_eq!(b_footer, b"_REV");
            assert_eq!(b_total, 20);
            assert_eq!(b_val.as_deref(), Some("e:\"rev-B\""));

            // Release detached A so it completes last with the stale 16-byte response.
            store.release.notify_one();
            let (a_footer, a_total, _) = task_a.await.unwrap();
            assert_eq!(a_footer, b"6B!!");
            assert_eq!(a_total, 16);

            let uri = "https://example.com/fence-renewal-clear/c/0";
            let size_key = scoped_cache_key(uri, Some("root#mgen:1"));
            let index_key: Arc<str> = Arc::from(scoped_suffix_cache_key(uri, Some("root"), 4));
            assert_eq!(
                caches.remote_chunks.cached_size(&size_key),
                Some(20),
                "detached exact reader must not overwrite post-clear cached size"
            );
            let (cached_footer, cached_total, cached_val) = caches
                .shard_indexes
                .get_confirmed(&index_key, 1)
                .expect("B footer remains cached");
            assert_eq!(cached_footer.as_ref(), b"_REV");
            assert_eq!(cached_total, 20);
            assert_eq!(cached_val.as_deref(), Some("e:\"rev-B\""));
        }

        // 4. Exact owner under `shard_indexes.clear()` only:
        //    Compact footer is fenced, while object size still records under its independent
        //    `size_epoch`.
        {
            let mut store = ScriptedTailStore::new();
            store.gate_suffix_call = Some(0);
            store.push_suffix(Ok(Some(cogzilla_io::RangeResponse {
                bytes: Bytes::from_static(b"EXACT_20_BYTE_OBJECT"),
                total_size: Some(20),
                etag: Some("\"rev-E\"".to_string()),
                last_modified: None,
            })));
            let caches = Arc::new(ZarrCaches::new());
            let adapter = ByteStoreZarrAdapter::from_url(
                "https://example.com/fence-exact-index-only",
                store.clone(),
                Arc::clone(&caches),
            )
            .unwrap();

            let owner_adapter = adapter.clone();
            let task = tokio::spawn(async move {
                owner_adapter
                    .get_suffix_with_size_and_validator("c/0", 4)
                    .await
                    .unwrap()
                    .expect("exact footer")
            });
            store.entered.notified().await;

            caches.shard_indexes.clear();
            store.release.notify_one();
            let (footer, total, _) = task.await.unwrap();
            assert_eq!(footer, b"JECT");
            assert_eq!(total, 20);

            let uri = "https://example.com/fence-exact-index-only/c/0";
            let size_key = scoped_cache_key(uri, None);
            let index_key: Arc<str> = Arc::from(scoped_suffix_cache_key(uri, None, 4));
            assert!(
                caches.shard_indexes.get_confirmed(&index_key, 0).is_none(),
                "compact footer write must be fenced by shard_indexes.clear()"
            );
            assert_eq!(
                caches.remote_chunks.cached_size(&size_key),
                Some(20),
                "exact path records size under independent size_epoch"
            );
        }

        // 5. Speculative owner paused in renewal with `remote_chunks.clear()` only:
        //    Compact footer lands (index flight still fresh), while size, hint, and speculative
        //    payload are fenced by the pre-renewal remote/size epochs.
        {
            let mut store = ScriptedTailStore::new();
            store.push_suffix(Ok(Some(cogzilla_io::RangeResponse {
                bytes: Bytes::from_static(b"SEED_PAYLOAD_000"),
                total_size: Some(16),
                etag: Some("\"rev-0\"".to_string()),
                last_modified: None,
            })));
            store.gate_unchanged_call = Some(0);
            store.push_unchanged(false);
            store.push_suffix(Ok(Some(cogzilla_io::RangeResponse {
                bytes: Bytes::from_static(b"SPEC_AFTER_RENEW"),
                total_size: Some(16),
                etag: Some("\"rev-1\"".to_string()),
                last_modified: None,
            })));
            let caches = Arc::new(ZarrCaches::new());
            let base = ByteStoreZarrAdapter::from_url(
                "https://example.com/fence-spec-renewal-remote",
                store.clone(),
                Arc::clone(&caches),
            )
            .unwrap();
            let gen0 = base.with_cache_scope("root#mgen:0");
            let _ = gen0
                .get_shard_index_tail("c/0", 4, 2, 4, 16)
                .await
                .unwrap()
                .expect("seeded");

            let gen1 = base.with_cache_scope("root#mgen:1");
            let owner_adapter = gen1.clone();
            let task = tokio::spawn(async move {
                owner_adapter
                    .get_shard_index_tail("c/0", 4, 2, 4, 16)
                    .await
                    .unwrap()
                    .expect("spec tail")
            });
            store.entered.notified().await;

            caches.remote_chunks.clear();
            store.release.notify_one();
            let tail = task.await.unwrap();
            assert_eq!(tail.raw, b"SPEC_AFTER_RENEW");

            let uri = "https://example.com/fence-spec-renewal-remote/c/0";
            let size_key = scoped_cache_key(uri, Some("root#mgen:1"));
            let whole_key = scoped_whole_shard_cache_key(uri, Some("root#mgen:1"), Some("e:\"rev-1\""));
            let index_key: Arc<str> = Arc::from(scoped_suffix_cache_key(uri, Some("root"), 4));
            assert!(
                caches.shard_indexes.get_confirmed(&index_key, 1).is_some(),
                "compact footer lands when only remote_chunks was cleared during renewal"
            );
            assert!(
                caches.remote_chunks.cached_size(&size_key).is_none(),
                "pre-renewal size_epoch fences stale size write"
            );
            assert!(
                caches.remote_chunks.get(&whole_key).is_none(),
                "pre-renewal remote_epoch fences stale speculative payload write"
            );
        }
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn shard_tail_bounded_size_plus_range_retry_both_callers_1966() {
        // Test both exact and speculative callers on:
        // (a) length-only mismatch -> retry succeeds with absent range total_size
        // (b) persistent mismatch -> ZarrError::SourceChanged and caches remain empty
        for speculative in [false, true] {
            // (a) Length mismatch then success with `total_size: None`.
            {
                let store = ScriptedTailStore::new();
                store.push_suffix(Ok(None));
                store.push_size(Ok(Some(16)));
                store.push_range(Ok(cogzilla_io::RangeResponse {
                    bytes: Bytes::from_static(b"SHORT"), // 5 != 4 expected
                    total_size: Some(16),
                    etag: Some("\"v1\"".to_string()),
                    last_modified: None,
                }));
                store.push_size(Ok(Some(20)));
                store.push_range(Ok(cogzilla_io::RangeResponse {
                    bytes: Bytes::from_static(b"OK20"),
                    total_size: None,
                    etag: Some("\"v2\"".to_string()),
                    last_modified: None,
                }));
                let caches = Arc::new(ZarrCaches::new());
                let adapter = ByteStoreZarrAdapter::from_url(
                    "https://example.com/retry-len-ok",
                    store.clone(),
                    Arc::clone(&caches),
                )
                .unwrap();

                if speculative {
                    let tail = adapter
                        .get_shard_index_tail("c/0", 4, 2, 4, 20)
                        .await
                        .unwrap()
                        .expect("tail");
                    assert_eq!(tail.raw, b"OK20");
                    assert_eq!(tail.start, 16);
                    assert_eq!(tail.total_size, 20);
                    assert_eq!(tail.validator.as_deref(), Some("e:\"v2\""));
                } else {
                    let (footer, total, val) = adapter
                        .get_suffix_with_size_and_validator("c/0", 4)
                        .await
                        .unwrap()
                        .expect("footer");
                    assert_eq!(footer, b"OK20");
                    assert_eq!(total, 20);
                    assert_eq!(val.as_deref(), Some("e:\"v2\""));
                }
                assert_eq!(store.counts(), (1, 2, 2));
                assert_eq!(
                    *store.requested_ranges.lock().unwrap(),
                    vec![(12, 16), (16, 20)]
                );
            }

            // (b) Persistent mismatch -> SourceChanged, caches stay empty.
            {
                let store = ScriptedTailStore::new();
                store.push_suffix(Ok(None));
                store.push_size(Ok(Some(16)));
                store.push_range(Ok(cogzilla_io::RangeResponse {
                    bytes: Bytes::from_static(b"BAD1"),
                    total_size: Some(20),
                    etag: Some("\"v1\"".to_string()),
                    last_modified: None,
                }));
                store.push_size(Ok(Some(20)));
                store.push_range(Ok(cogzilla_io::RangeResponse {
                    bytes: Bytes::from_static(b"BAD2"),
                    total_size: Some(24),
                    etag: Some("\"v2\"".to_string()),
                    last_modified: None,
                }));
                let caches = Arc::new(ZarrCaches::new());
                let adapter = ByteStoreZarrAdapter::from_url(
                    "https://example.com/retry-persistent",
                    store.clone(),
                    Arc::clone(&caches),
                )
                .unwrap();

                let err = if speculative {
                    adapter
                        .get_shard_index_tail("c/0", 4, 2, 4, 20)
                        .await
                        .unwrap_err()
                } else {
                    adapter
                        .get_suffix_with_size_and_validator("c/0", 4)
                        .await
                        .unwrap_err()
                };
                assert!(matches!(err, ZarrError::SourceChanged { .. }));
                assert_eq!(store.counts(), (1, 2, 2));

                let uri = "https://example.com/retry-persistent/c/0";
                let size_key = scoped_cache_key(uri, None);
                let index_key: Arc<str> = Arc::from(scoped_suffix_cache_key(uri, None, 4));
                assert!(caches.remote_chunks.cached_size(&size_key).is_none());
                assert!(caches.shard_indexes.get_confirmed(&index_key, 0).is_none());
            }
        }
    }
}
