//! Unified [`ByteStoreZarrAdapter<S>`] bridging any [`cogzilla_io::ByteStore`] (plus native
//! `FsStore` local fast path and layered Kerchunk/Icechunk virtual stores) into
//! [`cogzilla_zarr::ZarrStore`] on both native and `wasm32` targets.

use std::future::Future;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use bytes::Bytes;
use cogzilla_io::{ByteStore, IoError, MaybeSend, MemoryByteStore, TileByteReq};
use cogzilla_zarr::hierarchy::BoxFuture;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_zarr::FsStore;
use cogzilla_zarr::{
    IcechunkRef, IcechunkStore, ZarrError, ZarrHierarchy, ZarrStore,
};

use crate::error::TilerError;
use crate::zarr::cache::{CachedZarrStore, Timestamp, ZarrCaches, ZarrGeoCache};

/// Optional Zarr-oriented storage hooks extending [`ByteStore`].
///
/// Generic stores (`MemoryByteStore`, `FetchByteStore`, `CogSource`) inherit the default
/// `ByteStore`-backed implementations; [`cogzilla_io::CogStore`] overrides them to preserve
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

    /// Fetch multiple `(offset, length)` ranges from `uri` in caller order.
    fn zarr_fetch_ranges(
        &self,
        uri: &str,
        ranges: &[(u64, u64)],
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        let reqs: Vec<TileByteReq> = ranges
            .iter()
            .enumerate()
            .map(|(slot, &(offset, len))| TileByteReq {
                slot,
                offset,
                len: u32::try_from(len).unwrap_or(u32::MAX),
            })
            .collect();
        async move { store.get_ranges(&uri_owned, &reqs, 16).await }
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

    /// Fetch `[start..end)` from `uri`.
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
    },
    Virtual(Arc<dyn ZarrStore>),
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
            } => Self::ByteStore {
                base_uri: base_uri.clone(),
                store: store.clone(),
                caches: Arc::clone(caches),
                is_remote: *is_remote,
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
    match err.root() {
        IoError::HttpStatus { status: 404, .. } => Ok(None),
        IoError::HttpStatus {
            status: status @ (401 | 403),
            ..
        } => Err(ZarrError::UpstreamRefused {
            key,
            status: *status,
        }),
        IoError::Forbidden(_) => Err(ZarrError::UpstreamRefused { key, status: 403 }),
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
        IoError::Fs(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        other => Err(ZarrError::UpstreamError {
            key,
            detail: other.to_string(),
        }),
    }
}

/// Map a [`ZarrError`] into [`TilerError`].
pub fn zarr_err_to_tiler_err(err: ZarrError) -> TilerError {
    match err {
        ZarrError::NotFound { key } | ZarrError::GroupNotFound { path: key } => {
            TilerError::NotFound(key)
        }
        ZarrError::VariableNotFound { .. } => TilerError::NotFound(err.to_string()),
        ZarrError::UpstreamRefused { key, status } => {
            TilerError::BadRequest(format!("upstream refused ({status}) for {key}"))
        }
        ZarrError::CapExceeded {
            kind,
            computed,
            cap,
        } => TilerError::PayloadTooLarge(format!("Zarr cap exceeded ({kind}: {computed} > {cap})")),
        ZarrError::ChunkTooLarge {
            chunk_key,
            bytes,
            cap,
        } => TilerError::PayloadTooLarge(format!(
            "Zarr chunk '{chunk_key}' too large ({bytes} > {cap})"
        )),
        ZarrError::UpstreamTimeout { key, detail } => {
            TilerError::RequestTimeout(format!("Zarr upstream timeout for '{key}': {detail}"))
        }
        ZarrError::UpstreamError { key, detail } => {
            TilerError::BadGateway(format!("Zarr upstream error for '{key}': {detail}"))
        }
        other => TilerError::BadRequest(other.to_string()),
    }
}

async fn store_get_ranges<S: ZarrByteStore>(
    store: &S,
    caches: &ZarrCaches,
    uri: &str,
    ranges: &[(u64, u64)],
) -> Result<Vec<Option<Vec<u8>>>, ZarrError> {
    if ranges.is_empty() {
        return Ok(Vec::new());
    }
    let mut out: Vec<Option<Vec<u8>>> = vec![None; ranges.len()];
    let mut misses: Vec<(usize, u64, u64)> = Vec::new();
    for (idx, &(start, len)) in ranges.iter().enumerate() {
        if len == 0 {
            out[idx] = Some(Vec::new());
            continue;
        }
        let end = start.checked_add(len).ok_or_else(|| ZarrError::Codec {
            codec: "byte_range".into(),
            chunk_key: uri.to_string(),
            detail: format!("byte range {start}+{len} overflows u64"),
        })?;
        let cache_key = format!("{uri}#r:{start}-{end}");
        if let Some(hit) = caches.remote_chunks.get(&cache_key) {
            out[idx] = Some(hit.to_vec());
        } else {
            misses.push((idx, start, len));
        }
    }
    if !misses.is_empty() {
        let reqs: Vec<(u64, u64)> = misses.iter().map(|&(_, s, l)| (s, l)).collect();
        match store.zarr_fetch_ranges(uri, &reqs).await {
            Ok(fetched) => {
                for ((idx, start, len), data) in misses.into_iter().zip(fetched) {
                    let end = start + len;
                    let cache_key = format!("{uri}#r:{start}-{end}");
                    caches
                        .remote_chunks
                        .put(Arc::from(cache_key), data.clone());
                    out[idx] = Some(data.to_vec());
                }
            }
            Err(err) => match map_io_err::<Vec<u8>>(uri.to_string(), err) {
                Ok(None) => return Ok(vec![None; ranges.len()]),
                Err(e) => return Err(e),
                Ok(Some(_)) => unreachable!(),
            },
        }
    }
    Ok(out)
}

async fn store_get_object<S: ZarrByteStore>(
    store: &S,
    caches: &ZarrCaches,
    uri: &str,
    max_bytes: usize,
) -> Result<Option<Vec<u8>>, ZarrError> {
    caches
        .remote_chunks
        .get_or_fetch(uri, || async {
            match store.get_bytes_capped(uri, max_bytes).await {
                Ok(bytes) => Ok(Some(bytes)),
                Err(err) => map_io_err(uri.to_string(), err),
            }
        })
        .await
}

impl<S: ZarrByteStore> ByteStoreZarrAdapter<S> {
    /// Construct a [`ByteStoreZarrAdapter`] from a store URL/path, `ByteStore`, and [`ZarrCaches`].
    ///
    /// Enforces `COGZILLA_ALLOWED_URL_PREFIXES` via [`cogzilla_io::check_uri_allowed`] on native
    /// targets, routes local filesystem paths through [`FsStore`] when `store.zarr_is_local_fs()`
    /// is true, and routes all other URIs (`http://`, `s3://`, `gs://`, `az://`, `mem://`, etc.)
    /// through `ByteStore`.
    pub fn from_url(raw_url: &str, store: S, caches: Arc<ZarrCaches>) -> Result<Self, ZarrError> {
        let trimmed = raw_url.trim();
        if trimmed.is_empty() {
            return Err(ZarrError::InvalidSelection {
                detail: "missing required query parameter 'url'".into(),
            });
        }
        if cogzilla_io::check_uri_allowed(trimmed).is_err() {
            return Err(ZarrError::UpstreamRefused {
                key: trimmed.to_string(),
                status: 403,
            });
        }
        if is_remote_zarr_uri(trimmed) {
            return Ok(Self::ByteStore {
                base_uri: trimmed.trim_end_matches('/').to_string(),
                store,
                caches,
                is_remote: true,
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
                Err(()) => {
                    return Err(ZarrError::InvalidSelection {
                        detail: format!("invalid file:// URI {trimmed:?}"),
                    });
                }
            };
            let p = PathBuf::from(local_path);
            if !p.exists() {
                return Err(ZarrError::NotFound {
                    key: trimmed.to_string(),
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
        })
    }
}

impl<S: ZarrByteStore> ZarrStore for ByteStoreZarrAdapter<S> {
    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.get(key),
            Self::ByteStore {
                base_uri,
                store,
                caches,
                ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let store = store.clone();
                let caches = Arc::clone(caches);
                let key_owned = key.to_string();
                Box::pin(async move {
                    caches
                        .remote_chunks
                        .get_or_fetch(&uri, || async {
                            match store
                                .get_bytes_capped(&uri, cogzilla_zarr::MAX_DECODED_CHUNK_BYTES)
                                .await
                            {
                                Ok(bytes) => Ok(Some(bytes)),
                                Err(err) => map_io_err(key_owned, err),
                            }
                        })
                        .await
                })
            }
            Self::Virtual(vs) => vs.get(key),
        }
    }

    fn get_range<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.get_range(key, start, end),
            Self::ByteStore {
                base_uri,
                store,
                caches,
                ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let store = store.clone();
                let caches = Arc::clone(caches);
                let key_owned = key.to_string();
                Box::pin(async move {
                    if start >= end {
                        return Ok(Some(Vec::new()));
                    }
                    let cache_key = format!("{uri}#r:{start}-{end}");
                    caches
                        .remote_chunks
                        .get_or_fetch(&cache_key, || async {
                            match store.zarr_fetch_range(&uri, start, end).await {
                                Ok(bytes) => Ok(Some(bytes)),
                                Err(err) => map_io_err(key_owned, err),
                            }
                        })
                        .await
                })
            }
            Self::Virtual(vs) => vs.get_range(key, start, end),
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
                ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let store = store.clone();
                let caches = Arc::clone(caches);
                let key_owned = key.to_string();
                Box::pin(async move {
                    caches
                        .remote_chunks
                        .get_or_fetch_size(&uri, || async {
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
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.get_suffix_with_size(key, suffix_bytes),
            Self::ByteStore {
                base_uri,
                store,
                caches,
                ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let store = store.clone();
                let caches = Arc::clone(caches);
                let key_owned = key.to_string();
                Box::pin(async move {
                    let cache_key = format!("{uri}#suffix:{suffix_bytes}");
                    caches
                        .shard_indexes
                        .get_or_fetch(&cache_key, || async {
                            match store.zarr_fetch_suffix_with_size(&uri, suffix_bytes).await {
                                Ok(Some((bytes, total_size))) => {
                                    caches.remote_chunks.record_size(&uri, Some(total_size));
                                    return Ok(Some((bytes, total_size)));
                                }
                                Ok(None) => {}
                                Err(err) => return map_io_err(key_owned.clone(), err),
                            }
                            let Some(total_size) = caches
                                .remote_chunks
                                .get_or_fetch_size(&uri, || async {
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
                            match store.zarr_fetch_range(&uri, start, total_size).await {
                                Ok(bytes) => Ok(Some((bytes, total_size))),
                                Err(err) => map_io_err(key_owned, err),
                            }
                        })
                        .await
                })
            }
            Self::Virtual(vs) => vs.get_suffix_with_size(key, suffix_bytes),
        }
    }

    fn get_ranges_for_key<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { fs, .. } => fs.get_ranges_for_key(key, ranges),
            Self::ByteStore {
                base_uri,
                store,
                caches,
                ..
            } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let store = store.clone();
                let caches = Arc::clone(caches);
                Box::pin(async move { store_get_ranges(&store, &caches, &uri, ranges).await })
            }
            Self::Virtual(vs) => vs.get_ranges_for_key(key, ranges),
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
                        Err(e) => map_io_err(uri_prefix, e),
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
            return Err(ZarrError::UpstreamRefused {
                key: uri.to_string(),
                status: 403,
            });
        }
        if cogzilla_io::check_uri_allowed(uri).is_err() {
            return Err(ZarrError::UpstreamRefused {
                key: uri.to_string(),
                status: 403,
            });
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
                        store_get_ranges(&store, &caches, uri, ranges).await
                    } else {
                        fs.get_external_ranges(uri, ranges).await
                    }
                })
            }
            Self::ByteStore { store, caches, .. } => {
                let store = store.clone();
                let caches = Arc::clone(caches);
                Box::pin(async move {
                    self.check_external_uri(uri)?;
                    store_get_ranges(&store, &caches, uri, ranges).await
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
                        store_get_object(&store, &caches, uri, max_bytes).await
                    } else {
                        fs.get_external_object(uri, max_bytes).await
                    }
                })
            }
            Self::ByteStore { store, caches, .. } => {
                let store = store.clone();
                let caches = Arc::clone(caches);
                Box::pin(async move {
                    self.check_external_uri(uri)?;
                    store_get_object(&store, &caches, uri, max_bytes).await
                })
            }
            Self::Virtual(vs) => vs.get_external_object(uri, max_bytes),
        }
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn local_file_validator(path: &std::path::Path) -> String {
    match std::fs::metadata(path) {
        Ok(m) => {
            let ns = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            format!("fs:file:{ns}:{}", m.len())
        }
        Err(_) => "fs:none".to_string(),
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn local_store_validator(root: &std::path::Path) -> String {
    for rel in ["zarr.json", ".zmetadata", ".zgroup", ".zarray"] {
        if let Ok(m) = std::fs::metadata(root.join(rel)) {
            let ns = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            return format!("fs:{rel}:{ns}:{}", m.len());
        }
    }
    "fs:none".to_string()
}

async fn maybe_upgrade_kerchunk_parquet<S: ZarrByteStore>(
    store: &ByteStoreZarrAdapter<S>,
    manifest_uri: &str,
    hierarchy: Arc<ZarrHierarchy>,
) -> Result<(Arc<ZarrHierarchy>, Option<Arc<dyn ZarrStore>>), ZarrError> {
    if hierarchy.open_mode == cogzilla_zarr::OpenMode::V2Consolidated
        && let Some(zmeta_bytes) = store.get(".zmetadata").await?
        && cogzilla_zarr::is_kerchunk_parquet_store(manifest_uri, &zmeta_bytes)
    {
        let pstore = cogzilla_zarr::ParquetRefStore::from_zmetadata_bytes(
            store.clone(),
            manifest_uri,
            &zmeta_bytes,
        )?;
        let h = Arc::new(pstore.hierarchy().clone());
        let vs: Arc<dyn ZarrStore> = Arc::new(pstore);
        return Ok((h, Some(vs)));
    }
    Ok((hierarchy, None))
}

async fn open_byte_store_hierarchy<S: ZarrByteStore>(
    adapter: &ByteStoreZarrAdapter<S>,
    base_uri: &str,
    store: &S,
) -> Result<(Arc<ZarrHierarchy>, Option<Arc<dyn ZarrStore>>), ZarrError> {
    if cogzilla_zarr::is_kerchunk_json_path(base_uri) {
        let bytes = match store
            .get_bytes_capped(base_uri, cogzilla_zarr::MAX_KERCHUNK_MANIFEST_BYTES)
            .await
        {
            Ok(b) => b,
            Err(err) => {
                let _ = map_io_err::<()>(base_uri.to_string(), err)?;
                return Err(ZarrError::NotFound {
                    key: base_uri.to_string(),
                });
            }
        };
        let kstore =
            cogzilla_zarr::KerchunkStore::from_json_bytes(adapter.clone(), base_uri, &bytes)?;
        let hierarchy = Arc::new(kstore.open_hierarchy().await?);
        let vs: Arc<dyn ZarrStore> = Arc::new(kstore);
        return Ok((hierarchy, Some(vs)));
    }
    let hierarchy = Arc::new(ZarrHierarchy::open(adapter).await?);
    maybe_upgrade_kerchunk_parquet(adapter, base_uri, hierarchy).await
}

/// Open an Icechunk repository at `ice_ref`, caching both ref resolution (`ZarrRefCache`) and
/// snapshot hierarchies (`ZarrHierarchyCache`).
pub async fn open_icechunk_store<S: ZarrByteStore>(
    store: &S,
    caches: &Arc<ZarrCaches>,
    url: &str,
    backing: ByteStoreZarrAdapter<S>,
    ice_ref: &IcechunkRef,
) -> Result<(ByteStoreZarrAdapter<S>, Arc<ZarrHierarchy>, String), ZarrError> {
    let ttl = store.zarr_remote_cache_ttl();

    let snapshot_id = match ice_ref {
        IcechunkRef::Snapshot(s) => s.clone(),
        _ => {
            let rkey = format!("{url}#ref:{}", ice_ref.cache_key_suffix());
            if let Some(sid) = caches.refs.get_fresh(&rkey, backing.is_remote_store(), ttl) {
                sid
            } else {
                let sid = cogzilla_zarr::icechunk::resolve_snapshot_id(&backing, ice_ref).await?;
                caches
                    .refs
                    .insert(rkey, sid.clone(), ice_ref.is_immutable());
                sid
            }
        }
    };

    let hkey = format!("{url}#snap:{snapshot_id}");
    if let Some(hit) = caches.hierarchies.get_if(&hkey, |entry| {
        let vs = entry.virtual_store.as_ref()?;
        caches.hierarchies.touch(entry);
        Some((
            ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
            Arc::clone(&entry.hierarchy),
            entry.validator.clone(),
        ))
    }) {
        return Ok(hit);
    }

    let open_lock = caches.hierarchies.acquire_lock(&hkey);
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    let _guard = open_lock.lock().await;
    if let Some(hit) = caches.hierarchies.get_if(&hkey, |entry| {
        let vs = entry.virtual_store.as_ref()?;
        caches.hierarchies.touch(entry);
        Some((
            ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
            Arc::clone(&entry.hierarchy),
            entry.validator.clone(),
        ))
    }) {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        drop(_guard);
        caches.hierarchies.release_lock(&hkey, &open_lock);
        return Ok(hit);
    }

    let backing_arc: Arc<dyn ZarrStore> = Arc::new(backing);
    let ice = match IcechunkStore::open_snapshot(backing_arc, &snapshot_id).await {
        Ok(i) => i,
        Err(e) => {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            drop(_guard);
            caches.hierarchies.release_lock(&hkey, &open_lock);
            return Err(e);
        }
    };
    let hierarchy = ice.hierarchy();
    let vstore: Arc<dyn ZarrStore> = ice;
    let validator = format!("icechunk:{snapshot_id}");
    caches.metrics.stores_opened.fetch_add(1, Ordering::Relaxed);
    let stamp = caches.hierarchies.next_stamp();
    caches.hierarchies.insert_and_evict(
        hkey.clone(),
        CachedZarrStore {
            hierarchy: Arc::clone(&hierarchy),
            virtual_store: Some(Arc::clone(&vstore)),
            validator: validator.clone(),
            geo_cache: Arc::new(ZarrGeoCache::default()),
            fetched_at: Timestamp::now(),
            last_used: AtomicU64::new(stamp),
        },
        store.zarr_max_open_uris(),
    );
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    drop(_guard);
    caches.hierarchies.release_lock(&hkey, &open_lock);
    Ok((ByteStoreZarrAdapter::Virtual(vstore), hierarchy, validator))
}

/// Open a Zarr store, its [`ZarrHierarchy`], and its freshness validator string using `caches`.
pub async fn open_store_and_hierarchy_url<S: ZarrByteStore>(
    store: &S,
    caches: &Arc<ZarrCaches>,
    url: &str,
) -> Result<(ByteStoreZarrAdapter<S>, Arc<ZarrHierarchy>, String), ZarrError> {
    open_store_and_hierarchy_with_ref(store, caches, url, &IcechunkRef::Default).await
}

/// Open a Zarr store with an optional [`IcechunkRef`], caching hierarchies & virtual manifests.
pub async fn open_store_and_hierarchy_with_ref<S: ZarrByteStore>(
    store: &S,
    caches: &Arc<ZarrCaches>,
    url: &str,
    ice_ref: &IcechunkRef,
) -> Result<(ByteStoreZarrAdapter<S>, Arc<ZarrHierarchy>, String), ZarrError> {
    let adapter = ByteStoreZarrAdapter::from_url(url, store.clone(), Arc::clone(caches))?;
    if *ice_ref != IcechunkRef::Default {
        return Box::pin(open_icechunk_store(store, caches, url, adapter, ice_ref)).await;
    }

    match &adapter {
        ByteStoreZarrAdapter::Virtual(vs) => {
            let hierarchy = Arc::new(ZarrHierarchy::open(vs.as_ref()).await?);
            Ok((adapter, hierarchy, "virtual".into()))
        }
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        ByteStoreZarrAdapter::Local {
            fs, single_file, ..
        } => {
            let validator = match single_file {
                Some(file_path) => local_file_validator(file_path),
                None => local_store_validator(fs.root()),
            };
            if single_file.is_none()
                && validator == "fs:none"
                && cogzilla_zarr::icechunk::looks_like_icechunk(&adapter, ice_ref).await
            {
                return Box::pin(open_icechunk_store(store, caches, url, adapter, ice_ref)).await;
            }
            if let Some(hit) = caches.hierarchies.get_if(url, |entry| {
                if entry.validator != validator {
                    return None;
                }
                caches.hierarchies.touch(entry);
                let out_store = match &entry.virtual_store {
                    Some(vs) => ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
                    None => adapter.clone(),
                };
                Some((out_store, Arc::clone(&entry.hierarchy), validator.clone()))
            }) {
                return Ok(hit);
            }
            let (out_store, hierarchy, virtual_store) = if let Some(file_path) = single_file {
                let path_owned = file_path.to_path_buf();
                let url_owned = url.to_string();
                let bytes = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, ZarrError> {
                    let meta = std::fs::metadata(&path_owned).map_err(|e| ZarrError::Io {
                        key: url_owned.clone(),
                        message: e.to_string(),
                    })?;
                    if meta.len() > cogzilla_zarr::MAX_KERCHUNK_MANIFEST_BYTES as u64 {
                        return Err(ZarrError::CapExceeded {
                            kind: "kerchunk_manifest_bytes",
                            computed: usize::try_from(meta.len()).unwrap_or(usize::MAX),
                            cap: cogzilla_zarr::MAX_KERCHUNK_MANIFEST_BYTES,
                        });
                    }
                    std::fs::read(&path_owned).map_err(|e| ZarrError::Io {
                        key: url_owned,
                        message: e.to_string(),
                    })
                })
                .await
                .map_err(|e| ZarrError::Io {
                    key: url.to_string(),
                    message: e.to_string(),
                })??;
                let kstore = cogzilla_zarr::KerchunkStore::from_json_bytes(
                    adapter.clone(),
                    url,
                    &bytes,
                )?;
                let h = Arc::new(kstore.open_hierarchy().await?);
                let vs: Arc<dyn ZarrStore> = Arc::new(kstore);
                (ByteStoreZarrAdapter::Virtual(Arc::clone(&vs)), h, Some(vs))
            } else {
                let h = Arc::new(ZarrHierarchy::open(&adapter).await?);
                let (h, vs_opt) = maybe_upgrade_kerchunk_parquet(&adapter, url, h).await?;
                let out_s = match &vs_opt {
                    Some(vs) => ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
                    None => adapter,
                };
                (out_s, h, vs_opt)
            };
            caches.metrics.stores_opened.fetch_add(1, Ordering::Relaxed);
            let stamp = caches.hierarchies.next_stamp();
            caches.hierarchies.insert_and_evict(
                url.to_string(),
                CachedZarrStore {
                    hierarchy: Arc::clone(&hierarchy),
                    virtual_store,
                    validator: validator.clone(),
                    geo_cache: Arc::new(ZarrGeoCache::default()),
                    fetched_at: Timestamp::now(),
                    last_used: AtomicU64::new(stamp),
                },
                store.zarr_max_open_uris(),
            );
            Ok((out_store, hierarchy, validator))
        }
        ByteStoreZarrAdapter::ByteStore {
            base_uri,
            store: inner_store,
            is_remote,
            ..
        } => {
            let ttl = inner_store.zarr_remote_cache_ttl();
            if (!*is_remote || ttl > Duration::ZERO)
                && let Some(hit) = caches.hierarchies.get_if(url, |entry| {
                    if *is_remote && entry.fetched_at.elapsed() >= ttl {
                        return None;
                    }
                    caches.hierarchies.touch(entry);
                    let out_store = match &entry.virtual_store {
                        Some(vs) => ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
                        None => adapter.clone(),
                    };
                    Some((
                        out_store,
                        Arc::clone(&entry.hierarchy),
                        entry.validator.clone(),
                    ))
                })
            {
                return Ok(hit);
            }

            let open_lock = caches.hierarchies.acquire_lock(url);
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            let _guard = open_lock.lock().await;

            if (!*is_remote || ttl > Duration::ZERO)
                && let Some(hit) = caches.hierarchies.get_if(url, |entry| {
                    if *is_remote && entry.fetched_at.elapsed() >= ttl {
                        return None;
                    }
                    caches.hierarchies.touch(entry);
                    let out_store = match &entry.virtual_store {
                        Some(vs) => ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
                        None => adapter.clone(),
                    };
                    Some((
                        out_store,
                        Arc::clone(&entry.hierarchy),
                        entry.validator.clone(),
                    ))
                })
            {
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                drop(_guard);
                caches.hierarchies.release_lock(url, &open_lock);
                return Ok(hit);
            }

            let mut remote_validator = String::new();
            if *is_remote {
                if cogzilla_zarr::is_kerchunk_json_path(base_uri) {
                    if let Some(v) = inner_store.zarr_head_validator(base_uri).await {
                        remote_validator = format!("kerchunk:{v}");
                    }
                } else {
                    for meta_name in ["zarr.json", ".zmetadata"] {
                        if let Some(v) = inner_store
                            .zarr_head_validator(&format!("{base_uri}/{meta_name}"))
                            .await
                        {
                            remote_validator = format!("{meta_name}:{v}");
                            break;
                        }
                    }
                }
            }

            if !remote_validator.is_empty()
                && let Some(hit) = caches.hierarchies.get_mut_if(url, |entry| {
                    if entry.validator != remote_validator {
                        return None;
                    }
                    entry.fetched_at = Timestamp::now();
                    caches.hierarchies.touch(entry);
                    let out_store = match &entry.virtual_store {
                        Some(vs) => ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
                        None => adapter.clone(),
                    };
                    Some((
                        out_store,
                        Arc::clone(&entry.hierarchy),
                        remote_validator.clone(),
                    ))
                })
            {
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                drop(_guard);
                caches.hierarchies.release_lock(url, &open_lock);
                return Ok(hit);
            }

            let open_res = Box::pin(open_byte_store_hierarchy(&adapter, base_uri, inner_store)).await;
            let (hierarchy, virtual_store) = match open_res {
                Ok(pair) => pair,
                Err(ZarrError::NotAZarrStore { .. })
                    if cogzilla_zarr::icechunk::looks_like_icechunk(&adapter, ice_ref).await =>
                {
                    let backing_clone = adapter.clone();
                    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                    drop(_guard);
                    caches.hierarchies.release_lock(url, &open_lock);
                    return Box::pin(open_icechunk_store(
                        store,
                        caches,
                        url,
                        backing_clone,
                        ice_ref,
                    ))
                    .await;
                }
                Err(e) => {
                    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                    drop(_guard);
                    caches.hierarchies.release_lock(url, &open_lock);
                    return Err(e);
                }
            };
            caches.metrics.stores_opened.fetch_add(1, Ordering::Relaxed);
            let validator = if !remote_validator.is_empty() {
                remote_validator
            } else if *is_remote {
                format!(
                    "http:gen:{}",
                    caches.metrics.stores_opened.load(Ordering::Relaxed)
                )
            } else {
                format!(
                    "mem:gen:{}",
                    caches.metrics.stores_opened.load(Ordering::Relaxed)
                )
            };
            let max_open = inner_store.zarr_max_open_uris();
            let out_store = match &virtual_store {
                Some(vs) => ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
                None => adapter,
            };
            let stamp = caches.hierarchies.next_stamp();
            caches.hierarchies.insert_and_evict(
                url.to_string(),
                CachedZarrStore {
                    hierarchy: Arc::clone(&hierarchy),
                    virtual_store,
                    validator: validator.clone(),
                    geo_cache: Arc::new(ZarrGeoCache::default()),
                    fetched_at: Timestamp::now(),
                    last_used: AtomicU64::new(stamp),
                },
                max_open,
            );
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            drop(_guard);
            caches.hierarchies.release_lock(url, &open_lock);
            Ok((out_store, hierarchy, validator))
        }
    }
}

/// Collect current freshness validators (`mtime_ns:size` or ETag) for cached/live Zarr store URIs.
pub async fn zarr_validators_hash<S: ZarrByteStore>(
    store: &S,
    caches: &Arc<ZarrCaches>,
    urls: &[String],
) -> Option<String> {
    if urls.is_empty() {
        return None;
    }
    let mut parts = Vec::with_capacity(urls.len());
    for u in urls {
        if let Ok((_, _, validator)) = open_store_and_hierarchy_url(store, caches, u).await {
            parts.push(validator);
        }
    }
    (!parts.is_empty()).then(|| parts.join(","))
}
