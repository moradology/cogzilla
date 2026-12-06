use super::*;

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
        crate::block_store::DEFAULT_MAX_OPEN_URIS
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
