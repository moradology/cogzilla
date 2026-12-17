use std::future::Future;
use std::sync::Arc;

use bytes::Bytes;

use crate::allowlist::UrlAllowlist;
use crate::backend::{IoError, RangeResponse, RemoteValidator, TileByteReq};
use crate::byte_store::{ByteStore, MaybeSend};

/// [`ByteStore`] middleware that enforces a [`UrlAllowlist`] before delegating any operation to
/// the inner store.
///
/// Works on all targets (native, `wasm32`, and `--no-default-features`). Rejected URIs fail
/// immediately with [`IoError::Forbidden`] without touching the inner store.
#[derive(Debug, Clone)]
pub struct AllowlistStore<S> {
    inner: S,
    allowlist: Arc<UrlAllowlist>,
    store_id: u64,
}

impl<S> AllowlistStore<S> {
    /// Wrap `inner` with an explicit [`UrlAllowlist`].
    pub fn new(inner: S, allowlist: UrlAllowlist) -> Self {
        Self::with_shared(inner, Arc::new(allowlist))
    }

    /// Wrap `inner` with a shared [`Arc<UrlAllowlist>`].
    pub fn with_shared(inner: S, allowlist: Arc<UrlAllowlist>) -> Self {
        Self {
            inner,
            allowlist,
            store_id: super::next_middleware_store_id(),
        }
    }

    /// Access the enforced [`UrlAllowlist`].
    #[inline]
    pub fn allowlist(&self) -> &UrlAllowlist {
        &self.allowlist
    }

    /// Borrow the wrapped inner store.
    #[inline]
    pub fn inner(&self) -> &S {
        &self.inner
    }

    /// Unwrap and return the inner store.
    #[inline]
    pub fn into_inner(self) -> S {
        self.inner
    }
}

impl<S: ByteStore> ByteStore for AllowlistStore<S> {
    fn decode_working_memory(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
        self.inner.decode_working_memory()
    }

    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let check = self.allowlist.check_url(uri);
        let inner = self.inner.clone();
        let uri_owned = uri.to_string();
        async move {
            check?;
            inner.get_range(&uri_owned, offset, len).await
        }
    }

    fn get_range_validated(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let check = self.allowlist.check_url(uri);
        let inner = self.inner.clone();
        let uri_owned = uri.to_string();
        let val_owned = validator.cloned();
        async move {
            check?;
            inner
                .get_range_validated(&uri_owned, offset, len, val_owned.as_ref())
                .await
        }
    }

    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend {
        let check = self.allowlist.check_url(uri);
        let inner = self.inner.clone();
        let uri_owned = uri.to_string();
        async move {
            check?;
            inner.get_suffix(&uri_owned, suffix_len).await
        }
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        let check = self.allowlist.check_url(uri);
        let inner = self.inner.clone();
        let uri_owned = uri.to_string();
        async move {
            check?;
            inner.get_size(&uri_owned).await
        }
    }

    fn get_ranges(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        max_concurrency: usize,
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        let check = self.allowlist.check_url(uri);
        let inner = self.inner.clone();
        let uri_owned = uri.to_string();
        let reqs_owned = reqs.to_vec();
        async move {
            check?;
            inner
                .get_ranges(&uri_owned, &reqs_owned, max_concurrency)
                .await
        }
    }

    fn get_ranges_validated(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        max_concurrency: usize,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        let check = self.allowlist.check_url(uri);
        let inner = self.inner.clone();
        let uri_owned = uri.to_string();
        let reqs_owned = reqs.to_vec();
        let val_owned = validator.cloned();
        async move {
            check?;
            inner
                .get_ranges_validated(&uri_owned, &reqs_owned, max_concurrency, val_owned.as_ref())
                .await
        }
    }

    fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        let check = self.allowlist.check_url(uri);
        let inner = self.inner.clone();
        let uri_owned = uri.to_string();
        async move {
            check?;
            inner.get_bytes_capped(&uri_owned, max_bytes).await
        }
    }

    fn list_prefix(
        &self,
        uri_prefix: &str,
        max_keys: usize,
    ) -> impl Future<Output = Result<Vec<String>, IoError>> + MaybeSend {
        let check = self.allowlist.check_url(uri_prefix);
        let inner = self.inner.clone();
        let prefix_owned = uri_prefix.to_string();
        async move {
            check?;
            inner.list_prefix(&prefix_owned, max_keys).await
        }
    }

    fn head_validator(&self, uri: &str) -> impl Future<Output = Option<String>> + MaybeSend {
        let allowed = self.allowlist.check_url(uri).is_ok();
        let inner = self.inner.clone();
        let uri_owned = uri.to_string();
        async move {
            if !allowed {
                return None;
            }
            inner.head_validator(&uri_owned).await
        }
    }

    fn head_validator_probe(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<crate::HeadProbe, IoError>> + MaybeSend {
        let check = self.allowlist.check_url(uri);
        let inner = self.inner.clone();
        let uri_owned = uri.to_string();
        async move {
            check?;
            inner.head_validator_probe(&uri_owned).await
        }
    }

    fn provider_mount_id(&self, uri: &str) -> Option<u64> {
        self.inner.provider_mount_id(uri)
    }

    fn get_object_conditional(
        &self,
        uri: &str,
        max_bytes: usize,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<crate::ConditionalBytes, IoError>> + MaybeSend {
        let check = self.allowlist.check_url(uri);
        let inner = self.inner.clone();
        let uri_owned = uri.to_string();
        let val_owned = validator.cloned();
        async move {
            check?;
            inner
                .get_object_conditional(&uri_owned, max_bytes, val_owned.as_ref())
                .await
        }
    }

    fn is_unchanged(
        &self,
        uri: &str,
        validator: &RemoteValidator,
    ) -> impl Future<Output = bool> + MaybeSend {
        let allowed = self.allowlist.check_url(uri).is_ok();
        let inner = self.inner.clone();
        let uri_owned = uri.to_string();
        let val_owned = validator.clone();
        async move {
            if !allowed {
                return false;
            }
            inner.is_unchanged(&uri_owned, &val_owned).await
        }
    }

    fn remote_cache_ttl(&self) -> std::time::Duration {
        self.inner.remote_cache_ttl()
    }

    fn max_open_uris(&self) -> usize {
        self.inner.max_open_uris()
    }

    fn is_local_fs(&self) -> bool {
        self.inner.is_local_fs()
    }

    fn handles_custom_uri(&self, uri: &str) -> bool {
        self.inner.handles_custom_uri(uri)
    }

    fn store_id(&self) -> u64 {
        self.store_id
    }
}
