use std::future::Future;
use std::sync::Arc;

use bytes::Bytes;

use crate::backend::{IoError, RangeResponse, RemoteValidator, TileByteReq};
use crate::byte_store::{ByteStore, MaybeSend};
use crate::limiter::{AimdPermit, OriginLimiterPool, upstream_origin_key};

/// [`ByteStore`] middleware that enforces per-origin AIMD concurrency limits using
/// [`OriginLimiterPool`].
///
/// - Each distinct upstream origin (HTTP `scheme://host[:port]`, S3/GCS/Azure bucket, or custom
///   `scheme://authority`) gets an independent [`crate::AimdLimiter`] so throttling on one origin
///   never degrades unrelated healthy origins.
/// - Multiplicatively backs off (`× 0.7`) on `429 Too Many Requests` and timeouts, and recovers
///   additively (`+0.25`) on clean responses. Non-throttle errors (`404`, `403`, `SourceChanged`,
///   etc.) leave the concurrency window unchanged.
/// - Gates all upstream operations including `head_validator` and `is_unchanged`, and charges
///   permit-wait + upstream I/O time to [`crate::UpstreamWaitTracker`].
/// - 100% cancel-safe: dropping an in-flight future releases its permit or prunes its queued
///   waiter immediately.
#[derive(Debug, Clone)]
pub struct LimitedStore<S> {
    inner: S,
    pool: Arc<OriginLimiterPool>,
    store_id: u64,
}

impl<S> LimitedStore<S> {
    /// Wrap `inner` with an [`OriginLimiterPool`].
    pub fn new(inner: S, pool: OriginLimiterPool) -> Self {
        Self::with_shared(inner, Arc::new(pool))
    }

    /// Wrap `inner` with a shared [`Arc<OriginLimiterPool>`].
    pub fn with_shared(inner: S, pool: Arc<OriginLimiterPool>) -> Self {
        Self {
            inner,
            pool,
            store_id: super::next_middleware_store_id(),
        }
    }

    /// Convenience constructor creating an [`OriginLimiterPool`] with `min_limit` and `max_limit`.
    pub fn from_limits(inner: S, min_limit: usize, max_limit: usize) -> Self {
        Self::new(inner, OriginLimiterPool::new(min_limit, max_limit))
    }

    /// Access the underlying [`OriginLimiterPool`].
    #[inline]
    pub fn pool(&self) -> &Arc<OriginLimiterPool> {
        &self.pool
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

    fn origin_key(uri: &str) -> String {
        let key = upstream_origin_key(uri, None, None, None);
        if key != "default" {
            return key;
        }
        // Preserve per-origin isolation for custom `<scheme>://<authority>/...` stores too.
        if let Some((scheme, rest)) = uri.split_once("://") {
            let authority = rest.split('/').next().unwrap_or("");
            if !scheme.is_empty() && !authority.is_empty() && !scheme.eq_ignore_ascii_case("file") {
                return format!(
                    "{}://{}",
                    scheme.to_ascii_lowercase(),
                    authority.to_ascii_lowercase()
                );
            }
        }
        key
    }

    async fn run_limited<T, Fut>(&self, uri: &str, f: impl FnOnce() -> Fut) -> Result<T, IoError>
    where
        Fut: Future<Output = Result<T, IoError>>,
    {
        let _upstream_wait = crate::upstream_wait::track_upstream_wait();
        let origin = Self::origin_key(uri);
        let limiter = self.pool.for_origin(&origin);
        let permit = limiter.acquire_timeout(limiter.permit_timeout()).await?;
        let deadline = limiter.fetch_deadline();
        match tokio::time::timeout(deadline, f()).await {
            Ok(Ok(val)) => {
                permit.on_success();
                Ok(val)
            }
            Ok(Err(err)) => {
                classify_permit_error(permit, &err);
                Err(err)
            }
            Err(_) => {
                permit.on_throttle();
                Err(IoError::UpstreamTimeout(format!(
                    "upstream fetch for {} exceeded total deadline of {:.2}s",
                    crate::error::redact_http_url(uri),
                    deadline.as_secs_f64()
                )))
            }
        }
    }

    async fn run_limited_infallible<T, Fut>(
        &self,
        uri: &str,
        default_on_timeout: T,
        f: impl FnOnce() -> Fut,
    ) -> T
    where
        Fut: Future<Output = T>,
    {
        let _upstream_wait = crate::upstream_wait::track_upstream_wait();
        let origin = Self::origin_key(uri);
        let limiter = self.pool.for_origin(&origin);
        let Ok(permit) = limiter.acquire_timeout(limiter.permit_timeout()).await else {
            return default_on_timeout;
        };
        let deadline = limiter.fetch_deadline();
        match tokio::time::timeout(deadline, f()).await {
            Ok(val) => {
                permit.on_success();
                val
            }
            Err(_) => {
                permit.on_throttle();
                default_on_timeout
            }
        }
    }
}

fn classify_permit_error(permit: AimdPermit<'_>, err: &IoError) {
    let is_throttle = match err.root() {
        IoError::HttpStatus { status: 429, .. } | IoError::UpstreamTimeout(_) => true,
        IoError::Http(req_err) => req_err.is_timeout(),
        IoError::Fs(io_err) => io_err.kind() == std::io::ErrorKind::TimedOut,
        _ => false,
    };
    if is_throttle {
        permit.on_throttle();
    }
}

impl<S: ByteStore> ByteStore for LimitedStore<S> {
    fn decode_working_memory(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
        self.inner.decode_working_memory()
    }

    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move {
            store
                .run_limited(&uri_owned, || {
                    store.inner.get_range(&uri_owned, offset, len)
                })
                .await
        }
    }

    fn get_range_validated(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        let val_owned = validator.cloned();
        async move {
            store
                .run_limited(&uri_owned, || {
                    store
                        .inner
                        .get_range_validated(&uri_owned, offset, len, val_owned.as_ref())
                })
                .await
        }
    }

    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move {
            store
                .run_limited(&uri_owned, || {
                    store.inner.get_suffix(&uri_owned, suffix_len)
                })
                .await
        }
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move {
            store
                .run_limited(&uri_owned, || store.inner.get_size(&uri_owned))
                .await
        }
    }

    fn get_ranges(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        max_concurrency: usize,
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        let reqs_owned = reqs.to_vec();
        async move {
            if reqs_owned.is_empty() {
                return Ok(Vec::new());
            }
            store
                .run_limited(&uri_owned, || {
                    store
                        .inner
                        .get_ranges(&uri_owned, &reqs_owned, max_concurrency)
                })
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
        let store = self.clone();
        let uri_owned = uri.to_string();
        let reqs_owned = reqs.to_vec();
        let val_owned = validator.cloned();
        async move {
            if reqs_owned.is_empty() {
                return Ok(Vec::new());
            }
            store
                .run_limited(&uri_owned, || {
                    store.inner.get_ranges_validated(
                        &uri_owned,
                        &reqs_owned,
                        max_concurrency,
                        val_owned.as_ref(),
                    )
                })
                .await
        }
    }

    fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move {
            store
                .run_limited(&uri_owned, || {
                    store.inner.get_bytes_capped(&uri_owned, max_bytes)
                })
                .await
        }
    }

    fn list_prefix(
        &self,
        uri_prefix: &str,
        max_keys: usize,
    ) -> impl Future<Output = Result<Vec<String>, IoError>> + MaybeSend {
        let store = self.clone();
        let prefix_owned = uri_prefix.to_string();
        async move {
            store
                .run_limited(&prefix_owned, || {
                    store.inner.list_prefix(&prefix_owned, max_keys)
                })
                .await
        }
    }

    fn head_validator(&self, uri: &str) -> impl Future<Output = Option<String>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move {
            store
                .run_limited_infallible(&uri_owned, None, || store.inner.head_validator(&uri_owned))
                .await
        }
    }

    fn head_validator_probe(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<crate::HeadProbe, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move {
            store
                .run_limited(&uri_owned, || store.inner.head_validator_probe(&uri_owned))
                .await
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
        let store = self.clone();
        let uri_owned = uri.to_string();
        let val_owned = validator.cloned();
        async move {
            store
                .run_limited(&uri_owned, || {
                    store
                        .inner
                        .get_object_conditional(&uri_owned, max_bytes, val_owned.as_ref())
                })
                .await
        }
    }

    fn is_unchanged(
        &self,
        uri: &str,
        validator: &RemoteValidator,
    ) -> impl Future<Output = bool> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        let val_owned = validator.clone();
        async move {
            store
                .run_limited_infallible(&uri_owned, false, || {
                    store.inner.is_unchanged(&uri_owned, &val_owned)
                })
                .await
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
