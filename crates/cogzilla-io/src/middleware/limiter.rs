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
        let fetch_deadline = limiter.fetch_deadline();
        let overall_deadline = tokio::time::Instant::now() + fetch_deadline;
        let permit = limiter.acquire_until(overall_deadline).await?;
        match tokio::time::timeout_at(overall_deadline, f()).await {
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
                    fetch_deadline.as_secs_f64()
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
        let overall_deadline = tokio::time::Instant::now() + limiter.fetch_deadline();
        let Ok(permit) = limiter.acquire_until(overall_deadline).await else {
            return default_on_timeout;
        };
        match tokio::time::timeout_at(overall_deadline, f()).await {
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
    crate::forward_byte_store!(inner; properties, invalidation);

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
    ) -> impl Future<Output = Result<bool, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        let val_owned = validator.clone();
        async move {
            store
                .run_limited(&uri_owned, || {
                    store.inner.is_unchanged(&uri_owned, &val_owned)
                })
                .await
        }
    }

    fn store_id(&self) -> u64 {
        self.store_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    #[derive(Clone)]
    struct DelayedStore {
        delay: Duration,
        entered: Arc<AtomicUsize>,
    }

    impl ByteStore for DelayedStore {
        fn store_id(&self) -> u64 {
            999
        }

        async fn get_range(
            &self,
            _uri: &str,
            _offset: u64,
            _len: u64,
        ) -> Result<RangeResponse, IoError> {
            self.entered.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(self.delay).await;
            Ok(RangeResponse {
                bytes: Bytes::from_static(b"ok"),
                total_size: Some(2),
                etag: None,
                last_modified: None,
            })
        }

        async fn get_suffix(
            &self,
            _uri: &str,
            _suffix_len: u64,
        ) -> Result<Option<RangeResponse>, IoError> {
            Ok(None)
        }

        async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
            Ok(Some(2))
        }

        async fn get_bytes_capped(&self, _uri: &str, _max_bytes: usize) -> Result<Bytes, IoError> {
            self.entered.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(self.delay).await;
            Ok(Bytes::from_static(b"ok"))
        }
    }

    #[tokio::test(start_paused = true)]
    async fn limited_store_shares_single_absolute_deadline_across_queue_and_fetch() {
        let fetch_deadline = Duration::from_secs(60);
        let pool = OriginLimiterPool::new(1, 1)
            .with_permit_timeout(fetch_deadline)
            .with_fetch_deadline(fetch_deadline);
        let uri = "https://example.com/scene.tif";
        let origin = LimitedStore::<DelayedStore>::origin_key(uri);
        let origin_limiter = pool.for_origin(&origin);
        let ninety_pct = fetch_deadline.mul_f64(0.9);
        let twenty_pct = fetch_deadline.mul_f64(0.2);

        // Hold the sole origin permit for 90% of fetch_deadline.
        let held = origin_limiter
            .acquire_timeout(Duration::from_secs(1))
            .await
            .expect("acquire sole permit");

        let entered = Arc::new(AtomicUsize::new(0));
        let store = LimitedStore::with_shared(
            DelayedStore {
                delay: twenty_pct,
                entered: Arc::clone(&entered),
            },
            Arc::new(pool),
        );
        let store_clone = store.clone();
        let req_task = tokio::spawn(async move { store_clone.get_range(uri, 0, 2).await });

        // Let the request enter the permit queue, then hold for 90% of fetch_deadline.
        tokio::task::yield_now().await;
        tokio::time::advance(ninety_pct).await;
        drop(held);

        // Only 10% of fetch_deadline remains; a 20% body stall must time out at 100%, not 190%.
        let start_after_queue = tokio::time::Instant::now();
        let err = req_task
            .await
            .expect("task join")
            .expect_err("must time out under unified absolute deadline");
        assert_eq!(
            entered.load(Ordering::SeqCst),
            1,
            "request must acquire permit and enter get_range before timing out"
        );
        assert!(
            matches!(err.root(), IoError::UpstreamTimeout(_)),
            "expected UpstreamTimeout, got {err:?}"
        );
        assert!(
            err.to_string().contains("upstream fetch for"),
            "timeout must come from unified fetch deadline, not permit wait: {err}"
        );
        let elapsed_after_queue = start_after_queue.elapsed();
        assert!(
            elapsed_after_queue < twenty_pct,
            "fetch must time out at remaining 10% budget, not start a fresh deadline (elapsed={elapsed_after_queue:?})"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn permit_timeout_during_freshness_probe_is_an_error_3515() {
        let uri = "mem://test/a.tif";
        let pool = OriginLimiterPool::new(1, 1).with_permit_timeout(Duration::from_secs(1));
        let origin = pool.for_origin(&LimitedStore::<DelayedStore>::origin_key(uri));
        let _held = origin
            .acquire_timeout(Duration::from_secs(1))
            .await
            .expect("acquire sole permit");

        let probe = crate::test_store::HookByteStore::new(crate::MemoryByteStore::new());
        let store = crate::CogStore::builder()
            .register_scheme_store(
                "mem",
                LimitedStore::with_shared(probe.clone(), Arc::new(pool)),
            )
            .unwrap()
            .build();
        let validator = RemoteValidator {
            etag: Some("\"v1\"".into()),
            last_modified: None,
        };
        let err = store
            .revalidate_uri(uri, &validator)
            .await
            .expect_err("a permit timeout says nothing about the object");
        assert!(matches!(err.root(), IoError::UpstreamTimeout(_)), "{err:?}");
        assert_eq!(probe.count(crate::test_store::Op::Unchanged), 0);
    }
}
