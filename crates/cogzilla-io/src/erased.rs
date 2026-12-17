//! Object-safe type erasure for [`ByteStore`] (`ErasedByteStore` and `DynByteStore`).
//!
//! Built-in hot paths (`CogStore`, `MemoryByteStore`, `FetchByteStore`, and `#2721` middleware
//! stacks) continue to use static RPITIT [`ByteStore`] dispatch with zero `Box<dyn Future>`
//! allocations. This module provides an opt-in object-safe seam used ONLY when storing a
//! user-supplied custom [`ByteStore`] behind a trait object (for example, in
//! `CogStoreBuilder::register_scheme_store` / `CogSource::Custom`).

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;

use crate::backend::{IoError, RangeResponse, RemoteValidator, TileByteReq};
use crate::byte_store::{ByteStore, MaybeSend, MaybeSync};
use crate::store::ConditionalBytes;

/// Target-portable boxed future (`+ Send` on native, single-threaded on `wasm32`).
#[cfg(not(target_arch = "wasm32"))]
pub type IoBoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Target-portable boxed future (`+ Send` on native, single-threaded on `wasm32`).
#[cfg(target_arch = "wasm32")]
pub type IoBoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

/// Object-safe counterpart to [`ByteStore`] for runtime-pluggable storage backends.
///
/// Every [`ByteStore`] automatically implements [`ErasedByteStore`] via a blanket impl,
/// including [`crate::MemoryByteStore`] and any `#2721` middleware-wrapped store
/// (`AllowlistStore`, `CachedStore`, `CoalescedStore`, `LimitedStore`, `DiskCachedStore`).
pub trait ErasedByteStore: MaybeSend + MaybeSync + 'static {
    /// Host budget for transient format decoding.
    fn decode_working_memory(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>>;

    /// Fetch exact byte slice `[offset .. offset + len)` from `uri`.
    fn get_range<'a>(
        &'a self,
        uri: &'a str,
        offset: u64,
        len: u64,
    ) -> IoBoxFuture<'a, Result<RangeResponse, IoError>>;

    /// Validator-aware range fetch.
    fn get_range_validated<'a>(
        &'a self,
        uri: &'a str,
        offset: u64,
        len: u64,
        validator: Option<&'a RemoteValidator>,
    ) -> IoBoxFuture<'a, Result<RangeResponse, IoError>>;

    /// Fetch multiple byte ranges from `uri`.
    fn get_ranges<'a>(
        &'a self,
        uri: &'a str,
        reqs: &'a [TileByteReq],
        max_concurrency: usize,
    ) -> IoBoxFuture<'a, Result<Vec<Bytes>, IoError>>;

    /// Validator-aware multi-range fetch.
    fn get_ranges_validated<'a>(
        &'a self,
        uri: &'a str,
        reqs: &'a [TileByteReq],
        max_concurrency: usize,
        validator: Option<&'a RemoteValidator>,
    ) -> IoBoxFuture<'a, Result<Vec<Bytes>, IoError>>;

    /// Fetch up to the last `suffix_len` bytes of `uri`.
    fn get_suffix<'a>(
        &'a self,
        uri: &'a str,
        suffix_len: u64,
    ) -> IoBoxFuture<'a, Result<Option<RangeResponse>, IoError>>;

    /// Return total object byte size (`Ok(None)` on 404).
    fn get_size<'a>(&'a self, uri: &'a str) -> IoBoxFuture<'a, Result<Option<u64>, IoError>>;

    /// Fetch a full object capped at `max_bytes`.
    fn get_bytes_capped<'a>(
        &'a self,
        uri: &'a str,
        max_bytes: usize,
    ) -> IoBoxFuture<'a, Result<Bytes, IoError>>;

    /// List object keys relative to `uri_prefix`.
    fn list_prefix<'a>(
        &'a self,
        uri_prefix: &'a str,
        max_keys: usize,
    ) -> IoBoxFuture<'a, Result<Vec<String>, IoError>>;

    /// Cheaply probe a URI for a freshness validator string.
    fn head_validator<'a>(&'a self, uri: &'a str) -> IoBoxFuture<'a, Option<String>>;

    /// Typed freshness probe distinguishing confirmed absence, unsupported HEAD, and errors (#3400).
    fn head_validator_probe<'a>(
        &'a self,
        uri: &'a str,
    ) -> IoBoxFuture<'a, Result<crate::HeadProbe, IoError>>;

    /// Monotonic provider/mount generation for `uri`, if any (#3400).
    fn provider_mount_id(&self, uri: &str) -> Option<u64>;

    /// Conditionally fetch a full object capped at `max_bytes`.
    fn get_object_conditional<'a>(
        &'a self,
        uri: &'a str,
        max_bytes: usize,
        validator: Option<&'a RemoteValidator>,
    ) -> IoBoxFuture<'a, Result<ConditionalBytes, IoError>>;

    /// Check whether `uri` still matches `validator`.
    fn is_unchanged<'a>(
        &'a self,
        uri: &'a str,
        validator: &'a RemoteValidator,
    ) -> IoBoxFuture<'a, bool>;

    /// Remote metadata revalidation TTL.
    fn remote_cache_ttl(&self) -> Duration;

    /// Maximum number of open URIs cached by this store.
    fn max_open_uris(&self) -> usize;

    /// Whether this store can open local filesystem paths directly.
    fn is_local_fs(&self) -> bool;

    /// Whether this store handles `uri` via a registered custom scheme or fallback backend.
    fn handles_custom_uri(&self, uri: &str) -> bool;

    /// Process-unique store identifier.
    fn store_id(&self) -> u64;
}

impl<S: ByteStore> ErasedByteStore for S {
    fn decode_working_memory(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
        ByteStore::decode_working_memory(self)
    }

    fn get_range<'a>(
        &'a self,
        uri: &'a str,
        offset: u64,
        len: u64,
    ) -> IoBoxFuture<'a, Result<RangeResponse, IoError>> {
        Box::pin(ByteStore::get_range(self, uri, offset, len))
    }

    fn get_range_validated<'a>(
        &'a self,
        uri: &'a str,
        offset: u64,
        len: u64,
        validator: Option<&'a RemoteValidator>,
    ) -> IoBoxFuture<'a, Result<RangeResponse, IoError>> {
        Box::pin(ByteStore::get_range_validated(
            self, uri, offset, len, validator,
        ))
    }

    fn get_ranges<'a>(
        &'a self,
        uri: &'a str,
        reqs: &'a [TileByteReq],
        max_concurrency: usize,
    ) -> IoBoxFuture<'a, Result<Vec<Bytes>, IoError>> {
        Box::pin(ByteStore::get_ranges(self, uri, reqs, max_concurrency))
    }

    fn get_ranges_validated<'a>(
        &'a self,
        uri: &'a str,
        reqs: &'a [TileByteReq],
        max_concurrency: usize,
        validator: Option<&'a RemoteValidator>,
    ) -> IoBoxFuture<'a, Result<Vec<Bytes>, IoError>> {
        Box::pin(ByteStore::get_ranges_validated(
            self,
            uri,
            reqs,
            max_concurrency,
            validator,
        ))
    }

    fn get_suffix<'a>(
        &'a self,
        uri: &'a str,
        suffix_len: u64,
    ) -> IoBoxFuture<'a, Result<Option<RangeResponse>, IoError>> {
        Box::pin(ByteStore::get_suffix(self, uri, suffix_len))
    }

    fn get_size<'a>(&'a self, uri: &'a str) -> IoBoxFuture<'a, Result<Option<u64>, IoError>> {
        Box::pin(ByteStore::get_size(self, uri))
    }

    fn get_bytes_capped<'a>(
        &'a self,
        uri: &'a str,
        max_bytes: usize,
    ) -> IoBoxFuture<'a, Result<Bytes, IoError>> {
        Box::pin(ByteStore::get_bytes_capped(self, uri, max_bytes))
    }

    fn list_prefix<'a>(
        &'a self,
        uri_prefix: &'a str,
        max_keys: usize,
    ) -> IoBoxFuture<'a, Result<Vec<String>, IoError>> {
        Box::pin(ByteStore::list_prefix(self, uri_prefix, max_keys))
    }

    fn head_validator<'a>(&'a self, uri: &'a str) -> IoBoxFuture<'a, Option<String>> {
        Box::pin(ByteStore::head_validator(self, uri))
    }

    fn head_validator_probe<'a>(
        &'a self,
        uri: &'a str,
    ) -> IoBoxFuture<'a, Result<crate::HeadProbe, IoError>> {
        Box::pin(ByteStore::head_validator_probe(self, uri))
    }

    fn provider_mount_id(&self, uri: &str) -> Option<u64> {
        ByteStore::provider_mount_id(self, uri)
    }

    fn get_object_conditional<'a>(
        &'a self,
        uri: &'a str,
        max_bytes: usize,
        validator: Option<&'a RemoteValidator>,
    ) -> IoBoxFuture<'a, Result<ConditionalBytes, IoError>> {
        Box::pin(ByteStore::get_object_conditional(
            self, uri, max_bytes, validator,
        ))
    }

    fn is_unchanged<'a>(
        &'a self,
        uri: &'a str,
        validator: &'a RemoteValidator,
    ) -> IoBoxFuture<'a, bool> {
        Box::pin(ByteStore::is_unchanged(self, uri, validator))
    }

    fn remote_cache_ttl(&self) -> Duration {
        ByteStore::remote_cache_ttl(self)
    }

    fn max_open_uris(&self) -> usize {
        ByteStore::max_open_uris(self)
    }

    fn is_local_fs(&self) -> bool {
        ByteStore::is_local_fs(self)
    }

    fn handles_custom_uri(&self, uri: &str) -> bool {
        ByteStore::handles_custom_uri(self, uri)
    }

    fn store_id(&self) -> u64 {
        ByteStore::store_id(self)
    }
}

/// Cloneable, type-erased [`ByteStore`] handle wrapping `Arc<dyn ErasedByteStore>`.
#[derive(Clone)]
pub struct DynByteStore(Arc<dyn ErasedByteStore>);

impl DynByteStore {
    /// Erase any concrete [`ByteStore`] into a [`DynByteStore`].
    pub fn new<S: ByteStore>(store: S) -> Self {
        Self(Arc::new(store))
    }

    /// Wrap an existing `Arc<dyn ErasedByteStore>`.
    pub fn from_erased(store: Arc<dyn ErasedByteStore>) -> Self {
        Self(store)
    }

    /// Borrow the underlying erased trait object.
    pub fn as_erased(&self) -> &Arc<dyn ErasedByteStore> {
        &self.0
    }
}

impl std::fmt::Debug for DynByteStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DynByteStore")
            .field("store_id", &self.0.store_id())
            .finish()
    }
}

impl ByteStore for DynByteStore {
    fn decode_working_memory(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
        self.0.decode_working_memory()
    }

    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let store = Arc::clone(&self.0);
        let uri = uri.to_string();
        async move { store.get_range(&uri, offset, len).await }
    }

    fn get_range_validated(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let store = Arc::clone(&self.0);
        let uri = uri.to_string();
        let validator = validator.cloned();
        async move {
            store
                .get_range_validated(&uri, offset, len, validator.as_ref())
                .await
        }
    }

    fn get_ranges(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        max_concurrency: usize,
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        let store = Arc::clone(&self.0);
        let uri = uri.to_string();
        let reqs = reqs.to_vec();
        async move { store.get_ranges(&uri, &reqs, max_concurrency).await }
    }

    fn get_ranges_validated(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        max_concurrency: usize,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        let store = Arc::clone(&self.0);
        let uri = uri.to_string();
        let reqs = reqs.to_vec();
        let validator = validator.cloned();
        async move {
            store
                .get_ranges_validated(&uri, &reqs, max_concurrency, validator.as_ref())
                .await
        }
    }

    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend {
        let store = Arc::clone(&self.0);
        let uri = uri.to_string();
        async move { store.get_suffix(&uri, suffix_len).await }
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        let store = Arc::clone(&self.0);
        let uri = uri.to_string();
        async move { store.get_size(&uri).await }
    }

    fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        let store = Arc::clone(&self.0);
        let uri = uri.to_string();
        async move { store.get_bytes_capped(&uri, max_bytes).await }
    }

    fn list_prefix(
        &self,
        uri_prefix: &str,
        max_keys: usize,
    ) -> impl Future<Output = Result<Vec<String>, IoError>> + MaybeSend {
        let store = Arc::clone(&self.0);
        let prefix = uri_prefix.to_string();
        async move { store.list_prefix(&prefix, max_keys).await }
    }

    fn head_validator(&self, uri: &str) -> impl Future<Output = Option<String>> + MaybeSend {
        let store = Arc::clone(&self.0);
        let uri = uri.to_string();
        async move { store.head_validator(&uri).await }
    }

    fn head_validator_probe(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<crate::HeadProbe, IoError>> + MaybeSend {
        let store = Arc::clone(&self.0);
        let uri = uri.to_string();
        async move { store.head_validator_probe(&uri).await }
    }

    fn provider_mount_id(&self, uri: &str) -> Option<u64> {
        self.0.provider_mount_id(uri)
    }

    fn get_object_conditional(
        &self,
        uri: &str,
        max_bytes: usize,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<ConditionalBytes, IoError>> + MaybeSend {
        let store = Arc::clone(&self.0);
        let uri = uri.to_string();
        let validator = validator.cloned();
        async move {
            store
                .get_object_conditional(&uri, max_bytes, validator.as_ref())
                .await
        }
    }

    fn is_unchanged(
        &self,
        uri: &str,
        validator: &RemoteValidator,
    ) -> impl Future<Output = bool> + MaybeSend {
        let store = Arc::clone(&self.0);
        let uri = uri.to_string();
        let validator = validator.clone();
        async move { store.is_unchanged(&uri, &validator).await }
    }

    fn remote_cache_ttl(&self) -> Duration {
        self.0.remote_cache_ttl()
    }

    fn max_open_uris(&self) -> usize {
        self.0.max_open_uris()
    }

    fn is_local_fs(&self) -> bool {
        self.0.is_local_fs()
    }

    fn handles_custom_uri(&self, uri: &str) -> bool {
        self.0.handles_custom_uri(uri)
    }

    fn store_id(&self) -> u64 {
        self.0.store_id()
    }
}

#[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
mod tests {
    use super::DynByteStore;
    use crate::{ByteStore, ByteStoreExt, CogStore, IoError, MemoryByteStore, UrlAllowlist};

    #[tokio::test]
    async fn dyn_byte_store_wraps_middleware_stack() {
        let mem = MemoryByteStore::new();
        mem.insert("mem://ok/data.bin", b"0123456789abcdef".as_slice());
        mem.insert("mem://secret/data.bin", b"topsecret".as_slice());

        let stacked = mem
            .clone()
            .with_cache(4096)
            .with_allowlist(UrlAllowlist::new(vec!["mem://ok/".into()], false));
        let dyn_store = DynByteStore::new(stacked);

        let err = dyn_store
            .get_range("mem://secret/data.bin", 0, 9)
            .await
            .expect_err("allowlist must reject secret URI");
        assert!(matches!(err.root(), IoError::Forbidden(_)));
        assert_eq!(mem.requests(), 0);

        let r1 = dyn_store
            .get_range("mem://ok/data.bin", 4, 8)
            .await
            .expect("allowed range read");
        assert_eq!(&r1.bytes[..], b"456789ab");
        assert_eq!(mem.requests(), 1);

        // Second read hits middleware cache.
        let r2 = dyn_store
            .get_range("mem://ok/data.bin", 4, 8)
            .await
            .expect("cached range read");
        assert_eq!(&r2.bytes[..], b"456789ab");
        assert_eq!(mem.requests(), 1);
    }

    #[tokio::test]
    async fn cog_store_scheme_store_enforces_allowlist_and_caches_blocks() {
        let mem = MemoryByteStore::new();
        let tiff_bytes = cogzilla_tiff::fixture::GeoTiffBuilder::new(16, 16)
            .bounds([-10.0, 40.0, -9.0, 41.0])
            .build_f32_const(&[42.0]);
        mem.insert("mem://allowed/scene.tif", tiff_bytes.clone());
        mem.insert("mem://secret/scene.tif", tiff_bytes);

        // Invalid schemes & overriding `file` are rejected.
        assert!(matches!(
            CogStore::builder().register_scheme_store("", mem.clone()),
            Err(IoError::InvalidUri(_))
        ));
        assert!(matches!(
            CogStore::builder().register_scheme_store("file", mem.clone()),
            Err(IoError::InvalidUri(_))
        ));

        let store = CogStore::builder()
            .cache_mb(4)
            .allowlist(UrlAllowlist::new(vec!["mem://allowed/".into()], false))
            .register_scheme_store("mem", mem.clone())
            .expect("valid custom scheme")
            .build();

        // Allowlist blocks unauthorized URIs and traversal before touching MemoryByteStore.
        let forbidden = store
            .open_uri("mem://secret/scene.tif")
            .await
            .expect_err("must reject disallowed prefix");
        assert!(matches!(forbidden.root(), IoError::Forbidden(_)));
        let traversal = store
            .open_uri("mem://allowed/../secret/scene.tif")
            .await
            .expect_err("must reject traversal");
        assert!(matches!(traversal.root(), IoError::Forbidden(_)));
        assert_eq!(mem.requests(), 0);

        // Allowed URI opens cleanly and inherits CogStore's L1 block cache.
        let cog = store
            .open_uri("mem://allowed/scene.tif")
            .await
            .expect("open allowed mem:// COG");
        assert_eq!(cog.index.full_res().width, 16);
        let reqs_after_open = mem.requests();
        assert!(reqs_after_open >= 1);

        let blocks1 = store
            .get_blocks(&cog, 0, &[Some(0)])
            .await
            .expect("first block fetch");
        assert!(blocks1[0].is_some());
        let reqs_after_first_block = mem.requests();

        let blocks2 = store
            .get_blocks(&cog, 0, &[Some(0)])
            .await
            .expect("second block fetch should hit L1 cache");
        assert!(blocks2[0].is_some());
        assert_eq!(
            mem.requests(),
            reqs_after_first_block,
            "second block fetch must be served from CogStore L1 cache"
        );

        // Size & full-object fetch also route through the custom scheme store.
        let size = store
            .fetch_uri_size("mem://allowed/scene.tif")
            .await
            .expect("fetch_uri_size");
        assert!(size.is_some_and(|n| n > 0));
        let full = store
            .fetch_uri_bytes("mem://allowed/scene.tif", 1024 * 1024)
            .await
            .expect("fetch_uri_bytes");
        assert_eq!(Some(full.len() as u64), size);

        // head_uri_validator routes through custom scheme store without error.
        let _validator = store.head_uri_validator("mem://allowed/scene.tif").await;
        // Disallowed URI returns None from head_uri_validator without touching inner store.
        let before = mem.requests();
        assert_eq!(
            store.head_uri_validator("mem://secret/scene.tif").await,
            None
        );
        assert_eq!(mem.requests(), before);

        // CogStore::from_byte_store convenience one-liner works for arbitrary URIs.
        let fb = CogStore::from_byte_store(mem.clone(), 1 << 20);
        let fb_size = fb
            .fetch_uri_size("mem://allowed/scene.tif")
            .await
            .expect("from_byte_store fetch_uri_size");
        assert_eq!(fb_size, size);
    }
}
