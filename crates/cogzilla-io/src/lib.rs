#![warn(missing_debug_implementations, unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

//! `cogzilla-io`: async range-read storage backends (HTTP, S3, GCS, Azure, local),
//! request coalescing, adaptive concurrency limiting, and multi-tier byte/disk caching.
//!
//! ## Entry Points
//!
//! Most library callers only need a small surface of this crate:
//!
//! - [`ByteStore`] — target-portable async range-read trait implemented by [`MemoryByteStore`]
//!   everywhere, `FetchByteStore` on `wasm32`, and `CogStore` on native targets.
//! - [`MemoryByteStore`] — in-memory [`ByteStore`] for tests, embedded fixtures, and custom
//!   pipelines.
//! - `CogStore` & `CogStoreBuilder` *(native `native-io` feature)* — high-level COG/object store
//!   constructed via `CogStore::builder()` with URI allowlist enforcement, HTTP/S3/GCS/Azure +
//!   local `mmap` backends, adaptive AIMD concurrency limiting, cross-request range coalescing,
//!   and L1/L2/disk caching.
//! - [`OpenedCog`] — parsed COG handle holding the TIFF IFD index, cache validators, and
//!   [`OpenedCog::block_indices_for_window`] for mapping a pixel window `[x0..x1, y0..y1]` to
//!   TIFF tile/strip indices without manual tile-grid math.
//! - [`UrlAllowlist`] — prefix-based SSRF/path allowlist enforced on opens and HTTP redirects
//!   (configure explicit prefixes via `CogStoreBuilder::allowlist`).
//! - [`open_cog_with_store`] and [`fetch_cog_blocks_with_store`] — target-portable COG header
//!   parsing and block fetching over any [`ByteStore`].
//! - [`SingleflightBlockCache`] — concurrent singleflight LRU cache for decoded raster blocks.
//! - [`ByteBudget`] & [`SingleflightLruCache`] — lock-free, byte- or entry-bounded LRU eviction
//!   budget with sampled cold-first eviction and a two-pass thundering-herd bound, shared across block, disk,
//!   and metadata caches.
//!
//! # Where to Find Common Operations
//!
//! | Operation | Where to find it |
//! |---|---|
//! | Read byte ranges portably (in-memory, WASM, or native) | [`ByteStore`], [`MemoryByteStore`], [`ByteRange`], [`RangeResponse`], `FetchByteStore` *(on `wasm32`)* |
//! | Configure a cached native HTTP/S3/GCS/Azure/mmap store | `CogStore`, `CogStoreBuilder`, `CogSource` *(requires `native-io`)* |
//! | Open a COG and fetch decoded/raw blocks over any store | [`OpenedCog`], [`OpenedCog::block_indices_for_window`], [`open_cog_with_store`], [`fetch_cog_blocks_with_store`], [`ConditionalBytes`] |
//! | Classify conditional reads | [`classify_read`], [`ReadDecision`], [`ReadSpec`], [`PinPolicy`], [`RemoteValidator`], [`UriFreshness`] |
//! | Cache decoded/raw blocks in RAM or on disk with singleflight | [`SingleflightBlockCache`], [`RawBlockCache`], [`BlockKey`], [`ByteBudget`], [`SingleflightLruCache`], `DiskBlockCache`, `DiskCacheStats` *(requires `native-io`)* |
//! | Enforce SSRF URL allowlists and normalize local `file://` URIs | [`UrlAllowlist`], [`check_uri_allowed`], [`check_child_uri_allowed`], [`strip_file_uri_prefix`], [`is_remote_uri`], [`redact_http_url`] |
//! | Configure S3, GCS, and Azure Blob auth & URI parsing | `S3Config`, `GcsConfig`, `AzureConfig`, `parse_s3_uri`, `parse_gcs_uri`, `parse_azure_uri` *(requires `native-io`)* |
//! | Limit upstream concurrency, coalesce flights, and track wait time | `AimdLimiter`, `OriginLimiterPool`, `UpstreamWaitTracker`, `coalescer`, `retry` *(requires `native-io`)* |
//! | Inspect I/O errors and telemetry | [`IoError`], [`ErrorKind`], [`IoMetrics`], [`SyncMap`] |
//!
//! ## Runtime & Feature Gates
//!
//! With the default `native-io` feature enabled, async storage backends (`CogStore`, HTTP/S3/GCS/Azure
//! clients, retry backoff, and `DiskBlockCache::get`) require an active Tokio runtime with the
//! `rt-multi-thread`, `time`, and `io` drivers enabled (e.g. `#[tokio::main]` or
//! `tokio::runtime::Builder::new_multi_thread().enable_all()`).
//!
//! For `wasm32` targets, disable default features (`default-features = false`) so native Tokio,
//! filesystem, and reqwest dependencies are excluded in favor of [`ByteStore`] and `FetchByteStore`.
//!
//! When using `DiskBlockCache`, call `DiskBlockCache::flush()` during graceful shutdown to drain
//! all queued background `DiskBlockCache::put_async` writes to disk before process exit.
//!
//! # Examples
//!
//! Reading ranges from an in-memory [`ByteStore`]:
//!
//! ```
//! use cogzilla_io::{ByteStore, MemoryByteStore, NonLocalFileUriError, strip_file_uri_prefix};
//!
//! assert_eq!(strip_file_uri_prefix("file:///data/scene.tif"), Ok(Some("/data/scene.tif")));
//! assert_eq!(
//!     strip_file_uri_prefix("file://otherhost/data/scene.tif"),
//!     Err(NonLocalFileUriError)
//! );
//! assert_eq!(
//!     NonLocalFileUriError.to_string(),
//!     "non-local file:// URI host is not allowed"
//! );
//! # let boxed: Result<Option<&str>, Box<dyn std::error::Error>> =
//! #     (|| Ok(strip_file_uri_prefix("file://otherhost/data/scene.tif")?))();
//! # assert!(boxed.is_err());
//!
//! let store = MemoryByteStore::new();
//! store.insert("mem://scene.tif", b"II*\0hello".as_slice());
//! # #[cfg(feature = "native-io")]
//! # {
//! let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
//! let resp = rt.block_on(store.get_range("mem://scene.tif", 4, 5)).unwrap();
//! assert_eq!(&resp.bytes[..], b"hello");
//! # }
//! ```
//!
//! Configuring a native `CogStore` with `CogStoreBuilder`, an explicit [`UrlAllowlist`], and
//! fetching blocks for a pixel window via `CogStore::blocks_for_window`:
//!
//! ```no_run
//! # #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
//! # async fn example() -> Result<(), cogzilla_io::IoError> {
//! use cogzilla_io::{CogStore, PixelWindow, UrlAllowlist};
//!
//! let allowlist = UrlAllowlist::new(vec!["https://example.com/cogs/".into()], false);
//! let store = CogStore::builder()
//!     .cache_mb(128)
//!     .raw_cache_mb(64)
//!     .allowlist(allowlist)
//!     .range_coalescing(true)
//!     .build();
//!
//! let cog = store.open_uri("https://example.com/cogs/scene.tif").await?;
//! if let Some(window) = PixelWindow::new(0..512, 0..512) {
//!     let _blocks = store.blocks_for_window(&cog, 0, window).await?;
//! }
//! # Ok(())
//! # }
//! ```

// Every module except `backend` (which contains the single `Mmap::map` call) forbids `unsafe_code`,
// either via `#[forbid(unsafe_code)]` here or `#![forbid(unsafe_code)]` inside the module file.
#[forbid(unsafe_code)]
pub mod allowlist;
pub mod backend;
/// Default gap threshold (in KiB) for bridging adjacent byte-range reads across native and WASM
/// coalescers (`32 KiB`).
pub const DEFAULT_RANGE_GAP_KB: u64 = 32;

pub mod budget;
#[forbid(unsafe_code)]
pub mod byte_store;
pub mod cache;
#[forbid(unsafe_code)]
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod cloud;
#[forbid(unsafe_code)]
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod coalescer;
#[forbid(unsafe_code)]
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod disk_cache;
#[forbid(unsafe_code)]
pub mod env_parse;
#[forbid(unsafe_code)]
pub mod erased;
#[forbid(unsafe_code)]
pub mod error;
#[cfg(not(target_arch = "wasm32"))]
#[doc(hidden)]
pub mod fork_safe;
#[forbid(unsafe_code)]
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod limiter;
#[forbid(unsafe_code)]
pub mod middleware;
#[cfg(feature = "parquet")]
pub mod parquet_bridge;
#[forbid(unsafe_code)]
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod proj_grids;
#[forbid(unsafe_code)]
pub mod range_classify;
#[forbid(unsafe_code)]
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod retry;
#[forbid(unsafe_code)]
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod s3;
#[forbid(unsafe_code)]
pub mod store;
pub mod sync_map;
#[forbid(unsafe_code)]
#[cfg(all(
    feature = "native-io",
    not(target_arch = "wasm32"),
    any(test, feature = "test-util")
))]
pub mod test_http;
#[forbid(unsafe_code)]
#[cfg(all(
    feature = "native-io",
    not(target_arch = "wasm32"),
    any(test, feature = "test-util")
))]
pub mod test_store;
#[forbid(unsafe_code)]
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod upstream_wait;
#[forbid(unsafe_code)]
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
mod xml;

pub use bytes::Bytes;
pub use cogzilla_raster::{ByteRange, PixelWindow};

pub use allowlist::{
    ALLOWED_URL_PREFIXES_ENV, ALLOWLIST_RESOLVE_SYMLINKS_ENV, NonLocalFileUriError, UrlAllowlist,
    allowlist_enabled, check_child_uri_allowed, check_uri_allowed, is_local_or_non_remote_uri,
    is_remote_uri, strip_file_uri_prefix,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use backend::CogSource;
pub use backend::{
    CoalescedSpan, ErrorKind, IoError, IoMetrics, RangeResponse, RemoteValidator, TileByteReq,
    redact_http_url,
};
/// Implementation details shared by workspace adapters.
#[doc(hidden)]
pub mod internal {
    pub use crate::backend::{coalesce_ranges, resolve_local_or_reject_scheme};
    pub use crate::cache::InFlightGuard;
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub use crate::cloud::read_response_capped;
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub use crate::error::{find_forbidden_source, io_error_from_reqwest};
    pub use crate::error::{parse_content_range_total_str, validate_content_range_headers};
    pub use crate::store::{heavy_lane_permits, next_dataset_id};
    pub use cogzilla_rt::WorkingMemoryBudget;
}
pub use budget::{
    ByteBudget, EntryBudget, EpochFlight, EpochGate, EvictTarget, FlightLockGuard,
    FlightLockRegistry, SampledCandidates, SingleflightLruCache, SourceEpochGate,
    SourceFetchHandle, StampedMapEvictTarget,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use budget::{FlightClaim, StripedFlightOwner, StripedFlights, UnprobedFlightClaim};
pub use byte_store::{
    ByteStore, HeadProbe, MAX_BLOCKS_PER_REQUEST, MaybeSend, MaybeSync, MemoryByteStore,
    PinnedTailReader, ReadBudget, check_bytes_capped, slice_bytes_range, slice_bytes_suffix,
};
#[cfg(target_arch = "wasm32")]
pub use byte_store::{FetchByteStore, WebResponseStreamReader};
pub use cache::{
    BlockKey, BroadcastClaim, BroadcastFlight, FlightCell, FlightGuard, InFlightBlock,
    LookupResult, RawBlockCache, SingleflightBlockCache, SingleflightNotified, SingleflightNotify,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use cloud::{
    AzureConfig, AzureTarget, GcsConfig, GcsTokenCache, parse_azure_uri, parse_gcs_uri,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use coalescer::{
    BatchingBudget, DEFAULT_COALESCE_MS, DEFAULT_SERVER_COALESCE_MAX_MS,
    DEFAULT_SERVER_COALESCE_MS, MAX_COALESCE_MAX_MS, MAX_COALESCE_MS, RANGE_COALESCE_MAX_MS_ENV,
    RANGE_COALESCE_MS_ENV, current_batching_deadline, with_batching_budget,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use disk_cache::{DiskBlockCache, DiskCacheStats};
pub use erased::{DynByteStore, ErasedByteStore, IoBoxFuture};
pub use error::{UriFreshness, redact_urls_in_text};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use limiter::{
    AimdLimiter, AimdPermit, OriginLimiterPool, OriginPermitWaitSnapshot,
    UPSTREAM_PERMIT_WAIT_US_BOUNDS, UpstreamPermitTimeoutPhase, UpstreamPermitWaitOutcome,
    upstream_origin_key,
};
pub use middleware::{AllowlistStore, ByteStoreExt, CachedStore, CoalesceConfig, CoalescedStore};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use middleware::{DiskCachedStore, FreshnessPolicy, LimitedStore, Revision};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use proj_grids::{GridRange, PROJ_CDN_BASE, ProjGridStore};
pub use range_classify::{
    EofOutcome, PinPolicy, PublishHistory, ReadDecision, ReadShape, ReadSpec, ResponseHead,
    SpanExtent, SpanPhase, SpanProtocol, ValidatorHeaders, classify_read, resolve_span_extent,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use s3::{AwsCredentials, CredentialError, DynamicCredsCache, S3Config, parse_s3_uri};
pub use store::{
    CoarseBlockSample, ConditionalBytes, INITIAL_HEADER_FETCH_BYTES, OpenedCog,
    fetch_cog_blocks_with_store, ifd_has_alpha_or_mask, open_cog_from_header, open_cog_with_store,
    pick_strided_coords,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use store::{
    CogSourceVersion, CogStore, CogStoreBuilder, InvalidatedSource, InvalidationDelta,
};
pub use sync_map::SyncMap;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use upstream_wait::{
    UpstreamWaitGuard, UpstreamWaitObserver, UpstreamWaitTracker, current_upstream_wait_tracker,
    lock_tracking_upstream_wait, maybe_scope_upstream_wait, scope_upstream_wait,
    track_upstream_wait,
};

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
/// Task-local request cancellation shared by native HTTP handlers and their workers.
pub mod cancellation;

/// Return the active request probe or the inert standalone default.
pub fn current_cancel_probe() -> cogzilla_rt::work::CancelProbe {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    {
        cancellation::current_probe()
    }
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    {
        Default::default()
    }
}
