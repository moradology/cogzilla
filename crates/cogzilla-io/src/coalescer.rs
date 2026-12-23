//! Cross-request byte-range coalescer for remote blobstore COGs (`s3://`, `gs://`, `az://`, `https://`).
//!
//! Micro-batches remote block misses per source and validator over an adaptive per-origin window
//! (disabled by default), merges concurrent byte ranges through
//! `coalesce_ranges`, executes merged spans in parallel, and fans slices back via `oneshot`.
//!
//! - Zero overhead on local files, cache hits, and sparse/low-RTT origins (zero-alloc bypass).
//! - Tight burst-tail sliding debounce (`window / 2`, min `1.5 ms`, up to `max_window`) plus lazy
//!   cancel pruning on enqueue.
//! - 100% cancel-safe: dropping a caller's future drops its `oneshot::Receiver` cleanly.

pub(crate) mod batching;
mod flight;

use std::borrow::Cow;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tokio::time::Instant;

use batching::{
    BatchOwner, BatchRequest, ObjectFlights, OriginState, SpanBatcher, SparseBypassGuard,
};
use bytes::Bytes;
use flight::FlightState;
use tokio::sync::oneshot;

use crate::backend::{CogSource, IoError, RemoteValidator};
use crate::cache::RawBlockCache;
use crate::store::{GapStashContext, PhysicalBlockIndex, stash_gap_blocks_indexed};
use cogzilla_tiff::CogIndex;

pub const RANGE_COALESCE_MS_ENV: &str = "COGZILLA_RANGE_COALESCE_MS";
pub const RANGE_COALESCE_MAX_MS_ENV: &str = "COGZILLA_RANGE_COALESCE_MAX_MS";
pub const DEFAULT_COALESCE_MS: u64 = 0;
pub const DEFAULT_SERVER_COALESCE_MS: u64 = 3;
pub const DEFAULT_SERVER_COALESCE_MAX_MS: u64 = 10;
pub const MAX_COALESCE_MS: u64 = 25;
pub const MAX_COALESCE_MAX_MS: u64 = 50;

/// Absolute limit on intentional batching delay across cooperating schedulers.
#[derive(Clone, Copy, Debug)]
pub struct BatchingBudget(Instant);

tokio::task_local! { static BATCHING_BUDGET: BatchingBudget; }

impl BatchingBudget {
    pub fn already_batched() -> Self {
        Self(Instant::now())
    }

    pub fn deadline(deadline: Instant) -> Self {
        Self(deadline)
    }
}

/// Earliest intentional batching deadline in the current task.
pub fn current_batching_deadline() -> Option<Instant> {
    BATCHING_BUDGET.try_with(|budget| budget.0).ok()
}

/// Nested scopes can only shorten the caller's deadline.
pub async fn with_batching_budget<F: std::future::Future>(
    budget: BatchingBudget,
    fut: F,
) -> F::Output {
    let deadline = current_batching_deadline()
        .map(|outer| outer.min(budget.0))
        .unwrap_or(budget.0);
    BATCHING_BUDGET.scope(BatchingBudget(deadline), fut).await
}

const MAX_BUILDER_WINDOW: Duration = Duration::from_secs(60);

/// Optional IFD physical block table for opportunistic gap-block stashing into L2 `RawBlockCache`.
///
/// Shares `Arc<CogIndex>` and a lazily-built `Arc<PhysicalBlockIndex>` per IFD (zero array cloning).
#[derive(Clone)]
pub(crate) struct GapStashTarget {
    pub raw_cache: Arc<RawBlockCache>,
    pub raw_fetch: crate::budget::SourceFetchHandle<u64>,
    pub dataset_id: u64,
    pub ifd_idx: usize,
    pub decoded_block_bytes: usize,
    pub index: Arc<CogIndex>,
    pub phys_index: Arc<PhysicalBlockIndex>,
}

#[inline]
pub(crate) fn recv_coalesced(
    res: Result<Result<Bytes, Arc<IoError>>, oneshot::error::RecvError>,
) -> Result<Bytes, Arc<IoError>> {
    res.unwrap_or_else(|_| {
        Err(Arc::new(IoError::Fs(std::io::Error::other(
            "range coalescer batch task dropped",
        ))))
    })
}

/// Zero-allocation origin fingerprint (HTTP host[:port] or cloud endpoint+bucket/container).
fn origin_fingerprint(source: &CogSource) -> u64 {
    let mut h = ahash::AHasher::default();
    match source {
        CogSource::LocalFile { .. } => 0u8.hash(&mut h),
        CogSource::RemoteHttp { url, .. } => {
            1u8.hash(&mut h);
            let rest = url.split_once("://").map_or(url.as_str(), |(_, r)| r);
            rest.split('/').next().unwrap_or(rest).hash(&mut h);
        }
        CogSource::RemoteS3 { bucket, s3_cfg, .. } => {
            (2u8, s3_cfg.endpoint_url.as_deref(), bucket.as_str()).hash(&mut h);
        }
        CogSource::RemoteGcs { bucket, cfg, .. } => {
            (3u8, cfg.endpoint.as_str(), bucket.as_str()).hash(&mut h);
        }
        CogSource::RemoteAzure { target, cfg, .. } => {
            (
                4u8,
                cfg.endpoint_override.as_deref(),
                target.account.as_str(),
                target.container.as_str(),
            )
                .hash(&mut h);
        }
        CogSource::Custom { store, uri } => {
            let scheme = uri.split_once("://").map_or("", |(s, _)| s);
            let ptr = Arc::as_ptr(store) as *const () as usize;
            (5u8, store.store_id(), ptr, scheme).hash(&mut h);
        }
    }
    h.finish()
}

/// What a batch's GETs read from, and which caches keep the gap blocks they bridge.
struct BatchTarget {
    source: CogSource,
    gap_stashes: Vec<GapStashTarget>,
}

// Equality compares the complete locator. Hash collisions therefore cannot join batches.
// Source handles in a pending batch keep the local file and its address alive.
#[derive(Clone, PartialEq, Eq, Hash)]
enum ObjectKey {
    Local(usize),
    Http(String),
    S3(Option<String>, String, String),
    Gcs(String, String, String),
    Azure(Option<String>, String, String, String),
    Custom(u64, usize, String),
}

impl From<&CogSource> for ObjectKey {
    fn from(source: &CogSource) -> Self {
        match source {
            CogSource::LocalFile { file, .. } => Self::Local(Arc::as_ptr(file) as usize),
            CogSource::RemoteHttp { url, .. } => Self::Http(url.clone()),
            CogSource::RemoteS3 {
                bucket,
                key,
                s3_cfg,
                ..
            } => Self::S3(s3_cfg.endpoint_url.clone(), bucket.clone(), key.clone()),
            CogSource::RemoteGcs {
                bucket, key, cfg, ..
            } => Self::Gcs(cfg.endpoint.clone(), bucket.clone(), key.clone()),
            CogSource::RemoteAzure { target, cfg, .. } => Self::Azure(
                cfg.endpoint_override.clone(),
                target.account.clone(),
                target.container.clone(),
                target.blob.clone(),
            ),
            CogSource::Custom { uri, store } => {
                let ptr = Arc::as_ptr(store) as *const () as usize;
                Self::Custom(store.store_id(), ptr, uri.clone())
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum BatchKind {
    /// Indexed TIFF blocks of one source: every requested byte must be present or return
    /// `NeedMoreBytes`.
    Indexed(u64),
    /// Generic URI reads: EOF-aware slicing via `byte_store::slice_coalesced_span_item`.
    Uri,
}

struct BatchOptions {
    kind: BatchKind,
    gap_stash: Option<GapStashTarget>,
    span_concurrency: usize,
}

// Reconfigured CogStore clones still sample the same invalidation epoch. Old
// flights remain available to existing waiters until their final GET completes.
type GenerationKey = (u64, ObjectKey);

pub struct RemoteRangeCoalescer {
    batcher: Arc<SpanBatcher<FlightState>>,
    invalidation_epoch: Arc<AtomicU64>,
}

impl std::fmt::Debug for RemoteRangeCoalescer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemoteRangeCoalescer")
            .field("window", &self.batcher.window)
            .field("max_window", &self.batcher.max_window)
            .field("adaptive", &self.batcher.adaptive.enabled)
            .field("gap_threshold", &self.batcher.gap_threshold)
            .field("max_span_bytes", &self.batcher.max_span_bytes)
            .field("pending_datasets", &self.batcher.pending_len())
            .finish_non_exhaustive()
    }
}

impl RemoteRangeCoalescer {
    pub fn from_env(gap_threshold: u64, max_span_bytes: u64) -> Self {
        Self::from_lookup(&|k| std::env::var(k).ok(), gap_threshold, max_span_bytes)
    }

    pub fn from_lookup(
        get: &dyn Fn(&str) -> Option<String>,
        gap_threshold: u64,
        max_span_bytes: u64,
    ) -> Self {
        let ms = get(RANGE_COALESCE_MS_ENV)
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_COALESCE_MS)
            .min(MAX_COALESCE_MS);
        if ms == 0 {
            return Self::new(Duration::ZERO, gap_threshold, max_span_bytes);
        }
        let max_ms = get(RANGE_COALESCE_MAX_MS_ENV)
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_SERVER_COALESCE_MAX_MS)
            .clamp(ms, MAX_COALESCE_MAX_MS);
        Self::new_adaptive(
            Duration::from_millis(ms),
            Duration::from_millis(max_ms),
            gap_threshold,
            max_span_bytes,
        )
    }

    pub fn new(window: Duration, gap_threshold: u64, max_span_bytes: u64) -> Self {
        Self::with_windows(window, window, gap_threshold, max_span_bytes, false)
    }

    pub fn new_adaptive(
        window: Duration,
        max_window: Duration,
        gap_threshold: u64,
        max_span_bytes: u64,
    ) -> Self {
        if window.is_zero() {
            return Self::new(Duration::ZERO, gap_threshold, max_span_bytes);
        }
        Self::with_windows(window, max_window, gap_threshold, max_span_bytes, true)
    }

    fn with_windows(
        window: Duration,
        max_window: Duration,
        gap_threshold: u64,
        max_span_bytes: u64,
        adaptive: bool,
    ) -> Self {
        Self {
            batcher: SpanBatcher::new(
                window.min(MAX_BUILDER_WINDOW),
                max_window.min(MAX_BUILDER_WINDOW),
                gap_threshold,
                max_span_bytes,
                adaptive,
            ),
            invalidation_epoch: Default::default(),
        }
    }

    #[cfg(test)]
    pub(crate) fn pending_len(&self) -> usize {
        self.batcher.pending_len()
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        !self.batcher.window.is_zero()
    }

    #[inline]
    pub fn gap_threshold(&self) -> u64 {
        self.batcher.gap_threshold
    }

    #[inline]
    pub fn max_span_bytes(&self) -> u64 {
        self.batcher.max_span_bytes
    }

    pub(crate) fn with_invalidation_epoch(mut self, epoch: Arc<AtomicU64>) -> Self {
        self.invalidation_epoch = epoch;
        self
    }

    fn generation_key(&self, source: &CogSource) -> GenerationKey {
        (
            self.invalidation_epoch.load(Ordering::Acquire),
            ObjectKey::from(source),
        )
    }

    fn object_flights(&self, source: &CogSource) -> Arc<ObjectFlights<FlightState>> {
        self.batcher.object_flights(self.generation_key(source))
    }

    /// [`batching::AdaptiveState::try_bypass_sparse`] for `ranges` of `source`.
    pub(crate) fn try_bypass_sparse(
        &self,
        source: &CogSource,
        validator: Option<&RemoteValidator>,
        ranges: impl Iterator<Item = (u64, u32)>,
    ) -> Result<SparseBypassGuard, Option<Arc<OriginState>>> {
        let objects = &self.batcher.objects;
        self.batcher.adaptive.try_bypass_sparse(
            || origin_fingerprint(source),
            || {
                !objects.is_empty()
                    && objects
                        .get(&self.generation_key(source))
                        .and_then(|v| v.upgrade())
                        .is_some_and(|object| object.covers_any(validator, ranges))
            },
        )
    }

    #[cfg(test)]
    pub(crate) async fn fetch_ranges(
        &self,
        source_id: u64,
        source: CogSource,
        validator: Option<RemoteValidator>,
        ranges: &[(u64, u32)],
        gap_stash: Option<GapStashTarget>,
    ) -> Vec<Result<Bytes, Arc<IoError>>> {
        let receivers =
            self.fetch_ranges_streaming(source_id, source, validator, ranges, gap_stash, None);
        let mut out = Vec::with_capacity(receivers.len());
        for rx in receivers {
            out.push(recv_coalesced(rx.await));
        }
        out
    }

    pub(crate) fn fetch_ranges_streaming(
        &self,
        source_id: u64,
        source: CogSource,
        validator: Option<RemoteValidator>,
        ranges: &[(u64, u32)],
        gap_stash: Option<GapStashTarget>,
        origin: Option<Arc<OriginState>>,
    ) -> Vec<oneshot::Receiver<Result<Bytes, Arc<IoError>>>> {
        let options = BatchOptions {
            kind: BatchKind::Indexed(source_id),
            gap_stash,
            span_concurrency: usize::MAX,
        };
        self.enqueue_ranges(options, source, validator, ranges, origin)
    }

    pub(crate) async fn fetch_uri_ranges(
        &self,
        source: CogSource,
        validator: Option<RemoteValidator>,
        ranges: &[(u64, u32)],
        max_concurrency: Option<usize>,
        origin: Option<Arc<OriginState>>,
    ) -> Result<Vec<Bytes>, Arc<IoError>> {
        let limit = max_concurrency.unwrap_or(8).max(1);
        // A small caller cannot exceed its own limit, even if its neighbours
        // dispatch concurrently. Larger callers bound the merged wire wave.
        let options = BatchOptions {
            kind: BatchKind::Uri,
            gap_stash: None,
            span_concurrency: if ranges.len() > limit {
                limit
            } else {
                usize::MAX
            },
        };
        let receivers = self.enqueue_ranges(options, source, validator, ranges, origin);
        use futures_util::stream::{FuturesUnordered, StreamExt};
        let mut out = vec![Bytes::new(); receivers.len()];
        let mut pending: FuturesUnordered<_> = receivers
            .into_iter()
            .enumerate()
            .map(|(slot, rx)| async move { (slot, recv_coalesced(rx.await)) })
            .collect();
        let _upstream_wait = crate::upstream_wait::track_upstream_wait();
        while let Some((slot, result)) = pending.next().await {
            out[slot] = result?;
        }
        Ok(out)
    }

    fn enqueue_ranges(
        &self,
        options: BatchOptions,
        source: CogSource,
        validator: Option<RemoteValidator>,
        ranges: &[(u64, u32)],
        origin_hint: Option<Arc<OriginState>>,
    ) -> Vec<oneshot::Receiver<Result<Bytes, Arc<IoError>>>> {
        let BatchOptions {
            kind,
            gap_stash,
            span_concurrency,
        } = options;
        if ranges.is_empty() {
            return Vec::new();
        }

        let object = self.object_flights(&source);
        let origin = origin_hint.or_else(|| {
            self.batcher
                .adaptive
                .origin_state(|| origin_fingerprint(&source))
        });
        let request = BatchRequest {
            kind,
            target: BatchTarget {
                source,
                gap_stashes: Vec::new(),
            },
            validator,
            ranges,
            span_concurrency,
            origin,
        };
        let (receivers, owner) = self.batcher.enqueue(object, request, |target| {
            if let Some(gs) = gap_stash
                && !target.gap_stashes.iter().any(|existing| {
                    existing.dataset_id == gs.dataset_id && existing.ifd_idx == gs.ifd_idx
                })
            {
                target.gap_stashes.push(gs);
            }
        });
        if let Some(owner) = owner {
            tokio::spawn(execute_batch(owner));
        }
        receivers
    }
}

async fn execute_batch(mut owner: BatchOwner<FlightState>) {
    owner.wait().await;
    let Some((target, wave)) = owner.promote() else {
        return;
    };
    let BatchTarget {
        source,
        gap_stashes,
    } = &target;
    wave.run(|span, flight| async move {
        let fetch = source.fetch_range_observed(
            span.start,
            span.end,
            flight.validator.as_ref(),
            Some(flight.as_ref()),
        );
        let res = tokio::select! {
            biased;
            () = std::future::poll_fn(|cx| flight.poll_cancelled(cx)) => return false,
            res = fetch => res,
        };
        let ok = res.is_ok();
        if let Ok(response) = &res
            && span.items.len() > 1
        {
            for stash in gap_stashes {
                stash_gap_blocks(stash, &span, &response.bytes);
            }
        }
        flight.finish(source, res);
        ok
    })
    .await;
}

fn source_display_uri(source: &CogSource) -> Cow<'_, str> {
    match source {
        CogSource::LocalFile { .. } => Cow::Borrowed("local-file"),
        CogSource::RemoteHttp { url, .. } => Cow::Borrowed(url.as_str()),
        CogSource::RemoteS3 { bucket, key, .. } => Cow::Owned(format!("s3://{bucket}/{key}")),
        CogSource::RemoteGcs { bucket, key, .. } => Cow::Owned(format!("gs://{bucket}/{key}")),
        CogSource::RemoteAzure { target, .. } => {
            Cow::Owned(format!("az://{}/{}", target.container, target.blob))
        }
        CogSource::Custom { uri, .. } => Cow::Borrowed(uri.as_str()),
    }
}

fn stash_gap_blocks(gs: &GapStashTarget, span: &crate::backend::CoalescedSpan, data: &Bytes) {
    let Some(ifd) = gs.index.ifds.get(gs.ifd_idx) else {
        return;
    };
    let ctx = GapStashContext {
        raw_cache: &gs.raw_cache,
        raw_fetch: &gs.raw_fetch,
        dataset_id: gs.dataset_id,
        ifd_idx: gs.ifd_idx,
        decoded_block_bytes: gs.decoded_block_bytes,
        tile_offsets: &ifd.tile_offsets,
        tile_byte_counts: &ifd.tile_byte_counts,
        phys_index: &gs.phys_index,
    };
    stash_gap_blocks_indexed(&ctx, span, data);
}

#[cfg(test)]
mod tests;
