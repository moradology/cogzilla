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

mod flight;

use std::borrow::Cow;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;
use tokio::time::Instant;

use bytes::Bytes;
use dashmap::DashMap;
use dashmap::mapref::entry::Entry;
use flight::SpanFlight;
use parking_lot::Mutex;
use tokio::sync::{Notify, oneshot};

use crate::backend::{CogSource, IoError, RemoteValidator, TileByteReq, coalesce_ranges};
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

const FLUSH_ITEM_THRESHOLD: usize = 64;
const FLUSH_BYTE_THRESHOLD: u64 = 16 * 1024 * 1024;
const SPARSE_IDLE_US: u64 = 20_000;
const LOW_RTT_US: u64 = 6_000;
const MIN_BURST_IDLE_US: u64 = 1_500;
const COLD_SPAN_CAP_BYTES: u64 = 2 * 1024 * 1024;
const MAX_TRACKED_ORIGINS: usize = 256;
const MAX_BUILDER_WINDOW: Duration = Duration::from_secs(60);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RangeSliceMode {
    /// Indexed TIFF blocks: every requested byte must be present or return `NeedMoreBytes`.
    Exact,
    /// Generic URI reads: EOF-aware slicing via `byte_store::slice_coalesced_span_item`.
    EofAware,
}

struct PendingItem {
    mode: RangeSliceMode,
    offset: u64,
    len: u32,
    tx: oneshot::Sender<Result<Bytes, Arc<IoError>>>,
}

/// Optional IFD physical block table for opportunistic gap-block stashing into L2 `RawBlockCache`.
///
/// Shares `Arc<CogIndex>` and a lazily-built `Arc<PhysicalBlockIndex>` per IFD (zero array cloning).
#[derive(Clone)]
pub(crate) struct GapStashTarget {
    pub raw_cache: Arc<RawBlockCache>,
    pub raw_cache_epoch: u64,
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

/// Lock-free per-origin adaptive telemetry (4 atomics, zero mutexes on hot path).
#[derive(Default)]
struct OriginState {
    last_enqueue_us: AtomicU64,
    ewma_rtt_us: AtomicU64,
    solo_streak: AtomicU32,
    pending_batches: AtomicU32,
}

impl OriginState {
    #[inline]
    fn record_rtt(&self, elapsed: Duration) {
        let sample = (elapsed.as_micros() as u64).max(1);
        let prev = self.ewma_rtt_us.load(Ordering::Relaxed);
        let next = if prev == 0 {
            sample
        } else {
            prev.saturating_add(sample) / 2
        };
        self.ewma_rtt_us.store(next, Ordering::Relaxed);
    }

    #[inline]
    fn record_batch(&self, enqueue_us: u64, callers: usize, pruned_cancelled: usize, any_ok: bool) {
        if callers > 1 || pruned_cancelled > 0 {
            self.solo_streak.store(0, Ordering::Relaxed);
        } else if any_ok && self.last_enqueue_us.load(Ordering::Relaxed) == enqueue_us {
            let cur = self.solo_streak.load(Ordering::Relaxed);
            if cur < 16 {
                self.solo_streak.store(cur + 1, Ordering::Relaxed);
            }
        }
    }
}

struct AdaptiveState {
    enabled: bool,
    epoch: Instant,
    origins: parking_lot::RwLock<ahash::AHashMap<u64, Arc<OriginState>>>,
}

impl AdaptiveState {
    fn new(enabled: bool) -> Self {
        Self {
            enabled,
            epoch: Instant::now(),
            origins: Default::default(),
        }
    }

    #[inline]
    fn now_us(&self) -> u64 {
        (Instant::now()
            .saturating_duration_since(self.epoch)
            .as_micros() as u64)
            .max(1)
    }

    fn origin_state(&self, source: &CogSource) -> Option<Arc<OriginState>> {
        let fp = origin_fingerprint(source);
        if let Some(existing) = self.origins.read().get(&fp) {
            return Some(Arc::clone(existing));
        }
        let mut origins = self.origins.write();
        if origins.len() >= MAX_TRACKED_ORIGINS && !origins.contains_key(&fp) {
            let oldest = origins
                .iter()
                .filter(|(_, state)| {
                    state.pending_batches.load(Ordering::Acquire) == 0
                        && Arc::strong_count(state) == 1
                })
                .min_by_key(|(_, state)| state.last_enqueue_us.load(Ordering::Relaxed))
                .map(|(&key, _)| key)?;
            origins.remove(&oldest);
        }
        Some(Arc::clone(origins.entry(fp).or_default()))
    }
}

/// Opaque per-origin handle passed from [`RemoteRangeCoalescer::try_bypass_sparse`] into
/// [`RemoteRangeCoalescer::fetch_ranges_streaming`] to avoid a redundant origin lookup.
pub(crate) struct OriginHandle(Arc<OriginState>);

pub(crate) struct SparseBypassGuard {
    origin: Arc<OriginState>,
    enqueue_us: u64,
    started_at: Instant,
}

impl SparseBypassGuard {
    #[inline]
    pub(crate) fn finish_ok(self) {
        self.origin.record_rtt(self.started_at.elapsed());
        self.origin.record_batch(self.enqueue_us, 1, 0, true);
    }
}

struct PendingBatch {
    source: CogSource,
    validator: Option<RemoteValidator>,
    items: Vec<PendingItem>,
    total_bytes: u64,
    span_concurrency: usize,
    callers: usize,
    pruned_at_enqueue: usize,
    enqueue_us: u64,
    deadline: Arc<Mutex<Instant>>,
    hard_deadline: Instant,
    origin: Option<Arc<OriginState>>,
    flush_notify: Arc<Notify>,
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
    Indexed(u64),
    Uri,
}

impl BatchKind {
    fn slice_mode(self) -> RangeSliceMode {
        match self {
            Self::Indexed(_) => RangeSliceMode::Exact,
            Self::Uri => RangeSliceMode::EofAware,
        }
    }
}

struct BatchOptions {
    kind: BatchKind,
    gap_stash: Option<GapStashTarget>,
    span_concurrency: usize,
}

// Reconfigured CogStore clones still sample the same invalidation epoch. Old
// flights remain available to existing waiters until their final GET completes.
type GenerationKey = (u64, ObjectKey);
type ObjectRegistry = DashMap<GenerationKey, Weak<ObjectFlights>, ahash::RandomState>;

struct ObjectFlights {
    registry: Arc<ObjectRegistry>,
    key: GenerationKey,
    spans: Mutex<Vec<Weak<SpanFlight>>>,
}

impl Drop for ObjectFlights {
    fn drop(&mut self) {
        self.registry
            .remove_if(&self.key, |_, weak| std::ptr::eq(weak.as_ptr(), self));
    }
}

type BatchKey = (usize, Option<RemoteValidator>, BatchKind);
type PendingBatchMap = DashMap<BatchKey, PendingBatch, ahash::RandomState>;

/// Owns a newly installed [`PendingBatch`] from before `tokio::spawn` until `take_batch()`.
/// If the flusher task is dropped before taking its batch (e.g. runtime teardown before first
/// poll or mid-window), `Drop` detaches the batch, closes all oneshot senders so surviving
/// receivers wake immediately, and prunes the idle dataset slot (#1660).
struct BatchOwnerGuard {
    pending: Arc<PendingBatchMap>,
    key: Option<BatchKey>,
    notify: Arc<Notify>,
    origin: Option<Arc<OriginState>>,
}

impl BatchOwnerGuard {
    fn take_batch(&mut self) -> Option<PendingBatch> {
        let key = self.key.take()?;
        if let Some(origin) = self.origin.take() {
            origin.pending_batches.fetch_sub(1, Ordering::Release);
        }
        self.pending
            .remove_if(&key, |_, batch| {
                Arc::ptr_eq(&batch.flush_notify, &self.notify)
            })
            .map(|(_, batch)| batch)
    }
}

impl Drop for BatchOwnerGuard {
    fn drop(&mut self) {
        drop(self.take_batch());
    }
}

pub struct RemoteRangeCoalescer {
    window: Duration,
    max_window: Duration,
    gap_threshold: u64,
    max_span_bytes: u64,
    pending: Arc<PendingBatchMap>,
    objects: Arc<ObjectRegistry>,
    invalidation_epoch: Arc<AtomicU64>,
    adaptive: Arc<AdaptiveState>,
}

impl std::fmt::Debug for RemoteRangeCoalescer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemoteRangeCoalescer")
            .field("window", &self.window)
            .field("max_window", &self.max_window)
            .field("adaptive", &self.adaptive.enabled)
            .field("gap_threshold", &self.gap_threshold)
            .field("max_span_bytes", &self.max_span_bytes)
            .field("pending_datasets", &self.pending.len())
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
        let window = window.min(MAX_BUILDER_WINDOW);
        Self {
            window,
            max_window: window,
            gap_threshold,
            max_span_bytes,
            pending: Arc::new(DashMap::with_hasher(ahash::RandomState::new())),
            objects: Default::default(),
            invalidation_epoch: Default::default(),
            adaptive: Arc::new(AdaptiveState::new(false)),
        }
    }

    pub fn new_adaptive(
        window: Duration,
        max_window: Duration,
        gap_threshold: u64,
        max_span_bytes: u64,
    ) -> Self {
        let window = window.min(MAX_BUILDER_WINDOW);
        if window.is_zero() {
            return Self::new(Duration::ZERO, gap_threshold, max_span_bytes);
        }
        Self {
            window,
            max_window: max_window.min(MAX_BUILDER_WINDOW).max(window),
            gap_threshold,
            max_span_bytes,
            pending: Arc::new(DashMap::with_hasher(ahash::RandomState::new())),
            objects: Default::default(),
            invalidation_epoch: Default::default(),
            adaptive: Arc::new(AdaptiveState::new(true)),
        }
    }

    #[cfg(test)]
    pub(crate) fn pending_len(&self) -> usize {
        self.pending.len()
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        !self.window.is_zero()
    }

    #[inline]
    pub fn gap_threshold(&self) -> u64 {
        self.gap_threshold
    }

    #[inline]
    pub fn max_span_bytes(&self) -> u64 {
        self.max_span_bytes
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

    fn object_flights(&self, source: &CogSource) -> Arc<ObjectFlights> {
        let key = self.generation_key(source);
        let mut entry = self.objects.entry(key.clone()).or_default();
        if let Some(object) = entry.upgrade() {
            return object;
        }
        let object = Arc::new(ObjectFlights {
            registry: self.objects.clone(),
            key,
            spans: Default::default(),
        });
        *entry = Arc::downgrade(&object);
        object
    }

    /// Bypass check for sparse single-tile streams and low-RTT VPC origins.
    ///
    /// Returns `Ok(SparseBypassGuard)` when the caller should run its direct parallel path at 0 ms
    /// wait, or `Err(Option<OriginHandle>)` carrying the resolved origin state for `enqueue_ranges`
    /// so the coalescing path avoids a second origin lookup.
    pub(crate) fn try_bypass_sparse(
        &self,
        source: &CogSource,
        validator: Option<&RemoteValidator>,
        mut ranges: impl Iterator<Item = (u64, u32)>,
    ) -> Result<SparseBypassGuard, Option<OriginHandle>> {
        if !self.adaptive.enabled {
            return Err(None);
        }
        let origin = self.adaptive.origin_state(source).ok_or(None)?;
        let now_us = self.adaptive.now_us();
        let prev_us = origin.last_enqueue_us.swap(now_us, Ordering::Relaxed);
        let gap_us = if prev_us == 0 {
            u64::MAX
        } else {
            now_us.saturating_sub(prev_us)
        };
        let pending = origin.pending_batches.load(Ordering::Acquire);
        let solo = origin.solo_streak.load(Ordering::Relaxed);
        let rtt_us = origin.ewma_rtt_us.load(Ordering::Relaxed);
        if pending == 0
            && gap_us >= SPARSE_IDLE_US
            && (solo >= 1 || (rtt_us > 0 && rtt_us < LOW_RTT_US))
        {
            if !self.objects.is_empty()
                && let Some(object) = self
                    .objects
                    .get(&self.generation_key(source))
                    .and_then(|v| v.upgrade())
                && {
                    let spans = object.spans.lock();
                    ranges.any(|(offset, len)| {
                        spans
                            .iter()
                            .filter_map(Weak::upgrade)
                            .any(|flight| flight.covers(offset, len, validator))
                    })
                }
            {
                return Err(Some(OriginHandle(origin)));
            }
            Ok(SparseBypassGuard {
                origin,
                enqueue_us: now_us,
                started_at: Instant::now(),
            })
        } else {
            Err(Some(OriginHandle(origin)))
        }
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
        origin: Option<OriginHandle>,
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
        origin: Option<OriginHandle>,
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
        origin_hint: Option<OriginHandle>,
    ) -> Vec<oneshot::Receiver<Result<Bytes, Arc<IoError>>>> {
        let BatchOptions {
            kind,
            gap_stash,
            span_concurrency,
        } = options;
        if ranges.is_empty() {
            return Vec::new();
        }

        let mut receivers = Vec::with_capacity(ranges.len());
        let mut new_items = Vec::with_capacity(ranges.len());
        let mut added_bytes = 0u64;
        let object = self.object_flights(&source);
        let mut spans = object.spans.lock();
        spans.retain(|weak| weak.strong_count() > 0);
        for &(offset, len) in ranges {
            let (tx, rx) = oneshot::channel();
            receivers.push(rx);
            let item = PendingItem {
                offset,
                len,
                mode: kind.slice_mode(),
                tx,
            };
            if let Some(item) = attach_to_active(&spans, item, validator.as_ref()) {
                new_items.push(item);
                added_bytes = added_bytes.saturating_add(u64::from(len));
            }
        }
        if new_items.is_empty() {
            return receivers;
        }

        let origin = origin_hint
            .map(|handle| handle.0)
            .or_else(|| self.adaptive.origin_state(&source));
        let now_us = self.adaptive.now_us();
        if let Some(ref origin) = origin {
            origin.last_enqueue_us.store(now_us, Ordering::Relaxed);
        }

        let window_us = self.window.as_micros() as u64;
        let burst_idle_us = (window_us / 2).max(MIN_BURST_IDLE_US).min(window_us);
        let adaptive_sliding = self.adaptive.enabled && self.max_window > self.window;

        let now = Instant::now();
        let budget = current_batching_deadline().unwrap_or(now + self.max_window);
        let span_limit = effective_span_limit(
            self.max_span_bytes,
            self.adaptive.enabled,
            origin.as_deref(),
        );

        let key = (Arc::as_ptr(&object) as usize, validator.clone(), kind);
        let spawn_flusher = match self.pending.entry(key.clone()) {
            Entry::Occupied(mut entry) => {
                let batch = entry.get_mut();
                // Lazily prune cancelled callers so pan-cancel churn cannot inflate bytes or spans.
                let before = batch.items.len();
                batch.items.retain(|it| !it.tx.is_closed());
                if batch.items.len() != before {
                    batch.pruned_at_enqueue += before - batch.items.len();
                    batch.total_bytes = batch.items.iter().map(|it| it.len as u64).sum();
                    if batch.items.is_empty() {
                        batch.callers = 0;
                    }
                }
                batch.span_concurrency = batch.span_concurrency.min(span_concurrency);
                batch.callers = batch.callers.saturating_add(1);
                batch.enqueue_us = now_us;
                let old_count = batch.items.len();
                batch.items.extend(new_items);
                batch.total_bytes = batch.total_bytes.saturating_add(added_bytes);
                if let Some(gs) = gap_stash
                    && !batch.gap_stashes.iter().any(|existing| {
                        existing.dataset_id == gs.dataset_id && existing.ifd_idx == gs.ifd_idx
                    })
                {
                    batch.gap_stashes.push(gs);
                }
                let (flush, merge) = classify_arrival(
                    &batch.items,
                    old_count,
                    batch.total_bytes,
                    self.gap_threshold,
                    span_limit,
                );
                batch.hard_deadline = batch.hard_deadline.min(budget);
                let mut deadline = batch.deadline.lock();
                let next = if flush || *deadline <= now {
                    now
                } else if adaptive_sliding && merge {
                    (*deadline).max(now + Duration::from_micros(burst_idle_us))
                } else {
                    *deadline
                }
                .min(batch.hard_deadline);
                if next < *deadline {
                    batch.flush_notify.notify_one();
                }
                *deadline = next;
                None
            }
            Entry::Vacant(entry) => {
                let notify = Arc::new(Notify::new());
                let hard_deadline = budget.min(now + self.max_window);
                let (flush, _) =
                    classify_arrival(&new_items, 0, added_bytes, self.gap_threshold, span_limit);
                let until = if flush {
                    now
                } else {
                    (now + self.window).min(hard_deadline)
                };
                let deadline = Arc::new(Mutex::new(until));
                if let Some(ref origin) = origin {
                    origin.pending_batches.fetch_add(1, Ordering::Release);
                }
                entry.insert(PendingBatch {
                    source,
                    validator,
                    items: new_items,
                    total_bytes: added_bytes,
                    span_concurrency,
                    callers: 1,
                    pruned_at_enqueue: 0,
                    enqueue_us: now_us,
                    deadline: deadline.clone(),
                    hard_deadline,
                    origin: origin.clone(),
                    flush_notify: notify.clone(),
                    gap_stashes: gap_stash.into_iter().collect(),
                });
                Some((notify, deadline))
            }
        };

        drop(spans);

        if let Some((notify, deadline)) = spawn_flusher {
            let gap = self.gap_threshold;
            let max_span = self.max_span_bytes;
            let adaptive = self.adaptive.clone();
            // Arm the owner guard *before* spawning so even a never-polled task dropped during
            // runtime teardown detaches its batch and wakes surviving receivers (#1660).
            let owner_guard = BatchOwnerGuard {
                pending: self.pending.clone(),
                key: Some(key),
                notify,
                origin,
            };
            tokio::spawn(async move {
                loop {
                    let until = *deadline.lock();
                    if until <= Instant::now() {
                        break;
                    }
                    tokio::select! {
                        _ = owner_guard.notify.notified() => {},
                        _ = tokio::time::sleep_until(until) => {},
                    }
                }
                execute_batch(owner_guard, object, gap, max_span, adaptive.enabled).await;
            });
        }

        receivers
    }
}

fn attach_to_active(
    spans: &[Weak<SpanFlight>],
    mut item: PendingItem,
    validator: Option<&RemoteValidator>,
) -> Option<PendingItem> {
    for flight in spans.iter().filter_map(Weak::upgrade) {
        if flight.covers(item.offset, item.len, validator) {
            match flight.attach(item) {
                Ok(()) => return None,
                Err(returned) => item = returned,
            }
        }
    }
    Some(item)
}

fn effective_span_limit(max_span: u64, adaptive: bool, origin: Option<&OriginState>) -> u64 {
    if adaptive && origin.is_some_and(|o| o.ewma_rtt_us.load(Ordering::Relaxed) == 0) {
        max_span.min(COLD_SPAN_CAP_BYTES)
    } else {
        max_span
    }
}

/// Use the wire planner so gaps, overlaps and the span cap match dispatch exactly.
fn classify_arrival(
    items: &[PendingItem],
    old_count: usize,
    bytes: u64,
    gap: u64,
    limit: u64,
) -> (bool, bool) {
    if items.len() >= FLUSH_ITEM_THRESHOLD || bytes >= FLUSH_BYTE_THRESHOLD {
        return (true, false);
    }
    if let [item] = items {
        return (u64::from(item.len) >= limit, false);
    }
    let reqs = items
        .iter()
        .enumerate()
        .map(|(slot, item)| TileByteReq {
            slot,
            offset: item.offset,
            len: item.len,
        })
        .collect();
    let spans = coalesce_ranges(reqs, gap, limit);
    let saturated = spans.iter().any(|span| span.end - span.start >= limit);
    let merge = spans.iter().any(|span| {
        span.items.iter().any(|r| r.slot < old_count)
            && span.items.iter().any(|r| r.slot >= old_count)
    });
    (saturated, merge)
}

impl PendingBatch {
    fn promote(
        &mut self,
        active: &mut Vec<Weak<SpanFlight>>,
        gap_threshold: u64,
        max_span_bytes: u64,
        adaptive_enabled: bool,
    ) -> (Vec<(crate::backend::CoalescedSpan, Arc<SpanFlight>)>, usize) {
        let submitted = self.items.len();
        self.items.retain(|item| !item.tx.is_closed());
        let pruned_cancelled = self.pruned_at_enqueue + (submitted - self.items.len());
        let items: Vec<_> = self
            .items
            .drain(..)
            .filter_map(|item| attach_to_active(active, item, self.validator.as_ref()))
            .collect();

        let reqs: Vec<TileByteReq> = items
            .iter()
            .enumerate()
            .map(|(i, item)| TileByteReq {
                slot: i,
                offset: item.offset,
                len: item.len,
            })
            .collect();
        let mut items: Vec<_> = items.into_iter().map(Some).collect();
        // Before origin RTT is measured (cold TCP/TLS pool), cap merged spans to avoid slow-start
        // stragglers on wide multi-block rows; once warm (or untracked), allow full `max_span_bytes`.
        let eff_max_span =
            effective_span_limit(max_span_bytes, adaptive_enabled, self.origin.as_deref());
        let spans = coalesce_ranges(reqs, gap_threshold, eff_max_span);

        let flights: Vec<_> = spans
            .into_iter()
            .map(|span| {
                let waiters = span
                    .items
                    .iter()
                    .filter_map(|req| items[req.slot].take())
                    .collect();
                let flight = Arc::new(SpanFlight::new(
                    span.start,
                    span.end,
                    self.validator.clone(),
                    waiters,
                ));
                active.push(Arc::downgrade(&flight));
                (span, flight)
            })
            .collect();
        (flights, pruned_cancelled)
    }
}

async fn execute_batch(
    mut owner: BatchOwnerGuard,
    object: Arc<ObjectFlights>,
    gap_threshold: u64,
    max_span_bytes: u64,
    adaptive_enabled: bool,
) {
    // Serialize batch removal and promotion with enqueue, including across batch kinds.
    let (batch, flights, pruned_cancelled) = {
        let mut active = object.spans.lock();
        let Some(mut batch) = owner.take_batch() else {
            return;
        };
        let (flights, pruned_cancelled) =
            batch.promote(&mut active, gap_threshold, max_span_bytes, adaptive_enabled);
        (batch, flights, pruned_cancelled)
    };
    let PendingBatch {
        source,
        origin,
        enqueue_us,
        callers,
        span_concurrency,
        gap_stashes,
        ..
    } = batch;
    let t0 = Instant::now();
    use futures_util::{StreamExt, stream};
    let concurrency = span_concurrency.min(flights.len()).max(1);
    let mut fetches = stream::iter(flights)
        .map(|(span, flight)| {
            let src = &source;
            let stashes = &gap_stashes;
            async move {
                let fetch = src.fetch_range_observed(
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
                    for stash in stashes {
                        stash_gap_blocks(stash, &span, &response.bytes);
                    }
                }
                flight.finish(src, res);
                ok
            }
        })
        .buffer_unordered(concurrency);
    let mut any_ok = false;
    while let Some(ok) = fetches.next().await {
        any_ok |= ok;
    }

    if adaptive_enabled && let Some(origin) = origin {
        if any_ok {
            origin.record_rtt(t0.elapsed());
        }
        origin.record_batch(enqueue_us, callers, pruned_cancelled, any_ok);
    }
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
        raw_cache_epoch: gs.raw_cache_epoch,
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
