//! Cross-request byte-range coalescer for remote blobstore COGs (`s3://`, `gs://`, `az://`, `https://`).
//!
//! Micro-batches remote block misses per source and validator over an adaptive per-origin window
//! (library `CogStore::new()` defaults to `0 ms`; server defaults to `COGZILLA_RANGE_COALESCE_MS=3`,
//! `COGZILLA_RANGE_COALESCE_MAX_MS=10`, with `0` disabling), merges concurrent byte ranges through
//! `coalesce_ranges`, executes merged spans in parallel, and fans slices back via `oneshot`.
//!
//! - Zero overhead on local files, cache hits, and sparse/low-RTT origins (zero-alloc bypass).
//! - Tight burst-tail sliding debounce (`window / 2`, min `1.5 ms`, up to `max_window`) plus lazy
//!   cancel pruning on enqueue.
//! - 100% cancel-safe: dropping a caller's future drops its `oneshot::Receiver` cleanly.

use std::borrow::Cow;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Duration;
use tokio::time::Instant;

use bytes::Bytes;
use dashmap::DashMap;
use dashmap::mapref::entry::Entry;
use tokio::sync::{Notify, oneshot};

use crate::backend::{
    CogSource, IoError, RangeResponse, RemoteValidator, TileByteReq, coalesce_ranges,
};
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
            (4u8, cfg.endpoint_override.as_deref(), target.account.as_str(), target.container.as_str()).hash(&mut h);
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
        let next = if prev == 0 { sample } else { prev.saturating_add(sample) / 2 };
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
                    state.pending_batches.load(Ordering::Acquire) == 0 && Arc::strong_count(state) == 1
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
    callers: usize,
    pruned_at_enqueue: usize,
    enqueue_us: u64,
    idle_deadline_us: Arc<AtomicU64>,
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
}

impl From<&CogSource> for ObjectKey {
    fn from(source: &CogSource) -> Self {
        match source {
            CogSource::LocalFile { file, .. } => Self::Local(Arc::as_ptr(file) as usize),
            CogSource::RemoteHttp { url, .. } => Self::Http(url.clone()),
            CogSource::RemoteS3 { bucket, key, s3_cfg, .. } => {
                Self::S3(s3_cfg.endpoint_url.clone(), bucket.clone(), key.clone())
            }
            CogSource::RemoteGcs { bucket, key, cfg, .. } => {
                Self::Gcs(cfg.endpoint.clone(), bucket.clone(), key.clone())
            }
            CogSource::RemoteAzure { target, cfg, .. } => Self::Azure(
                cfg.endpoint_override.clone(),
                target.account.clone(),
                target.container.clone(),
                target.blob.clone(),
            ),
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

type BatchKey = (ObjectKey, Option<RemoteValidator>, BatchKind);
type PendingBatchMap = DashMap<BatchKey, PendingBatch, ahash::RandomState>;
type RangeResultSender = oneshot::Sender<Result<Bytes, Arc<IoError>>>;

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
    fn take_batch(mut self) -> Option<PendingBatch> {
        self.detach_batch()
    }

    fn detach_batch(&mut self) -> Option<PendingBatch> {
        let key = self.key.take()?;
        if let Some(origin) = &self.origin {
            origin.pending_batches.fetch_sub(1, Ordering::Release);
        }
        self.pending
            .remove_if(&key, |_, batch| Arc::ptr_eq(&batch.flush_notify, &self.notify))
            .map(|(_, batch)| batch)
    }
}

impl Drop for BatchOwnerGuard {
    fn drop(&mut self) {
        drop(self.detach_batch());
    }
}

pub struct RemoteRangeCoalescer {
    window: Duration,
    max_window: Duration,
    gap_threshold: u64,
    max_span_bytes: u64,
    pending: Arc<PendingBatchMap>,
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

    /// Bypass check for sparse single-tile streams and low-RTT VPC origins.
    ///
    /// Returns `Ok(SparseBypassGuard)` when the caller should run its direct parallel path at 0 ms
    /// wait, or `Err(Option<OriginHandle>)` carrying the resolved origin state for `enqueue_ranges`
    /// so the coalescing path avoids a second origin lookup.
    pub(crate) fn try_bypass_sparse(
        &self,
        source: &CogSource,
    ) -> Result<SparseBypassGuard, Option<OriginHandle>> {
        if !self.adaptive.enabled {
            return Err(None);
        }
        let origin = self.adaptive.origin_state(source).ok_or(None)?;
        let now_us = self.adaptive.now_us();
        let prev_us = origin.last_enqueue_us.swap(now_us, Ordering::Relaxed);
        let gap_us = if prev_us == 0 { u64::MAX } else { now_us.saturating_sub(prev_us) };
        let pending = origin.pending_batches.load(Ordering::Acquire);
        let solo = origin.solo_streak.load(Ordering::Relaxed);
        let rtt_us = origin.ewma_rtt_us.load(Ordering::Relaxed);
        if pending == 0 && gap_us >= SPARSE_IDLE_US && (solo >= 1 || (rtt_us > 0 && rtt_us < LOW_RTT_US)) {
            Ok(SparseBypassGuard { origin, enqueue_us: now_us, started_at: Instant::now() })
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
        self.enqueue_ranges(BatchKind::Indexed(source_id), source, validator, ranges, gap_stash, origin)
    }

    pub(crate) async fn fetch_uri_ranges(
        &self,
        source: CogSource,
        validator: Option<RemoteValidator>,
        ranges: &[(u64, u32)],
        gap_stash: Option<GapStashTarget>,
        origin: Option<OriginHandle>,
    ) -> Vec<Result<Bytes, Arc<IoError>>> {
        let receivers = self.enqueue_ranges(BatchKind::Uri, source, validator, ranges, gap_stash, origin);
        let mut out = Vec::with_capacity(receivers.len());
        let _upstream_wait = crate::upstream_wait::track_upstream_wait();
        for rx in receivers {
            out.push(recv_coalesced(rx.await));
        }
        out
    }

    fn enqueue_ranges(
        &self,
        kind: BatchKind,
        source: CogSource,
        validator: Option<RemoteValidator>,
        ranges: &[(u64, u32)],
        gap_stash: Option<GapStashTarget>,
        origin_hint: Option<OriginHandle>,
    ) -> Vec<oneshot::Receiver<Result<Bytes, Arc<IoError>>>> {
        if ranges.is_empty() {
            return Vec::new();
        }

        let mut receivers = Vec::with_capacity(ranges.len());
        let mut new_items = Vec::with_capacity(ranges.len());
        let mut added_bytes = 0u64;
        for &(offset, len) in ranges {
            let (tx, rx) = oneshot::channel();
            receivers.push(rx);
            new_items.push(PendingItem { offset, len, tx });
            added_bytes = added_bytes.saturating_add(len as u64);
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

        let key = (ObjectKey::from(&source), validator.clone(), kind);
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
                batch.callers = batch.callers.saturating_add(1);
                batch.enqueue_us = now_us;
                batch.items.extend(new_items);
                batch.total_bytes = batch.total_bytes.saturating_add(added_bytes);
                if let Some(gs) = gap_stash
                    && !batch.gap_stashes.iter().any(|existing| {
                        existing.dataset_id == gs.dataset_id && existing.ifd_idx == gs.ifd_idx
                    })
                {
                    batch.gap_stashes.push(gs);
                }
                if batch.items.len() >= FLUSH_ITEM_THRESHOLD
                    || batch.total_bytes >= FLUSH_BYTE_THRESHOLD
                {
                    batch.flush_notify.notify_one();
                } else if adaptive_sliding {
                    batch
                        .idle_deadline_us
                        .fetch_max(now_us.saturating_add(burst_idle_us), Ordering::Release);
                }
                None
            }
            Entry::Vacant(entry) => {
                let notify = Arc::new(Notify::new());
                let immediate =
                    new_items.len() >= FLUSH_ITEM_THRESHOLD || added_bytes >= FLUSH_BYTE_THRESHOLD;
                let initial_us = now_us.saturating_add(window_us);
                let idle_deadline_us = Arc::new(AtomicU64::new(initial_us));
                let start = Instant::now();
                let hard_deadline = start + self.max_window;
                let initial_deadline =
                    (self.adaptive.epoch + Duration::from_micros(initial_us)).min(hard_deadline);
                if let Some(ref origin) = origin {
                    origin.pending_batches.fetch_add(1, Ordering::Release);
                }
                entry.insert(PendingBatch {
                    source,
                    validator,
                    items: new_items,
                    total_bytes: added_bytes,
                    callers: 1,
                    pruned_at_enqueue: 0,
                    enqueue_us: now_us,
                    idle_deadline_us: idle_deadline_us.clone(),
                    origin: origin.clone(),
                    flush_notify: notify.clone(),
                    gap_stashes: gap_stash.into_iter().collect(),
                });
                Some((notify, idle_deadline_us, immediate, initial_deadline, hard_deadline))
            }
        };

        if let Some((notify, idle_deadline_us, immediate, initial_deadline, hard_deadline)) =
            spawn_flusher
        {
            let window = self.window;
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
                if !immediate && !window.is_zero() {
                    let mut deadline = initial_deadline;
                    loop {
                        tokio::select! {
                            biased;
                            _ = owner_guard.notify.notified() => break,
                            _ = tokio::time::sleep_until(deadline) => {
                                if adaptive_sliding {
                                    let target_us = idle_deadline_us.load(Ordering::Acquire);
                                    let next = (adaptive.epoch + Duration::from_micros(target_us))
                                        .min(hard_deadline);
                                    if next > deadline {
                                        deadline = next;
                                        continue;
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
                if let Some(batch) = owner_guard.take_batch() {
                    execute_batch(batch, kind.slice_mode(), gap, max_span, adaptive.enabled).await;
                }
            });
        }

        receivers
    }
}

async fn execute_batch(
    batch: PendingBatch,
    mode: RangeSliceMode,
    gap_threshold: u64,
    max_span_bytes: u64,
    adaptive_enabled: bool,
) {
    let PendingBatch {
        source,
        validator,
        items,
        callers,
        pruned_at_enqueue,
        enqueue_us,
        origin,
        gap_stashes,
        ..
    } = batch;

    // Drop ranges whose caller already cancelled before the coalescing window flushed (#1393).
    let submitted = items.len();
    let items: Vec<PendingItem> = items.into_iter().filter(|it| !it.tx.is_closed()).collect();
    let pruned_cancelled = pruned_at_enqueue + (submitted - items.len());
    if items.is_empty() {
        if adaptive_enabled
            && let Some(origin) = origin
        {
            origin.record_batch(enqueue_us, callers, pruned_cancelled, false);
        }
        return;
    }

    let reqs: Vec<TileByteReq> = items
        .iter()
        .enumerate()
        .map(|(i, item)| TileByteReq { slot: i, offset: item.offset, len: item.len })
        .collect();
    let mut senders: Vec<Option<RangeResultSender>> = items.into_iter().map(|it| Some(it.tx)).collect();
    // Before origin RTT is measured (cold TCP/TLS pool), cap merged spans to avoid slow-start
    // stragglers on wide multi-block rows; once warm (or untracked), allow full `max_span_bytes`.
    let eff_max_span = if adaptive_enabled
        && origin.as_ref().is_some_and(|o| o.ewma_rtt_us.load(Ordering::Relaxed) == 0)
    {
        max_span_bytes.min(COLD_SPAN_CAP_BYTES)
    } else {
        max_span_bytes
    };
    let spans = coalesce_ranges(reqs, gap_threshold, eff_max_span);

    let deliver_span = |span: crate::backend::CoalescedSpan,
                        res: Result<RangeResponse, IoError>,
                        mut span_senders: Vec<(TileByteReq, RangeResultSender)>,
                        gap_stashes: &[GapStashTarget]| {
        match res {
            Ok(resp) => {
                let data = &resp.bytes;
                if !gap_stashes.is_empty() && span.items.len() >= 2 {
                    for gs in gap_stashes {
                        stash_gap_blocks(gs, &span, data);
                    }
                }
                for (item, tx) in span_senders.drain(..) {
                    if tx.is_closed() {
                        continue;
                    }
                    match mode {
                        RangeSliceMode::Exact => {
                            let rel_start = (item.offset - span.start) as usize;
                            let rel_end = rel_start + item.len as usize;
                            if rel_end <= data.len() {
                                // Tight copy when the coalesced span is much larger than the block so
                                // callers caching `Bytes` never pin a multi-MiB span buffer in RAM.
                                let slice = if data.len() > (item.len as usize).saturating_mul(2) {
                                    Bytes::copy_from_slice(&data[rel_start..rel_end])
                                } else {
                                    data.slice(rel_start..rel_end)
                                };
                                let _ = tx.send(Ok(slice));
                            } else {
                                let _ = tx.send(Err(Arc::new(IoError::Tiff(
                                    cogzilla_tiff::TiffError::NeedMoreBytes {
                                        required: item.offset.saturating_add(item.len as u64),
                                        available: span.start.saturating_add(data.len() as u64),
                                    },
                                ))));
                            }
                        }
                        RangeSliceMode::EofAware => {
                            let uri = source_display_uri(&source);
                            match crate::byte_store::slice_coalesced_span_item(
                                &uri, span.start, span.end, item, &resp,
                            ) {
                                Ok(slice) => {
                                    let slice = if !slice.is_empty()
                                        && data.len() > slice.len().saturating_mul(2)
                                    {
                                        Bytes::copy_from_slice(&slice)
                                    } else {
                                        slice
                                    };
                                    let _ = tx.send(Ok(slice));
                                }
                                Err(e) => {
                                    let _ = tx.send(Err(Arc::new(e)));
                                }
                            }
                        }
                    }
                }
            }
            Err(e) => {
                let shared = Arc::new(e);
                for (_, tx) in span_senders.drain(..) {
                    let _ = tx.send(Err(shared.clone()));
                }
            }
        }
    };

    let take_span_senders =
        |span: &crate::backend::CoalescedSpan,
         senders: &mut [Option<RangeResultSender>]|
         -> Vec<(TileByteReq, RangeResultSender)> {
            span.items
                .iter()
                .filter_map(|item| senders[item.slot].take().map(|tx| (*item, tx)))
                .collect()
        };

    let t0 = Instant::now();
    let mut any_ok = false;

    if spans.len() == 1 {
        if let Some(span) = spans.into_iter().next() {
            let mut span_senders = take_span_senders(&span, &mut senders);
            if let Some(res) = fetch_span_cancellable(
                &source, span.start, span.end, validator.as_ref(), &mut span_senders,
            )
            .await
            {
                any_ok = res.is_ok();
                deliver_span(span, res, span_senders, &gap_stashes);
            }
        }
    } else {
        let mut join_set = tokio::task::JoinSet::new();
        for span in spans {
            let (src, rv) = (source.clone(), validator.clone());
            let mut span_senders = take_span_senders(&span, &mut senders);
            join_set.spawn(async move {
                let res = fetch_span_cancellable(
                    &src, span.start, span.end, rv.as_ref(), &mut span_senders,
                )
                .await;
                (span, res, span_senders)
            });
        }
        while let Some(joined) = join_set.join_next().await {
            if let Ok((span, Some(res), span_senders)) = joined {
                any_ok |= res.is_ok();
                deliver_span(span, res, span_senders, &gap_stashes);
            }
        }
    }

    if adaptive_enabled
        && let Some(origin) = origin
    {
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
    }
}

/// Fetch a coalesced byte span while watching all caller `oneshot::Sender`s.
/// If every caller waiting on this span cancels mid-flight, drops the upstream
/// `fetch_range_with_meta` future immediately so the HTTP Range GET is aborted.
async fn fetch_span_cancellable(
    source: &CogSource,
    start: u64,
    end: u64,
    validator: Option<&RemoteValidator>,
    span_senders: &mut [(TileByteReq, RangeResultSender)],
) -> Option<Result<RangeResponse, IoError>> {
    if span_senders.iter().all(|(_, tx)| tx.is_closed()) {
        return None;
    }
    let all_closed = async {
        for (_, tx) in span_senders.iter_mut() {
            tx.closed().await;
        }
    };
    tokio::select! {
        biased;
        res = source.fetch_range_with_meta(start, end, validator) => Some(res),
        () = all_closed => None,
    }
}

fn stash_gap_blocks(gs: &GapStashTarget, span: &crate::backend::CoalescedSpan, data: &Bytes) {
    let Some(ifd) = gs.index.ifds.get(gs.ifd_idx) else {
        return;
    };
    let ctx = GapStashContext {
        raw_cache: &gs.raw_cache,
        dataset_id: gs.dataset_id,
        ifd_idx: gs.ifd_idx as u16,
        decoded_block_bytes: gs.decoded_block_bytes,
        tile_offsets: &ifd.tile_offsets,
        tile_byte_counts: &ifd.tile_byte_counts,
        phys_index: &gs.phys_index,
    };
    stash_gap_blocks_indexed(&ctx, span, data);
}

#[cfg(test)]
mod tests;
