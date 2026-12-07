//! Cross-request byte-range coalescer for remote blobstore COGs (`s3://`, `gs://`, `az://`, `https://`).
//!
//! During interactive TMS viewport loads (e.g. MapLibre firing 12-24 parallel tile requests within
//! ~1 ms), adjacent COG blocks in the same row are owned by *different* HTTP requests. Without
//! cross-request coalescing, each request issues its own separate Range GET even when the blocks
//! sit back-to-back in the blobstore.
//!
//! `RemoteRangeCoalescer` micro-batches remote block misses per source and validator over an
//! adaptive span-aware window (library `CogStore::new()` defaults to `0 ms` = off; server defaults
//! to `COGZILLA_RANGE_COALESCE_MS=3`, `COGZILLA_RANGE_COALESCE_MAX_MS=10`, with `0` disabling),
//! merges all concurrent requests' byte ranges through `coalesce_ranges`, executes the merged spans
//! in parallel, and fans the exact sliced `Bytes` back to each caller's `oneshot` channel.
//!
//! - Zero overhead on local files and cache hits (never called), plus a lock-free direct fast-path
//!   bypass for sparse single-tile streams and ultra-low-RTT VPC origins.
//! - Span-aware sliding debounce: extends up to `max_window` only while incoming ranges actually
//!   coalesce (`items > spans`), flushes early on saturation, and prunes cancelled callers lazily.
//! - 100% cancel-safe: dropping a caller's future simply drops its `oneshot::Receiver`; other
//!   callers in the same batch still receive their slices cleanly.

use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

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

/// Environment variable configuring the base cross-request remote range coalescing window (ms).
pub const RANGE_COALESCE_MS_ENV: &str = "COGZILLA_RANGE_COALESCE_MS";
/// Environment variable configuring the adaptive sliding-window hard cap (ms).
pub const RANGE_COALESCE_MAX_MS_ENV: &str = "COGZILLA_RANGE_COALESCE_MAX_MS";
/// Library default (`CogStore::new()`): disabled (`0 ms`).
pub const DEFAULT_COALESCE_MS: u64 = 0;
/// Server default base idle window (`3 ms`).
pub const DEFAULT_SERVER_COALESCE_MS: u64 = 3;
/// Server default adaptive maximum hold window (`10 ms`).
pub const DEFAULT_SERVER_COALESCE_MAX_MS: u64 = 10;
/// Hard ceiling on base coalescing window (`25 ms`).
pub const MAX_COALESCE_MS: u64 = 25;
/// Hard ceiling on adaptive max hold window (`50 ms`).
pub const MAX_COALESCE_MAX_MS: u64 = 50;

const FLUSH_ITEM_THRESHOLD: usize = 64;
const FLUSH_BYTE_THRESHOLD: u64 = 16 * 1024 * 1024;
/// Inter-arrival gap above which traffic is considered sparse/idle (`20 ms`).
const SPARSE_IDLE_US: u64 = 20_000;
/// Origin RTT threshold below which idle requests bypass waiting (`6 ms`, local VPC/MinIO).
const LOW_RTT_US: u64 = 6_000;
/// Sliding idle debounce step once a burst is active (`2.0 ms`), bridging `1.2 ms` staggers
/// smoothly up to `max_window` while flushing tight viewport bursts promptly.
const SLIDING_IDLE_CAP_US: u64 = 2_000;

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

/// Result of submitting ranges to [`RemoteRangeCoalescer`], allowing callers to either consume
/// immediately-completed fast-path bypass slices or stream per-block `oneshot` receivers as each
/// coalesced span finishes downloading.
pub(crate) enum CoalescedFetch {
    Ready(Vec<Result<Bytes, Arc<IoError>>>),
    Receivers(Vec<oneshot::Receiver<Result<Bytes, Arc<IoError>>>>),
}

impl CoalescedFetch {
    pub(crate) async fn collect(self) -> Vec<Result<Bytes, Arc<IoError>>> {
        match self {
            Self::Ready(out) => out,
            Self::Receivers(receivers) => {
                let mut out = Vec::with_capacity(receivers.len());
                for rx in receivers {
                    out.push(recv_coalesced(rx.await));
                }
                out
            }
        }
    }
}

#[inline]
pub(crate) fn recv_coalesced(
    res: Result<Result<Bytes, Arc<IoError>>, oneshot::error::RecvError>,
) -> Result<Bytes, Arc<IoError>> {
    match res {
        Ok(r) => r,
        Err(_) => Err(Arc::new(IoError::Fs(std::io::Error::other(
            "range coalescer batch task dropped",
        )))),
    }
}

/// Lock-free adaptive telemetry tracking arrival cadence, origin RTT EWMA, and coalesce efficiency.
struct AdaptiveState {
    enabled: bool,
    epoch: Instant,
    last_enqueue_us: AtomicU64,
    ewma_rtt_us: AtomicU64,
    solo_streak: AtomicU32,
}

impl AdaptiveState {
    fn new(enabled: bool) -> Self {
        Self {
            enabled,
            epoch: Instant::now(),
            last_enqueue_us: AtomicU64::new(0),
            ewma_rtt_us: AtomicU64::new(0),
            solo_streak: AtomicU32::new(0),
        }
    }

    #[inline]
    fn now_us(&self) -> u64 {
        (self.epoch.elapsed().as_micros() as u64).max(1)
    }

    #[inline]
    fn record_rtt(&self, elapsed: Duration) {
        let sample = (elapsed.as_micros() as u64).max(1);
        let prev = self.ewma_rtt_us.load(Ordering::Relaxed);
        let next = if prev == 0 {
            sample
        } else {
            (prev.saturating_mul(3).saturating_add(sample)) / 4
        };
        self.ewma_rtt_us.store(next, Ordering::Relaxed);
    }

    #[inline]
    fn record_batch(
        &self,
        enqueue_us: u64,
        callers: usize,
        pruned_cancelled: usize,
    ) {
        if !self.enabled {
            return;
        }
        // Only cross-request merging (`callers > 1`) or cancel pruning justifies waiting;
        // single-caller intra-request coalescing already runs in `execute_direct` at 0 ms wait.
        if callers > 1 || pruned_cancelled > 0 {
            self.solo_streak.store(0, Ordering::Relaxed);
        } else if self.last_enqueue_us.load(Ordering::Relaxed) == enqueue_us {
            let cur = self.solo_streak.load(Ordering::Relaxed);
            if cur < 16 {
                self.solo_streak.store(cur + 1, Ordering::Relaxed);
            }
        }
    }
}

/// Lightweight sorted interval tracker approximating `coalesce_ranges` spans incrementally in O(S)
/// so the coalescer can tell whether arriving ranges are actually merging or disjoint.
#[derive(Default)]
struct SpanTracker {
    spans: Vec<(u64, u64)>,
}

impl SpanTracker {
    fn clear(&mut self) {
        self.spans.clear();
    }

    /// Insert `[offset, offset + len)` and merge with neighbors within `gap_threshold` up to
    /// `max_span_bytes`. Returns `true` if this range merged into or overlapped an existing span.
    fn insert(&mut self, offset: u64, len: u32, gap_threshold: u64, max_span_bytes: u64) -> bool {
        let end = offset.saturating_add(len as u64);
        let pos = self.spans.partition_point(|&(s, _)| s < offset);
        let mut merged = false;

        // Try merging with predecessor.
        let mut idx = pos;
        if pos > 0 {
            let (ps, pe) = self.spans[pos - 1];
            let new_end = pe.max(end);
            let contained = offset >= ps && end <= pe;
            if contained
                || (offset <= pe.saturating_add(gap_threshold)
                    && new_end.saturating_sub(ps) <= max_span_bytes)
            {
                self.spans[pos - 1].1 = new_end;
                idx = pos - 1;
                merged = true;
            }
        }
        if !merged {
            self.spans.insert(pos, (offset, end));
        }

        // Try cascading merge into following spans.
        while idx + 1 < self.spans.len() {
            let (cs, ce) = self.spans[idx];
            let (ns, ne) = self.spans[idx + 1];
            let new_end = ce.max(ne);
            if ns <= ce.saturating_add(gap_threshold)
                && new_end.saturating_sub(cs) <= max_span_bytes
            {
                self.spans[idx].1 = new_end;
                self.spans.remove(idx + 1);
                merged = true;
            } else {
                break;
            }
        }
        merged
    }

    #[inline]
    fn len(&self) -> usize {
        self.spans.len()
    }
}

struct PendingBatch {
    source: CogSource,
    validator: Option<RemoteValidator>,
    items: Vec<PendingItem>,
    total_bytes: u64,
    callers: usize,
    enqueue_us: u64,
    initial_deadline_us: u64,
    idle_deadline_us: Arc<AtomicU64>,
    tracked_spans: SpanTracker,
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
}

impl BatchOwnerGuard {
    fn take_batch(mut self) -> Option<PendingBatch> {
        self.detach_batch()
    }

    fn detach_batch(&mut self) -> Option<PendingBatch> {
        let key = self.key.take()?;
        self.pending
            .remove_if(&key, |_, batch| {
                Arc::ptr_eq(&batch.flush_notify, &self.notify)
            })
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

    /// Construct a fixed-window coalescer (backwards-compatible deterministic behavior).
    pub fn new(window: Duration, gap_threshold: u64, max_span_bytes: u64) -> Self {
        Self {
            window,
            max_window: window,
            gap_threshold,
            max_span_bytes,
            pending: Arc::new(DashMap::with_hasher(ahash::RandomState::new())),
            adaptive: Arc::new(AdaptiveState::new(false)),
        }
    }

    /// Construct a span-aware adaptive coalescer with base idle window `window` and sliding hard
    /// cap `max_window` (`Duration::ZERO` disables coalescing cleanly).
    pub fn new_adaptive(
        window: Duration,
        max_window: Duration,
        gap_threshold: u64,
        max_span_bytes: u64,
    ) -> Self {
        if window.is_zero() {
            return Self::new(Duration::ZERO, gap_threshold, max_span_bytes);
        }
        Self {
            window,
            max_window: max_window.max(window),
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
    pub fn window(&self) -> Duration {
        self.window
    }

    #[inline]
    pub fn max_window(&self) -> Duration {
        self.max_window
    }

    #[inline]
    pub fn is_adaptive(&self) -> bool {
        self.adaptive.enabled
    }

    #[inline]
    pub fn gap_threshold(&self) -> u64 {
        self.gap_threshold
    }

    #[inline]
    pub fn max_span_bytes(&self) -> u64 {
        self.max_span_bytes
    }

    /// Submit a set of `(offset, len)` remote byte ranges for a source, coalescing with any
    /// concurrent requests arriving within the active window. Returns one
    /// `Result<Bytes, Arc<IoError>>` per input range in the exact input order, enforcing
    /// exact-length validation for indexed TIFF blocks.
    #[cfg(test)]
    pub(crate) async fn fetch_ranges(
        &self,
        source_id: u64,
        source: CogSource,
        validator: Option<RemoteValidator>,
        ranges: &[(u64, u32)],
        gap_stash: Option<GapStashTarget>,
    ) -> Vec<Result<Bytes, Arc<IoError>>> {
        self.fetch_ranges_streaming(source_id, source, validator, ranges, gap_stash)
            .await
            .collect()
            .await
    }

    /// Streaming variant of [`Self::fetch_ranges`] returning per-block receivers so multi-block
    /// callers can decode each block as soon as its coalesced span finishes downloading.
    pub(crate) async fn fetch_ranges_streaming(
        &self,
        source_id: u64,
        source: CogSource,
        validator: Option<RemoteValidator>,
        ranges: &[(u64, u32)],
        gap_stash: Option<GapStashTarget>,
    ) -> CoalescedFetch {
        self.enqueue_ranges(
            BatchKind::Indexed(source_id),
            source,
            validator,
            ranges,
            gap_stash,
        )
        .await
    }

    /// Variant of [`Self::fetch_ranges`] for generic URI range reads that uses EOF-aware slicing
    /// (`total_size`-clamped at EOF) instead of indexed-TIFF exact-length validation.
    pub(crate) async fn fetch_uri_ranges(
        &self,
        source: CogSource,
        validator: Option<RemoteValidator>,
        ranges: &[(u64, u32)],
        gap_stash: Option<GapStashTarget>,
    ) -> Vec<Result<Bytes, Arc<IoError>>> {
        self.enqueue_ranges(BatchKind::Uri, source, validator, ranges, gap_stash)
            .await
            .collect()
            .await
    }

    async fn enqueue_ranges(
        &self,
        kind: BatchKind,
        source: CogSource,
        validator: Option<RemoteValidator>,
        ranges: &[(u64, u32)],
        gap_stash: Option<GapStashTarget>,
    ) -> CoalescedFetch {
        if ranges.is_empty() {
            return CoalescedFetch::Ready(Vec::new());
        }

        let key = (ObjectKey::from(&source), validator.clone(), kind);
        let now_us = self.adaptive.now_us();

        // Zero-overhead sparse / low-RTT fast-path bypass:
        // When traffic is idle (>= 20 ms since last arrival) and either recent batches did not
        // coalesce (`solo_streak >= 1`) or the origin RTT is ultra-low (< 6 ms VPC/MinIO), execute
        // directly on the caller's task with 0 ms wait, 0 DashMap writes, and 0 spawned tasks.
        if self.adaptive.enabled {
            let prev_us = self.adaptive.last_enqueue_us.swap(now_us, Ordering::Relaxed);
            let gap_us = if prev_us == 0 {
                u64::MAX
            } else {
                now_us.saturating_sub(prev_us)
            };
            let solo = self.adaptive.solo_streak.load(Ordering::Relaxed);
            let rtt_us = self.adaptive.ewma_rtt_us.load(Ordering::Relaxed);
            let low_rtt = rtt_us > 0 && rtt_us < LOW_RTT_US;
            if gap_us >= SPARSE_IDLE_US
                && (solo >= 1 || low_rtt)
                && !self.pending.contains_key(&key)
            {
                let out = execute_direct(
                    source,
                    validator,
                    ranges,
                    gap_stash,
                    kind.slice_mode(),
                    self.gap_threshold,
                    self.max_span_bytes,
                    &self.adaptive,
                    now_us,
                )
                .await;
                return CoalescedFetch::Ready(out);
            }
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

        let window_us = self.window.as_micros() as u64;
        let debounce_us = window_us.min(SLIDING_IDLE_CAP_US);
        let gap = self.gap_threshold;
        let max_span = self.max_span_bytes;
        let adaptive_sliding = self.adaptive.enabled && self.max_window > self.window;

        let spawn_flusher = match self.pending.entry(key.clone()) {
            Entry::Occupied(mut entry) => {
                let batch = entry.get_mut();
                // Lazily prune already-cancelled callers so pan-cancel churn cannot inflate
                // batch size/spans or trigger false early flushes on the next live viewport.
                let before_len = batch.items.len();
                batch.items.retain(|it| !it.tx.is_closed());
                if batch.items.len() != before_len {
                    batch.total_bytes = batch.items.iter().map(|it| it.len as u64).sum();
                    batch.tracked_spans.clear();
                    for it in &batch.items {
                        batch.tracked_spans.insert(it.offset, it.len, gap, max_span);
                    }
                    if batch.items.is_empty() {
                        batch.callers = 0;
                    }
                }

                batch.callers = batch.callers.saturating_add(1);
                batch.enqueue_us = now_us;
                for it in &new_items {
                    batch.tracked_spans.insert(it.offset, it.len, gap, max_span);
                }
                batch.items.extend(new_items);
                batch.total_bytes = batch.total_bytes.saturating_add(added_bytes);
                if let Some(gs) = gap_stash
                    && !batch.gap_stashes.iter().any(|existing| {
                        existing.dataset_id == gs.dataset_id && existing.ifd_idx == gs.ifd_idx
                    })
                {
                    batch.gap_stashes.push(gs);
                }

                let saturated = batch.items.len() >= FLUSH_ITEM_THRESHOLD
                    || batch.total_bytes >= FLUSH_BYTE_THRESHOLD;
                let coalescing = batch.items.len() > batch.tracked_spans.len();
                let non_coalescing_mature =
                    adaptive_sliding && batch.callers >= 4 && !coalescing;

                if saturated || (non_coalescing_mature && now_us >= batch.initial_deadline_us) {
                    batch.flush_notify.notify_one();
                } else if adaptive_sliding && (coalescing || batch.callers <= 3) {
                    batch
                        .idle_deadline_us
                        .store(now_us.saturating_add(debounce_us), Ordering::Release);
                }
                None
            }
            Entry::Vacant(entry) => {
                let notify = Arc::new(Notify::new());
                let immediate =
                    new_items.len() >= FLUSH_ITEM_THRESHOLD || added_bytes >= FLUSH_BYTE_THRESHOLD;
                let initial_deadline_us = now_us.saturating_add(window_us);
                let idle_deadline_us = Arc::new(AtomicU64::new(initial_deadline_us));
                let mut tracked_spans = SpanTracker::default();
                for it in &new_items {
                    tracked_spans.insert(it.offset, it.len, gap, max_span);
                }
                entry.insert(PendingBatch {
                    source,
                    validator,
                    items: new_items,
                    total_bytes: added_bytes,
                    callers: 1,
                    enqueue_us: now_us,
                    initial_deadline_us,
                    idle_deadline_us: idle_deadline_us.clone(),
                    tracked_spans,
                    flush_notify: notify.clone(),
                    gap_stashes: gap_stash.into_iter().collect(),
                });
                Some((notify, idle_deadline_us, immediate))
            }
        };

        if let Some((notify, idle_deadline_us, immediate)) = spawn_flusher {
            let window = self.window;
            let max_window = self.max_window;
            let adaptive = self.adaptive.clone();
            // Arm the owner guard *before* spawning so even a never-polled task dropped during
            // runtime teardown detaches its batch and wakes surviving receivers (#1660).
            let owner_guard = BatchOwnerGuard {
                pending: self.pending.clone(),
                key: Some(key),
                notify,
            };
            tokio::spawn(async move {
                if !immediate && !window.is_zero() {
                    let start = tokio::time::Instant::now();
                    let hard_deadline = start + max_window;
                    let mut deadline = start + window;
                    loop {
                        tokio::select! {
                            biased;
                            _ = owner_guard.notify.notified() => break,
                            _ = tokio::time::sleep_until(deadline) => {
                                if max_window > window {
                                    let target_us = idle_deadline_us.load(Ordering::Acquire);
                                    let cur_us = adaptive.now_us();
                                    if target_us > cur_us {
                                        let now_inst = tokio::time::Instant::now();
                                        if now_inst < hard_deadline {
                                            let next = (now_inst + Duration::from_micros(target_us - cur_us))
                                                .min(hard_deadline);
                                            if next > deadline {
                                                deadline = next;
                                                continue;
                                            }
                                        }
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
                if let Some(batch) = owner_guard.take_batch() {
                    execute_batch(batch, kind.slice_mode(), gap, max_span, &adaptive).await;
                }
            });
        }

        CoalescedFetch::Receivers(receivers)
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_direct(
    source: CogSource,
    validator: Option<RemoteValidator>,
    ranges: &[(u64, u32)],
    gap_stash: Option<GapStashTarget>,
    mode: RangeSliceMode,
    gap_threshold: u64,
    max_span_bytes: u64,
    adaptive: &AdaptiveState,
    enqueue_us: u64,
) -> Vec<Result<Bytes, Arc<IoError>>> {
    let reqs: Vec<TileByteReq> = ranges
        .iter()
        .enumerate()
        .map(|(i, &(offset, len))| TileByteReq { slot: i, offset, len })
        .collect();
    let spans = coalesce_ranges(reqs, gap_threshold, max_span_bytes);
    let mut out: Vec<Option<Result<Bytes, Arc<IoError>>>> = (0..ranges.len()).map(|_| None).collect();
    let t0 = Instant::now();
    let mut any_ok = false;

    if spans.len() == 1 {
        if let Some(span) = spans.into_iter().next() {
            let res = source
                .fetch_range_with_meta(span.start, span.end, validator.as_ref())
                .await;
            any_ok = res.is_ok();
            apply_direct_span(&source, mode, &span, res, gap_stash.as_ref(), &mut out);
        }
    } else {
        let mut join_set = tokio::task::JoinSet::new();
        for span in spans {
            let src = source.clone();
            let rv = validator.clone();
            join_set.spawn(async move {
                let res = src
                    .fetch_range_with_meta(span.start, span.end, rv.as_ref())
                    .await;
                (span, res)
            });
        }
        while let Some(joined) = join_set.join_next().await {
            if let Ok((span, res)) = joined {
                if res.is_ok() {
                    any_ok = true;
                }
                apply_direct_span(&source, mode, &span, res, gap_stash.as_ref(), &mut out);
            }
        }
    }

    if any_ok {
        adaptive.record_rtt(t0.elapsed());
    }
    adaptive.record_batch(enqueue_us, 1, 0);

    out.into_iter()
        .map(|slot| {
            slot.unwrap_or_else(|| {
                Err(Arc::new(IoError::Fs(std::io::Error::other(
                    "range coalescer direct fetch task dropped",
                ))))
            })
        })
        .collect()
}

fn apply_direct_span(
    source: &CogSource,
    mode: RangeSliceMode,
    span: &crate::backend::CoalescedSpan,
    res: Result<RangeResponse, IoError>,
    gap_stash: Option<&GapStashTarget>,
    out: &mut [Option<Result<Bytes, Arc<IoError>>>],
) {
    match res {
        Ok(resp) => {
            if let Some(gs) = gap_stash
                && span.items.len() >= 2
            {
                stash_gap_blocks(gs, span, &resp.bytes);
            }
            for &item in &span.items {
                out[item.slot] = Some(slice_span_item(source, mode, span, item, &resp));
            }
        }
        Err(e) => {
            let shared = Arc::new(e);
            for &item in &span.items {
                out[item.slot] = Some(Err(shared.clone()));
            }
        }
    }
}

fn slice_span_item(
    source: &CogSource,
    mode: RangeSliceMode,
    span: &crate::backend::CoalescedSpan,
    item: TileByteReq,
    resp: &RangeResponse,
) -> Result<Bytes, Arc<IoError>> {
    let data = &resp.bytes;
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
                Ok(slice)
            } else {
                Err(Arc::new(IoError::Tiff(
                    cogzilla_tiff::TiffError::NeedMoreBytes {
                        required: item.offset.saturating_add(item.len as u64),
                        available: span.start.saturating_add(data.len() as u64),
                    },
                )))
            }
        }
        RangeSliceMode::EofAware => {
            let uri = source_display_uri(source);
            match crate::byte_store::slice_coalesced_span_item(
                &uri, span.start, span.end, item, resp,
            ) {
                Ok(slice) => {
                    let slice = if !slice.is_empty()
                        && data.len() > slice.len().saturating_mul(2)
                    {
                        Bytes::copy_from_slice(&slice)
                    } else {
                        slice
                    };
                    Ok(slice)
                }
                Err(e) => Err(Arc::new(e)),
            }
        }
    }
}

async fn execute_batch(
    batch: PendingBatch,
    mode: RangeSliceMode,
    gap_threshold: u64,
    max_span_bytes: u64,
    adaptive: &AdaptiveState,
) {
    let PendingBatch {
        source,
        validator,
        items,
        callers,
        enqueue_us,
        gap_stashes,
        ..
    } = batch;

    // Drop ranges whose caller already cancelled before the coalescing window flushed (#1393)
    // so obsolete pan/zoom requests never trigger wasted upstream GETs.
    let submitted = items.len();
    let items: Vec<PendingItem> = items
        .into_iter()
        .filter(|item| !item.tx.is_closed())
        .collect();
    let pruned_cancelled = submitted.saturating_sub(items.len());
    if items.is_empty() {
        adaptive.record_batch(enqueue_us, callers, pruned_cancelled);
        return;
    }

    let reqs: Vec<TileByteReq> = items
        .iter()
        .enumerate()
        .map(|(i, item)| TileByteReq {
            slot: i,
            offset: item.offset,
            len: item.len,
        })
        .collect();
    let mut senders: Vec<Option<RangeResultSender>> =
        items.into_iter().map(|it| Some(it.tx)).collect();

    let spans = coalesce_ranges(reqs, gap_threshold, max_span_bytes);

    let deliver_span = |span: crate::backend::CoalescedSpan,
                        res: Result<RangeResponse, IoError>,
                        mut span_senders: Vec<(TileByteReq, RangeResultSender)>,
                        gap_stashes: &[GapStashTarget]| {
        match res {
            Ok(resp) => {
                if !gap_stashes.is_empty() && span.items.len() >= 2 {
                    for gs in gap_stashes {
                        stash_gap_blocks(gs, &span, &resp.bytes);
                    }
                }
                for (item, tx) in span_senders.drain(..) {
                    if tx.is_closed() {
                        continue;
                    }
                    let _ = tx.send(slice_span_item(&source, mode, &span, item, &resp));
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
            let mut out = Vec::with_capacity(span.items.len());
            for item in &span.items {
                if let Some(tx) = senders[item.slot].take() {
                    out.push((*item, tx));
                }
            }
            out
        };

    let t0 = Instant::now();
    let mut any_ok = false;

    if spans.len() == 1 {
        if let Some(span) = spans.into_iter().next() {
            let mut span_senders = take_span_senders(&span, &mut senders);
            if let Some(res) = fetch_span_cancellable(
                &source,
                span.start,
                span.end,
                validator.as_ref(),
                &mut span_senders,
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
            let src = source.clone();
            let rv = validator.clone();
            let mut span_senders = take_span_senders(&span, &mut senders);
            join_set.spawn(async move {
                let res = fetch_span_cancellable(
                    &src,
                    span.start,
                    span.end,
                    rv.as_ref(),
                    &mut span_senders,
                )
                .await;
                (span, res, span_senders)
            });
        }

        while let Some(joined) = join_set.join_next().await {
            if let Ok((span, Some(res), span_senders)) = joined {
                if res.is_ok() {
                    any_ok = true;
                }
                deliver_span(span, res, span_senders, &gap_stashes);
            }
        }
    }

    if any_ok {
        adaptive.record_rtt(t0.elapsed());
    }
    adaptive.record_batch(enqueue_us, callers, pruned_cancelled);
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
        res = source.fetch_range_with_meta(start, end, validator) => {
            Some(res)
        }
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
