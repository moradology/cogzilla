//! Cross-request byte-range coalescer for remote blobstore COGs (`s3://`, `gs://`, `az://`, `https://`).
//!
//! During interactive TMS viewport loads (e.g. MapLibre firing 12-24 parallel tile requests within
//! ~1 ms), adjacent COG blocks in the same row are owned by *different* HTTP requests. Without
//! cross-request coalescing, each request issues its own separate Range GET even when the blocks
//! sit back-to-back in the blobstore.
//!
//! `RemoteRangeCoalescer` micro-batches remote block misses per source and validator over a tiny window
//! (`COGZILLA_RANGE_COALESCE_MS`, default `0` = off; set `1` or `2` ms for single-node or
//! consistent-hashed / HTTP/2-sticky HA clusters), merges all concurrent requests' byte ranges
//! through `coalesce_ranges`, executes the merged spans in parallel, and fans the exact sliced
//! `Bytes` back to each caller's `oneshot` channel.
//!
//! - Zero overhead on local files and cache hits (never called).
//! - 100% cancel-safe: dropping a caller's future simply drops its `oneshot::Receiver`; other
//!   callers in the same batch still receive their slices cleanly.

use std::borrow::Cow;
use std::sync::Arc;
use std::time::Duration;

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

const DEFAULT_COALESCE_MS: u64 = 0;
const FLUSH_ITEM_THRESHOLD: usize = 32;
const FLUSH_BYTE_THRESHOLD: u64 = 2 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RangeSliceMode {
    /// Indexed TIFF blocks: every requested byte must be present or return `NeedMoreBytes`.
    Exact,
    /// Generic URI reads: EOF-aware slicing via `byte_store::slice_coalesced_span_item`.
    EofAware,
}

struct PendingItem {
    offset: u64,
    len: u32,
    mode: RangeSliceMode,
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

struct PendingBatch {
    source: CogSource,
    validator: Option<RemoteValidator>,
    items: Vec<PendingItem>,
    total_bytes: u64,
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

type BatchKey = (ObjectKey, Option<RemoteValidator>, Option<u64>);
type PendingBatchMap = DashMap<BatchKey, PendingBatch, ahash::RandomState>;
type RangeResultSender = oneshot::Sender<Result<Bytes, Arc<IoError>>>;

/// Owns a newly installed [`PendingBatch`] from before `tokio::spawn` until `take_batch()`.
/// If the flusher task is dropped before taking its batch (e.g. runtime teardown before first
/// poll or mid-window), `Drop` detaches the batch, closes all oneshot senders so surviving
/// receivers wake immediately, and prunes the idle dataset slot (#1660).
struct BatchOwnerGuard {
    pending: Arc<PendingBatchMap>,
    key: BatchKey,
    notify: Arc<Notify>,
    taken: bool,
}

impl BatchOwnerGuard {
    fn take_batch(&mut self) -> Option<PendingBatch> {
        self.taken = true;
        self.pending
            .remove_if(&self.key, |_, batch| {
                Arc::ptr_eq(&batch.flush_notify, &self.notify)
            })
            .map(|(_, batch)| batch)
    }
}

impl Drop for BatchOwnerGuard {
    fn drop(&mut self) {
        if !self.taken {
            drop(self.take_batch());
        }
    }
}

pub struct RemoteRangeCoalescer {
    window: Duration,
    gap_threshold: u64,
    max_span_bytes: u64,
    pending: Arc<PendingBatchMap>,
}

impl std::fmt::Debug for RemoteRangeCoalescer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemoteRangeCoalescer")
            .field("window", &self.window)
            .field("gap_threshold", &self.gap_threshold)
            .field("max_span_bytes", &self.max_span_bytes)
            .field("pending_datasets", &self.pending.len())
            .finish_non_exhaustive()
    }
}

impl RemoteRangeCoalescer {
    pub fn from_env(gap_threshold: u64, max_span_bytes: u64) -> Self {
        let ms = std::env::var("COGZILLA_RANGE_COALESCE_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_COALESCE_MS)
            .min(25);
        Self::new(Duration::from_millis(ms), gap_threshold, max_span_bytes)
    }

    pub fn new(window: Duration, gap_threshold: u64, max_span_bytes: u64) -> Self {
        Self {
            window,
            gap_threshold,
            max_span_bytes,
            pending: Arc::new(DashMap::with_hasher(ahash::RandomState::new())),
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

    /// Submit a set of `(offset, len)` remote byte ranges for a source, coalescing with any
    /// concurrent requests arriving within `self.window`. Returns one `Result<Bytes, Arc<IoError>>`
    /// per input range in the exact input order, enforcing exact-length validation for indexed
    /// TIFF blocks.
    pub(crate) async fn fetch_ranges(
        &self,
        source_id: u64,
        source: CogSource,
        validator: Option<RemoteValidator>,
        ranges: &[(u64, u32)],
        gap_stash: Option<GapStashTarget>,
    ) -> Vec<Result<Bytes, Arc<IoError>>> {
        self.fetch_ranges_with_mode(
            Some(source_id),
            source,
            validator,
            ranges,
            gap_stash,
            RangeSliceMode::Exact,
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
        self.fetch_ranges_with_mode(
            None,
            source,
            validator,
            ranges,
            gap_stash,
            RangeSliceMode::EofAware,
        )
        .await
    }

    async fn fetch_ranges_with_mode(
        &self,
        source_id: Option<u64>,
        source: CogSource,
        validator: Option<RemoteValidator>,
        ranges: &[(u64, u32)],
        gap_stash: Option<GapStashTarget>,
        mode: RangeSliceMode,
    ) -> Vec<Result<Bytes, Arc<IoError>>> {
        if ranges.is_empty() {
            return Vec::new();
        }

        let mut receivers = Vec::with_capacity(ranges.len());
        let mut new_items = Vec::with_capacity(ranges.len());
        let mut added_bytes = 0u64;
        for &(offset, len) in ranges {
            let (tx, rx) = oneshot::channel();
            receivers.push(rx);
            new_items.push(PendingItem {
                offset,
                len,
                mode,
                tx,
            });
            added_bytes = added_bytes.saturating_add(len as u64);
        }

        let key = (ObjectKey::from(&source), validator.clone(), source_id);
        let spawn_flusher = match self.pending.entry(key.clone()) {
            Entry::Occupied(mut entry) => {
                let batch = entry.get_mut();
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
                }
                None
            }
            Entry::Vacant(entry) => {
                let notify = Arc::new(Notify::new());
                let immediate =
                    new_items.len() >= FLUSH_ITEM_THRESHOLD || added_bytes >= FLUSH_BYTE_THRESHOLD;
                entry.insert(PendingBatch {
                    source,
                    validator,
                    items: new_items,
                    total_bytes: added_bytes,
                    flush_notify: notify.clone(),
                    gap_stashes: gap_stash.into_iter().collect(),
                });
                Some((notify, immediate))
            }
        };

        if let Some((notify, immediate)) = spawn_flusher {
            let window = self.window;
            let gap = self.gap_threshold;
            let max_span = self.max_span_bytes;
            // Arm the owner guard *before* spawning so even a never-polled task dropped during
            // runtime teardown detaches its batch and wakes surviving receivers (#1660).
            let mut owner_guard = BatchOwnerGuard {
                pending: self.pending.clone(),
                key,
                notify,
                taken: false,
            };
            tokio::spawn(async move {
                if !immediate && !window.is_zero() {
                    tokio::select! {
                        _ = tokio::time::sleep(window) => {}
                        _ = owner_guard.notify.notified() => {}
                    }
                }
                if let Some(batch) = owner_guard.take_batch() {
                    execute_batch(batch, gap, max_span).await;
                }
            });
        }

        let mut out = Vec::with_capacity(receivers.len());
        for rx in receivers {
            match rx.await {
                Ok(res) => out.push(res),
                Err(_) => out.push(Err(Arc::new(IoError::Fs(std::io::Error::other(
                    "range coalescer batch task dropped",
                ))))),
            }
        }
        out
    }
}

async fn execute_batch(batch: PendingBatch, gap_threshold: u64, max_span_bytes: u64) {
    let PendingBatch {
        source,
        validator,
        items,
        gap_stashes,
        ..
    } = batch;

    // Drop ranges whose caller already cancelled before the coalescing window flushed (#1393)
    // so obsolete pan/zoom requests never trigger wasted upstream GETs.
    let items: Vec<PendingItem> = items
        .into_iter()
        .filter(|item| !item.tx.is_closed())
        .collect();
    if items.is_empty() {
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
    let mut senders: Vec<Option<(RangeSliceMode, RangeResultSender)>> =
        items.into_iter().map(|it| Some((it.mode, it.tx))).collect();

    let spans = coalesce_ranges(reqs, gap_threshold, max_span_bytes);

    let deliver_span = |span: crate::backend::CoalescedSpan,
                        res: Result<RangeResponse, IoError>,
                        mut span_senders: Vec<(TileByteReq, RangeSliceMode, RangeResultSender)>,
                        gap_stashes: &[GapStashTarget]| {
        match res {
            Ok(resp) => {
                let data = &resp.bytes;
                if !gap_stashes.is_empty() && span.items.len() >= 2 {
                    for gs in gap_stashes {
                        stash_gap_blocks(gs, &span, data);
                    }
                }
                for (item, mode, tx) in span_senders.drain(..) {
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
                for (_, _, tx) in span_senders.drain(..) {
                    let _ = tx.send(Err(shared.clone()));
                }
            }
        }
    };

    let take_span_senders =
        |span: &crate::backend::CoalescedSpan,
         senders: &mut [Option<(RangeSliceMode, RangeResultSender)>]|
         -> Vec<(TileByteReq, RangeSliceMode, RangeResultSender)> {
            let mut out = Vec::with_capacity(span.items.len());
            for item in &span.items {
                if let Some((mode, tx)) = senders[item.slot].take() {
                    out.push((*item, mode, tx));
                }
            }
            out
        };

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
                deliver_span(span, res, span_senders, &gap_stashes);
            }
        }
        return;
    }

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
            deliver_span(span, res, span_senders, &gap_stashes);
        }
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
    span_senders: &mut [(TileByteReq, RangeSliceMode, RangeResultSender)],
) -> Option<Result<RangeResponse, IoError>> {
    if span_senders.iter().all(|(_, _, tx)| tx.is_closed()) {
        return None;
    }
    let all_closed = async {
        for (_, _, tx) in span_senders.iter_mut() {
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
