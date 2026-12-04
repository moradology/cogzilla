//! Cross-request byte-range coalescer for remote blobstore COGs (`s3://`, `gs://`, `az://`, `https://`).
//!
//! During interactive TMS viewport loads (e.g. MapLibre firing 12-24 parallel tile requests within
//! ~1 ms), adjacent COG blocks in the same row are owned by *different* HTTP requests. Without
//! cross-request coalescing, each request issues its own separate Range GET even when the blocks
//! sit back-to-back in the blobstore.
//!
//! `RemoteRangeCoalescer` micro-batches remote block misses per `dataset_id` over a tiny window
//! (`COGZILLA_RANGE_COALESCE_MS`, default `0` = off; set `1` or `2` ms for single-node or
//! consistent-hashed / HTTP/2-sticky HA clusters), merges all concurrent requests' byte ranges
//! through `coalesce_ranges`, executes the merged spans in parallel, and fans the exact sliced
//! `Bytes` back to each caller's `oneshot` channel.
//!
//! - Zero overhead on local files and cache hits (never called).
//! - 100% cancel-safe: dropping a caller's future simply drops its `oneshot::Receiver`; other
//!   callers in the same batch still receive their slices cleanly.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use dashmap::DashMap;
use parking_lot::Mutex;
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

/// Controls how each item in a coalesced span is sliced out of the fetched [`RangeResponse`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RangeSliceMode {
    /// Indexed TIFF/COG block reads: require the full requested byte count and fail with
    /// `TiffError::NeedMoreBytes` if the response is shorter than requested.
    ExactLength,
    /// Generic URI range reads: reuse the EOF-aware slicing rule from `byte_store.rs`
    /// (clamping to `RangeResponse::total_size` at EOF while still failing on mid-object
    /// truncation).
    EofAware,
}

struct PendingItem {
    offset: u64,
    len: u32,
    slice_mode: RangeSliceMode,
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

type PendingBatchSlot = Arc<Mutex<Option<PendingBatch>>>;
type PendingBatchMap = DashMap<u64, PendingBatchSlot, ahash::RandomState>;
type RangeResultSender = oneshot::Sender<Result<Bytes, Arc<IoError>>>;

/// Owns a newly installed [`PendingBatch`] from before `tokio::spawn` until `take_batch()`.
/// If the flusher task is dropped before taking its batch (e.g. runtime teardown before first
/// poll or mid-window), `Drop` detaches the batch, closes all oneshot senders so surviving
/// receivers wake immediately, and prunes the idle dataset slot (#1660).
struct BatchOwnerGuard {
    pending: Arc<PendingBatchMap>,
    dataset_id: u64,
    slot: PendingBatchSlot,
    notify: Arc<Notify>,
    taken: bool,
}

impl BatchOwnerGuard {
    fn take_batch(&mut self) -> Option<PendingBatch> {
        self.taken = true;
        let batch_opt = {
            let mut guard = self.slot.lock();
            if guard
                .as_ref()
                .is_some_and(|b| Arc::ptr_eq(&b.flush_notify, &self.notify))
            {
                guard.take()
            } else {
                None
            }
        };
        // Prune idle dataset slot so long-running multi-tenant servers never leak map entries.
        self.pending.remove_if(&self.dataset_id, |_, v| {
            Arc::ptr_eq(v, &self.slot) && v.lock().is_none()
        });
        batch_opt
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

    /// Submit a set of `(offset, len)` remote byte ranges for `dataset_id`, coalescing with any
    /// concurrent requests arriving within `self.window`. Returns one `Result<Bytes, Arc<IoError>>`
    /// per input range in the exact input order, requiring exact byte lengths (for indexed TIFF
    /// blocks).
    pub(crate) async fn fetch_ranges(
        &self,
        dataset_id: u64,
        source: CogSource,
        validator: Option<RemoteValidator>,
        ranges: &[(u64, u32)],
        gap_stash: Option<GapStashTarget>,
    ) -> Vec<Result<Bytes, Arc<IoError>>> {
        self.fetch_ranges_with_mode(
            dataset_id,
            source,
            validator,
            ranges,
            gap_stash,
            RangeSliceMode::ExactLength,
        )
        .await
    }

    /// Submit a set of `(offset, len)` remote byte ranges for `dataset_id` using the specified
    /// [`RangeSliceMode`], coalescing with any concurrent requests arriving within `self.window`.
    pub(crate) async fn fetch_ranges_with_mode(
        &self,
        dataset_id: u64,
        source: CogSource,
        validator: Option<RemoteValidator>,
        ranges: &[(u64, u32)],
        gap_stash: Option<GapStashTarget>,
        slice_mode: RangeSliceMode,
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
                slice_mode,
                tx,
            });
            added_bytes = added_bytes.saturating_add(len as u64);
        }

        let slot = self
            .pending
            .entry(dataset_id)
            .or_insert_with(|| Arc::new(Mutex::new(None)))
            .clone();

        let spawn_flusher = {
            let mut guard = slot.lock();
            if let Some(batch) = guard.as_mut() {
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
            } else {
                let notify = Arc::new(Notify::new());
                let immediate =
                    new_items.len() >= FLUSH_ITEM_THRESHOLD || added_bytes >= FLUSH_BYTE_THRESHOLD;
                let mut gap_stashes = Vec::new();
                if let Some(gs) = gap_stash {
                    gap_stashes.push(gs);
                }
                *guard = Some(PendingBatch {
                    source,
                    validator,
                    items: new_items,
                    total_bytes: added_bytes,
                    flush_notify: notify.clone(),
                    gap_stashes,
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
                dataset_id,
                slot,
                notify: notify.clone(),
                taken: false,
            };
            tokio::spawn(async move {
                if !immediate && !window.is_zero() {
                    tokio::select! {
                        _ = tokio::time::sleep(window) => {}
                        _ = notify.notified() => {}
                    }
                }
                let batch_opt = owner_guard.take_batch();
                if let Some(batch) = batch_opt {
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
    let mut senders: Vec<Option<(RangeSliceMode, RangeResultSender)>> = items
        .into_iter()
        .map(|it| Some((it.slice_mode, it.tx)))
        .collect();

    let spans = coalesce_ranges(reqs, gap_threshold, max_span_bytes);
    let source_uri = source.redacted_uri();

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
                for (item, slice_mode, tx) in span_senders.drain(..) {
                    if tx.is_closed() {
                        continue;
                    }
                    match slice_mode {
                        RangeSliceMode::ExactLength => {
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
                            match crate::byte_store::slice_coalesced_span_item(
                                &source_uri,
                                span.start,
                                span.end,
                                item,
                                &resp,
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
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn coalesces_concurrent_adjacent_ranges_and_prunes_pending_slot() {
        let payload: Vec<u8> = (0..65_536u32).map(|i| (i & 0xff) as u8).collect();
        let gets = Arc::new(AtomicUsize::new(0));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let payload_srv = Arc::new(payload.clone());
        let gets_srv = gets.clone();
        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let p = payload_srv.clone();
                let g = gets_srv.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 2048];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let mut start = 0usize;
                    let mut end = p.len() - 1;
                    for line in req.lines() {
                        if let Some(r) = line.strip_prefix("range: bytes=").or_else(|| line.strip_prefix("Range: bytes=")) {
                            let (s, e) = r.trim().split_once('-').unwrap();
                            start = s.parse().unwrap();
                            end = e.parse::<usize>().unwrap().min(p.len() - 1);
                        }
                    }
                    g.fetch_add(1, Ordering::SeqCst);
                    let body = &p[start..=end];
                    let mut hdr = Vec::new();
                    write!(
                        hdr,
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        p.len(),
                        body.len()
                    )
                    .unwrap();
                    let _ = sock.write_all(&hdr).await;
                    let _ = sock.write_all(body).await;
                });
            }
        });

        let client = reqwest::Client::new();
        let metrics = Arc::new(crate::backend::IoMetrics::default());
        let src = CogSource::open_remote(
            &format!("http://{addr}/test.tif"),
            client,
            None,
            metrics,
        )
        .unwrap();

        let coalescer = Arc::new(RemoteRangeCoalescer::new(
            Duration::from_millis(5),
            64 * 1024,
            4 * 1024 * 1024,
        ));

        let c1 = coalescer.clone();
        let s1 = src.clone();
        let t1 = tokio::spawn(async move {
            c1.fetch_ranges(42, s1, None, &[(100, 500)], None).await
        });
        let c2 = coalescer.clone();
        let s2 = src.clone();
        let t2 = tokio::spawn(async move {
            c2.fetch_ranges(42, s2, None, &[(700, 400)], None).await
        });

        let r1 = t1.await.unwrap();
        let r2 = t2.await.unwrap();
        assert_eq!(r1[0].as_ref().unwrap().as_ref(), &payload[100..600]);
        assert_eq!(r2[0].as_ref().unwrap().as_ref(), &payload[700..1100]);
        assert_eq!(gets.load(Ordering::SeqCst), 1, "two concurrent adjacent ranges must coalesce into 1 GET");
        assert_eq!(coalescer.pending_len(), 0, "idle dataset slot must be pruned after batch");
        srv.abort();
    }

    #[tokio::test]
    async fn cancelled_callers_are_pruned_before_dispatch_1393() {
        use std::io::Write;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let payload: Arc<Vec<u8>> = Arc::new((0..8192u32).map(|i| (i & 0xFF) as u8).collect());
        let gets = Arc::new(AtomicUsize::new(0));
        let last_range: Arc<std::sync::Mutex<Option<(usize, usize)>>> =
            Arc::new(std::sync::Mutex::new(None));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let p_srv = payload.clone();
        let g_srv = gets.clone();
        let r_srv = last_range.clone();
        let srv = tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                let p = p_srv.clone();
                let g = g_srv.clone();
                let r = r_srv.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 2048];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let mut start = 0usize;
                    let mut end = p.len() - 1;
                    for line in req.lines() {
                        if let Some(rng) = line
                            .strip_prefix("range: bytes=")
                            .or_else(|| line.strip_prefix("Range: bytes="))
                        {
                            let (s, e) = rng.trim().split_once('-').unwrap();
                            start = s.parse().unwrap();
                            end = e.parse::<usize>().unwrap().min(p.len() - 1);
                        }
                    }
                    g.fetch_add(1, Ordering::SeqCst);
                    *r.lock().unwrap() = Some((start, end));
                    let body = &p[start..=end];
                    let mut hdr = Vec::new();
                    write!(
                        hdr,
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        p.len(),
                        body.len()
                    )
                    .unwrap();
                    let _ = sock.write_all(&hdr).await;
                    let _ = sock.write_all(body).await;
                });
            }
        });

        let client = reqwest::Client::new();
        let metrics = Arc::new(crate::backend::IoMetrics::default());
        let src = CogSource::open_remote(
            &format!("http://{addr}/test.tif"),
            client,
            None,
            metrics,
        )
        .unwrap();

        let coalescer = Arc::new(RemoteRangeCoalescer::new(
            Duration::from_millis(25),
            64 * 1024,
            4 * 1024 * 1024,
        ));

        // 1. All callers cancel before the window flushes -> 0 upstream GETs.
        {
            let c1 = coalescer.clone();
            let s1 = src.clone();
            let h1 = tokio::spawn(async move {
                c1.fetch_ranges(100, s1, None, &[(100, 200)], None).await
            });
            tokio::time::sleep(Duration::from_millis(5)).await;
            h1.abort();
            let _ = h1.await;
            tokio::time::sleep(Duration::from_millis(45)).await;
            assert_eq!(
                gets.load(Ordering::SeqCst),
                0,
                "fully cancelled batch must issue 0 upstream GETs"
            );
        }

        // 2. One of two callers cancels before flush -> only the live caller's range is fetched.
        {
            let c1 = coalescer.clone();
            let s1 = src.clone();
            let h_cancel = tokio::spawn(async move {
                c1.fetch_ranges(101, s1, None, &[(100, 200)], None).await
            });
            let c2 = coalescer.clone();
            let s2 = src.clone();
            let h_live = tokio::spawn(async move {
                c2.fetch_ranges(101, s2, None, &[(1000, 300)], None).await
            });
            tokio::time::sleep(Duration::from_millis(5)).await;
            h_cancel.abort();
            let _ = h_cancel.await;
            let res = h_live.await.unwrap();
            assert_eq!(res[0].as_ref().unwrap().as_ref(), &payload[1000..1300]);
            assert_eq!(gets.load(Ordering::SeqCst), 1);
            assert_eq!(
                *last_range.lock().unwrap(),
                Some((1000, 1299)),
                "cancelled range (100..300) must be pruned before dispatch"
            );
        }

        srv.abort();
    }

    #[test]
    fn accessors_and_stash_gap_blocks_behavior() {
        let off = RemoteRangeCoalescer::new(Duration::ZERO, 1024, 65536);
        assert!(!off.is_enabled());
        assert_eq!(off.gap_threshold(), 1024);
        assert_eq!(off.max_span_bytes(), 65536);
        assert!(format!("{off:?}").contains("RemoteRangeCoalescer"));

        let on = RemoteRangeCoalescer::new(Duration::from_millis(2), 1024, 65536);
        assert!(on.is_enabled());

        // stash_gap_blocks populates only unrequested, non-empty intermediate blocks inside span.
        let raw_cache = Arc::new(RawBlockCache::new(64 * 1024));
        let tile_offsets = [100u64, 200, 300, 400, 500];
        let tile_byte_counts = [50u32, 0, 50, 50, 50];
        let phys_index = PhysicalBlockIndex::build(&tile_offsets, &tile_byte_counts);
        let gs = GapStashContext {
            raw_cache: &raw_cache,
            dataset_id: 7,
            ifd_idx: 0,
            decoded_block_bytes: 256,
            tile_offsets: &tile_offsets,
            tile_byte_counts: &tile_byte_counts,
            phys_index: &phys_index,
        };
        let span = crate::backend::CoalescedSpan {
            start: 100,
            end: 450,
            items: vec![
                TileByteReq { slot: 0, offset: 100, len: 50 },
                TileByteReq { slot: 1, offset: 400, len: 50 },
            ],
        };
        let data = Bytes::from((0..350u32).map(|i| (i & 0xff) as u8).collect::<Vec<u8>>());
        stash_gap_blocks_indexed(&gs, &span, &data);

        // Tile 0 & 3 were requested -> not stashed; tile 1 has len=0 -> skipped;
        // tile 4 is outside span -> skipped; ONLY tile 2 (offset 300, len 50) is stashed!
        use crate::BlockKey;
        assert!(raw_cache.get(&BlockKey { dataset_id: 7, ifd_idx: 0, tile_idx: 0 }).is_none());
        assert!(raw_cache.get(&BlockKey { dataset_id: 7, ifd_idx: 0, tile_idx: 1 }).is_none());
        assert!(raw_cache.get(&BlockKey { dataset_id: 7, ifd_idx: 0, tile_idx: 3 }).is_none());
        assert!(raw_cache.get(&BlockKey { dataset_id: 7, ifd_idx: 0, tile_idx: 4 }).is_none());
        let stashed = raw_cache
            .get(&BlockKey { dataset_id: 7, ifd_idx: 0, tile_idx: 2 })
            .expect("gap block tile 2 should be stashed");
        assert_eq!(stashed.as_ref(), &data[200..250]);
    }

    #[tokio::test]
    async fn empty_ranges_multi_span_order_and_error_fanout() {
        let payload: Arc<Vec<u8>> = Arc::new((0..4096u32).map(|i| (i & 0xff) as u8).collect());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let p_srv = Arc::clone(&payload);
        let srv = tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                let p = Arc::clone(&p_srv);
                tokio::spawn(async move {
                    let mut buf = [0u8; 2048];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let path = req
                        .lines()
                        .next()
                        .and_then(|l| l.split_whitespace().nth(1))
                        .unwrap_or("/");
                    if path == "/missing.tif" {
                        let _ = sock
                            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                            .await;
                        return;
                    }
                    let mut start = 0usize;
                    let mut end = p.len() - 1;
                    for line in req.lines() {
                        if let Some(r) = line
                            .strip_prefix("range: bytes=")
                            .or_else(|| line.strip_prefix("Range: bytes="))
                        {
                            let (s, e) = r.trim().split_once('-').unwrap();
                            start = s.parse().unwrap();
                            end = e.parse::<usize>().unwrap().min(p.len() - 1);
                        }
                    }
                    let body = &p[start..=end];
                    let mut hdr = Vec::new();
                    write!(
                        hdr,
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        p.len(),
                        body.len()
                    )
                    .unwrap();
                    let _ = sock.write_all(&hdr).await;
                    let _ = sock.write_all(body).await;
                });
            }
        });

        let client = reqwest::Client::new();
        let metrics = Arc::new(crate::backend::IoMetrics::default());
        let ok_src = CogSource::open_remote(
            &format!("http://{addr}/ok.tif"),
            client.clone(),
            None,
            Arc::clone(&metrics),
        )
        .unwrap();
        let bad_src = CogSource::open_remote(
            &format!("http://{addr}/missing.tif"),
            client,
            None,
            metrics,
        )
        .unwrap();

        // Small gap_threshold (64) forces two separate spans dispatched in parallel.
        let coalescer = RemoteRangeCoalescer::new(Duration::ZERO, 64, 4096);

        // 1. Empty input returns empty Vec immediately without creating a pending slot.
        assert!(coalescer.fetch_ranges(1, ok_src.clone(), None, &[], None).await.is_empty());
        assert_eq!(coalescer.pending_len(), 0);

        // 2. Multi-span batch preserves exact input order even when second range is earlier.
        let res = coalescer
            .fetch_ranges(2, ok_src, None, &[(2000, 100), (100, 50)], None)
            .await;
        assert_eq!(res.len(), 2);
        assert_eq!(res[0].as_ref().unwrap().as_ref(), &payload[2000..2100]);
        assert_eq!(res[1].as_ref().unwrap().as_ref(), &payload[100..150]);
        assert_eq!(coalescer.pending_len(), 0);

        // 3. Error fan-out delivers the 404 to every coalesced item in the span.
        let errs = coalescer
            .fetch_ranges(3, bad_src, None, &[(0, 16), (16, 16)], None)
            .await;
        assert_eq!(errs.len(), 2);
        for item in errs {
            let e = item.unwrap_err();
            assert!(matches!(e.root(), IoError::HttpStatus { status: 404, .. }));
        }
        assert_eq!(coalescer.pending_len(), 0);

        srv.abort();
    }

    #[tokio::test]
    async fn coalescer_aborts_inflight_range_get_when_all_callers_cancel() {
        use std::io::Write as _;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let aborts = Arc::new(AtomicUsize::new(0));
        let started = Arc::new(tokio::sync::Notify::new());
        let payload = Arc::new(vec![0x5Au8; 64 * 1024]);

        let aborts_srv = aborts.clone();
        let started_srv = started.clone();
        let payload_srv = payload.clone();
        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let ab = aborts_srv.clone();
                let st = started_srv.clone();
                let p = payload_srv.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 2048];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let (mut start, mut end) = (0usize, p.len() - 1);
                    for line in req.lines() {
                        if let Some(rest) = line
                            .strip_prefix("range: bytes=")
                            .or_else(|| line.strip_prefix("Range: bytes="))
                            && let Some((s, e)) = rest.split_once('-')
                        {
                            start = s.parse().unwrap();
                            end = e.parse::<usize>().unwrap().min(p.len() - 1);
                        }
                    }
                    let body = &p[start..=end];
                    let mut hdr = Vec::new();
                    write!(
                        hdr,
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        p.len(),
                        body.len()
                    )
                    .unwrap();
                    if sock.write_all(&hdr).await.is_err() {
                        ab.fetch_add(1, Ordering::SeqCst);
                        return;
                    }
                    st.notify_waiters();
                    // Trickle 1 KiB every 15ms so caller cancellation occurs mid-flight.
                    for chunk in body.chunks(1024) {
                        tokio::time::sleep(Duration::from_millis(15)).await;
                        if sock.write_all(chunk).await.is_err() {
                            ab.fetch_add(1, Ordering::SeqCst);
                            return;
                        }
                    }
                });
            }
        });

        let client = reqwest::Client::new();
        let metrics = Arc::new(crate::backend::IoMetrics::default());
        let src = CogSource::open_remote(
            &format!("http://{addr}/trickle.tif"),
            client,
            None,
            metrics,
        )
        .unwrap();

        let coalescer = Arc::new(RemoteRangeCoalescer::new(
            Duration::from_millis(2),
            64 * 1024,
            4 * 1024 * 1024,
        ));

        // 1. All callers cancel mid-flight -> upstream socket must be aborted promptly.
        let c1 = coalescer.clone();
        let s1 = src.clone();
        let h1 = tokio::spawn(async move {
            c1.fetch_ranges(200, s1, None, &[(0, 32 * 1024)], None).await
        });
        started.notified().await;
        h1.abort();
        let _ = h1.await;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while aborts.load(Ordering::SeqCst) < 1 && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(
            aborts.load(Ordering::SeqCst),
            1,
            "mid-flight range GET must abort when all callers cancel"
        );

        // 2. One of two coalesced callers cancels mid-flight -> survivor still gets full bytes.
        let c_a = coalescer.clone();
        let s_a = src.clone();
        let h_cancel = tokio::spawn(async move {
            c_a.fetch_ranges(201, s_a, None, &[(0, 2048)], None).await
        });
        let c_b = coalescer.clone();
        let s_b = src.clone();
        let h_live = tokio::spawn(async move {
            c_b.fetch_ranges(201, s_b, None, &[(2048, 2048)], None).await
        });
        started.notified().await;
        h_cancel.abort();
        let _ = h_cancel.await;
        let res = h_live.await.unwrap();
        assert_eq!(res[0].as_ref().unwrap().len(), 2048);
        assert_eq!(
            aborts.load(Ordering::SeqCst),
            1,
            "surviving caller must keep the in-flight range GET alive"
        );

        srv.abort();
    }

    #[test]
    fn flusher_drop_before_dispatch_detaches_batch_and_wakes_waiters_1660() {
        use std::future::Future;
        use std::task::{Context, Poll, Waker};

        let dir = std::env::temp_dir().join(format!(
            "cogzilla-coalescer-1660-flusher-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let file_path = dir.join("dummy.bin");
        std::fs::write(&file_path, b"0123456789abcdef").unwrap();
        let src = CogSource::open_local(&file_path).unwrap();

        // Exercise both (1) runtime teardown before the spawned flusher is ever polled, and
        // (2) runtime teardown after the flusher has entered its timer wait.
        for poll_flusher_once in [false, true] {
            let coalescer = Arc::new(RemoteRangeCoalescer::new(
                Duration::from_millis(20),
                64 * 1024,
                4 * 1024 * 1024,
            ));

            let rt_a = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();

            let mut fut1 = Box::pin(coalescer.fetch_ranges(99, src.clone(), None, &[(0, 4)], None));
            let mut fut2 = Box::pin(coalescer.fetch_ranges(99, src.clone(), None, &[(4, 4)], None));
            let mut cx = Context::from_waker(Waker::noop());

            {
                let _enter = rt_a.enter();
                assert!(matches!(fut1.as_mut().poll(&mut cx), Poll::Pending));
                assert!(matches!(fut2.as_mut().poll(&mut cx), Poll::Pending));
            }
            assert_eq!(coalescer.pending_len(), 1);

            if poll_flusher_once {
                rt_a.block_on(tokio::task::yield_now());
            }

            // Shut down runtime A before the 60s coalesce window expires.
            rt_a.shutdown_background();

            // Dropping the flusher task must detach the batch, prune the pending slot, and wake
            // both surviving receivers with an error instead of stranding them.
            assert_eq!(
                coalescer.pending_len(),
                0,
                "pending map must be empty after flusher drop (poll_flusher_once={poll_flusher_once})"
            );

            let rt_b = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let (r1, r2) = rt_b.block_on(async {
                tokio::time::timeout(Duration::from_millis(200), async { (fut1.await, fut2.await) })
                    .await
                    .expect("surviving waiters must not hang after flusher drop")
            });
            assert!(r1[0].is_err());
            assert!(r2[0].is_err());

            // Reusing the *original* coalescer on runtime B must elect a new flusher and succeed cleanly.
            let ok = rt_b.block_on(async {
                tokio::time::timeout(
                    Duration::from_millis(500),
                    coalescer.fetch_ranges(99, src.clone(), None, &[(0, 4)], None),
                )
                .await
                .expect("reused coalescer must elect a new flusher after teardown")
            });
            assert_eq!(ok[0].as_ref().unwrap().as_ref(), b"0123");
            assert_eq!(coalescer.pending_len(), 0);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn local_file_atomic_replacement_never_coalesces_stale_fd_1660() {
        use std::future::Future;
        use std::task::{Context, Waker};

        let dir = std::env::temp_dir().join(format!(
            "cogzilla-coalescer-1660-local-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let target = dir.join("tile.bin");
        let replacement = dir.join("tile.bin.new");
        let uri = target.to_string_lossy().to_string();

        let store =
            crate::CogStore::new(1024 * 1024).with_range_coalesce_window(Duration::from_secs(10));

        // 1. fetch_uri_range path: start A, drop A, atomically replace with same-length B, fetch B.
        std::fs::write(&target, b"AAAAAAAA").unwrap();
        {
            let mut fut_a = Box::pin(store.fetch_uri_range(&uri, 0, 8));
            let mut cx = Context::from_waker(Waker::noop());
            let _ = fut_a.as_mut().poll(&mut cx);
            drop(fut_a);
        }
        std::fs::write(&replacement, b"BBBBBBBB").unwrap();
        std::fs::rename(&replacement, &target).unwrap();
        let got = tokio::time::timeout(Duration::from_millis(500), store.fetch_uri_range(&uri, 0, 8))
            .await
            .expect("local fetch_uri_range must bypass 10s remote coalesce window")
            .unwrap();
        assert_eq!(got.as_ref(), b"BBBBBBBB");

        // 2. single-range fetch_uri_ranges path: same atomic replacement sequence.
        std::fs::write(&replacement, b"CCCCCCCC").unwrap();
        std::fs::rename(&replacement, &target).unwrap();
        let got_multi = tokio::time::timeout(
            Duration::from_millis(500),
            store.fetch_uri_ranges(&uri, &[(0, 8)]),
        )
        .await
        .expect("local fetch_uri_ranges must bypass 10s remote coalesce window")
        .unwrap();
        assert_eq!(got_multi.len(), 1);
        assert_eq!(got_multi[0].as_ref(), b"CCCCCCCC");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn eof_206_preserves_total_size_for_uri_reads_while_rejecting_truncation_and_exact_blocks_1997() {
        let payload = b"0123456789";
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let srv = tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut buf = [0u8; 2048];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let path = req
                        .lines()
                        .next()
                        .and_then(|l| l.split_whitespace().nth(1))
                        .unwrap_or("/");
                    let (body, total_size) = match path {
                        "/eof10.bin" => (&payload[8..10], 10usize),
                        "/truncated100.bin" => (&payload[8..10], 100usize),
                        _ => {
                            let _ = sock
                                .write_all(
                                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                )
                                .await;
                            return;
                        }
                    };
                    let mut hdr = Vec::new();
                    write!(
                        hdr,
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 8-9/{total_size}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    )
                    .unwrap();
                    let _ = sock.write_all(&hdr).await;
                    let _ = sock.write_all(body).await;
                });
            }
        });

        let eof_url = format!("http://{addr}/eof10.bin");
        let trunc_url = format!("http://{addr}/truncated100.bin");

        let direct_store = crate::CogStore::builder()
            .allowlist(crate::UrlAllowlist::allow_all())
            .build();
        let coalesced_store = crate::CogStore::builder()
            .allowlist(crate::UrlAllowlist::allow_all())
            .build()
            .with_range_coalesce_window(Duration::from_millis(2));

        // 1. Direct path and coalesced URI read both return the 2 EOF bytes for [8, 16) on a 10-byte object.
        let direct = direct_store.fetch_uri_range(&eof_url, 8, 16).await.unwrap();
        assert_eq!(direct.as_ref(), b"89");

        let coalesced = coalesced_store.fetch_uri_range(&eof_url, 8, 16).await.unwrap();
        assert_eq!(coalesced.as_ref(), b"89");

        let coalesced_multi = coalesced_store
            .fetch_uri_ranges(&eof_url, &[(8, 8)])
            .await
            .unwrap();
        assert_eq!(coalesced_multi.len(), 1);
        assert_eq!(coalesced_multi[0].as_ref(), b"89");

        // 2. Genuine mid-object truncation (total_size=100, only 2 bytes returned) must still fail.
        let trunc_err = coalesced_store
            .fetch_uri_range(&trunc_url, 8, 16)
            .await
            .unwrap_err();
        assert!(
            matches!(trunc_err.root(), IoError::Transport(msg) if msg.contains("short multi-range response")),
            "expected Transport short-response error for mid-object truncation, got {trunc_err:?}"
        );

        // 3. Indexed TIFF block path (RangeSliceMode::ExactLength) still requires full length.
        let client = reqwest::Client::new();
        let metrics = Arc::new(crate::backend::IoMetrics::default());
        let src = CogSource::open_remote(&eof_url, client, None, metrics).unwrap();
        let coalescer = RemoteRangeCoalescer::new(Duration::from_millis(2), 64 * 1024, 4 * 1024 * 1024);
        let exact_res = coalescer.fetch_ranges(77, src, None, &[(8, 8)], None).await;
        let exact_err = exact_res[0].as_ref().unwrap_err();
        assert!(
            matches!(
                exact_err.root(),
                IoError::Tiff(cogzilla_tiff::TiffError::NeedMoreBytes {
                    required: 16,
                    available: 10,
                })
            ),
            "expected NeedMoreBytes for exact-length TIFF block read, got {exact_err:?}"
        );

        srv.abort();
    }
}
