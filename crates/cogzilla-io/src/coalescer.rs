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

use crate::backend::{CogSource, IoError, RemoteValidator, TileByteReq, coalesce_ranges};
use crate::cache::{BlockKey, RawBlockCache};

const DEFAULT_COALESCE_MS: u64 = 0;
const FLUSH_ITEM_THRESHOLD: usize = 32;
const FLUSH_BYTE_THRESHOLD: u64 = 2 * 1024 * 1024;

struct PendingItem {
    offset: u64,
    len: u32,
    tx: oneshot::Sender<Result<Bytes, Arc<IoError>>>,
}

/// Optional IFD block table for opportunistic gap-block stashing into L2 `RawBlockCache`.
#[derive(Clone)]
pub(crate) struct GapStashTarget {
    pub raw_cache: Arc<RawBlockCache>,
    pub dataset_id: u64,
    pub ifd_idx: u16,
    pub decoded_block_bytes: usize,
    pub tile_offsets: Arc<[u64]>,
    pub tile_byte_counts: Arc<[u32]>,
}

struct PendingBatch {
    source: CogSource,
    validator: Option<RemoteValidator>,
    items: Vec<PendingItem>,
    total_bytes: u64,
    flush_notify: Arc<Notify>,
    gap_stash: Option<GapStashTarget>,
}

type PendingBatchSlot = Arc<Mutex<Option<PendingBatch>>>;
type PendingBatchMap = DashMap<u64, PendingBatchSlot, ahash::RandomState>;
type RangeResultSender = oneshot::Sender<Result<Bytes, Arc<IoError>>>;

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
    /// per input range in the exact input order.
    pub(crate) async fn fetch_ranges(
        &self,
        dataset_id: u64,
        source: CogSource,
        validator: Option<RemoteValidator>,
        ranges: &[(u64, u32)],
        gap_stash: Option<GapStashTarget>,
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
            new_items.push(PendingItem { offset, len, tx });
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
                if batch.gap_stash.is_none() {
                    batch.gap_stash = gap_stash;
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
                *guard = Some(PendingBatch {
                    source,
                    validator,
                    items: new_items,
                    total_bytes: added_bytes,
                    flush_notify: notify.clone(),
                    gap_stash,
                });
                Some((notify, immediate))
            }
        };

        if let Some((notify, immediate)) = spawn_flusher {
            let window = self.window;
            let gap = self.gap_threshold;
            let max_span = self.max_span_bytes;
            let slot_clone = slot.clone();
            let pending_map = self.pending.clone();
            tokio::spawn(async move {
                if !immediate && !window.is_zero() {
                    tokio::select! {
                        _ = tokio::time::sleep(window) => {}
                        _ = notify.notified() => {}
                    }
                }
                let batch_opt = slot_clone.lock().take();
                // Prune idle dataset slot so long-running multi-tenant servers never leak map entries.
                pending_map.remove_if(&dataset_id, |_, v| {
                    Arc::ptr_eq(v, &slot_clone) && v.lock().is_none()
                });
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
        gap_stash,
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
    let mut senders: Vec<Option<RangeResultSender>> =
        items.into_iter().map(|it| Some(it.tx)).collect();

    let spans = coalesce_ranges(reqs, gap_threshold, max_span_bytes);

    let deliver_span = |span: crate::backend::CoalescedSpan,
                        res: Result<Bytes, IoError>,
                        senders: &mut [Option<RangeResultSender>],
                        gap_stash: Option<&GapStashTarget>| {
        match res {
            Ok(data) => {
                if let Some(gs) = gap_stash
                    && span.items.len() >= 2
                {
                    stash_gap_blocks(gs, &span, &data);
                }
                for item in span.items {
                    let Some(tx) = senders[item.slot].take() else {
                        continue;
                    };
                    if tx.is_closed() {
                        continue;
                    }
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
            }
            Err(e) => {
                let shared = Arc::new(e);
                for item in span.items {
                    if let Some(tx) = senders[item.slot].take() {
                        let _ = tx.send(Err(shared.clone()));
                    }
                }
            }
        }
    };

    if spans.len() == 1 {
        if let Some(span) = spans.into_iter().next() {
            let res = source
                .fetch_range_with_meta(span.start, span.end, validator.as_ref())
                .await
                .map(|r| r.bytes);
            deliver_span(span, res, &mut senders, gap_stash.as_ref());
        }
        return;
    }

    let mut join_set = tokio::task::JoinSet::new();
    for span in spans {
        let src = source.clone();
        let rv = validator.clone();
        join_set.spawn(async move {
            let res = src
                .fetch_range_with_meta(span.start, span.end, rv.as_ref())
                .await
                .map(|r| r.bytes);
            (span, res)
        });
    }

    while let Some(joined) = join_set.join_next().await {
        if let Ok((span, res)) = joined {
            deliver_span(span, res, &mut senders, gap_stash.as_ref());
        }
    }
}

fn stash_gap_blocks(gs: &GapStashTarget, span: &crate::backend::CoalescedSpan, data: &Bytes) {
    let requested_bytes: u64 = span.items.iter().map(|i| i.len as u64).sum();
    if span.end.saturating_sub(span.start) <= requested_bytes {
        return;
    }
    let n_blocks = gs.tile_offsets.len().min(gs.tile_byte_counts.len());
    if n_blocks > 16_384 {
        return;
    }
    let req_offs: Vec<u64> = span.items.iter().map(|i| i.offset).collect();
    for tidx in 0..n_blocks {
        let off = gs.tile_offsets[tidx];
        let len = gs.tile_byte_counts[tidx];
        if len == 0 || off < span.start {
            continue;
        }
        let end = off.saturating_add(len as u64);
        if end > span.end || req_offs.contains(&off) {
            continue;
        }
        let rel_start = (off - span.start) as usize;
        let rel_end = rel_start + len as usize;
        if rel_end <= data.len() {
            gs.raw_cache.put(
                BlockKey {
                    dataset_id: gs.dataset_id,
                    ifd_idx: gs.ifd_idx,
                    tile_idx: tidx as u32,
                },
                Bytes::copy_from_slice(&data[rel_start..rel_end]),
                gs.decoded_block_bytes,
            );
        }
    }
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
}
