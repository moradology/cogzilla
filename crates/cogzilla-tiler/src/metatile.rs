//! Demand-driven batching of compatible native tile renders.
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use bytes::Bytes;
use cogzilla_io::{BatchingBudget, with_batching_budget};
use futures_util::future::{BoxFuture, join_all};
use tokio::sync::{oneshot, watch};
use tokio::time::Instant;

use crate::{RenderStyle, TilerError};

pub type Tile = (u32, u32);

#[derive(Clone, Debug, Hash, Eq, PartialEq)]
pub struct MetatileCompatKey {
    pub source_uri: String,
    pub validator_or_gen: u64,
    pub z: u8,
    pub tms_id: String,
    pub tile_size: u32,
    pub ifd_idx: usize,
    /// Identity of all pre-encoding render options.
    pub render_fingerprint: String,
}

pub fn is_metatile_eligible(style: &RenderStyle, gpu: bool, rotated: bool) -> bool {
    gpu || rotated
        || match style {
            RenderStyle::Dem { .. }
            | RenderStyle::Speckle { .. }
            | RenderStyle::ComplexCoherence { .. } => true,
            RenderStyle::ExprVm { prog, .. } => prog.halo_pixels() > 0,
            RenderStyle::ExprRgb { progs, .. } => progs.iter().any(|p| p.halo_pixels() > 0),
            RenderStyle::ExprMulti { progs } => progs.iter().any(|p| p.halo_pixels() > 0),
            _ => false,
        }
}

fn neighbors((x, y): Tile) -> impl Iterator<Item = Tile> {
    [
        x.checked_sub(1).map(|v| (v, y)),
        x.checked_add(1).map(|v| (v, y)),
        y.checked_sub(1).map(|v| (x, v)),
        y.checked_add(1).map(|v| (x, v)),
    ]
    .into_iter()
    .flatten()
}

/// Greedily grow four-connected components, counting only distinct requested tiles.
pub fn cluster_tiles(
    tiles: impl IntoIterator<Item = Tile>,
    max_dim: u32,
    min_fill_ratio: f64,
) -> Vec<Vec<Tile>> {
    let mut remaining: BTreeSet<_> = tiles.into_iter().collect();
    let mut clusters = Vec::new();
    while let Some(seed) = remaining.pop_first() {
        let mut cluster = vec![seed];
        let (mut min, mut max) = (seed, seed);
        let mut frontier = BTreeSet::from_iter(neighbors(seed));
        while let Some(tile) = frontier.iter().copied().find(|&(x, y)| {
            let width = u64::from(max.0.max(x) - min.0.min(x)) + 1;
            let height = u64::from(max.1.max(y) - min.1.min(y)) + 1;
            remaining.contains(&(x, y))
                && width <= max_dim.into()
                && height <= max_dim.into()
                && (cluster.len() + 1) as f64 >= min_fill_ratio * width as f64 * height as f64
        }) {
            remaining.remove(&tile);
            frontier.remove(&tile);
            min = (min.0.min(tile.0), min.1.min(tile.1));
            max = (max.0.max(tile.0), max.1.max(tile.1));
            cluster.push(tile);
            frontier.extend(neighbors(tile));
        }
        clusters.push(cluster);
    }
    clusters
}

#[derive(Copy, Clone, Debug)]
pub struct TileRow {
    pub first_x: u32,
    pub y: u32,
    pub columns: u32,
}

/// Slice a tile from a rectangular RGBA8 image padded on all sides by `halo` pixels.
/// Coordinates are tile offsets relative to the top-left interior tile.
pub fn slice_metatile_rgba(
    rgba: &[u8],
    width: usize,
    height: usize,
    size: usize,
    tile: Tile,
    halo: usize,
) -> Option<Bytes> {
    let stride = width.checked_mul(4)?;
    if size == 0 || rgba.len() != stride.checked_mul(height)? {
        return None;
    }
    let x = (tile.0 as usize).checked_mul(size)?.checked_add(halo)?;
    let y = (tile.1 as usize).checked_mul(size)?.checked_add(halo)?;
    if x.checked_add(size)? > width.checked_sub(halo)?
        || y.checked_add(size)? > height.checked_sub(halo)?
    {
        return None;
    }
    let mut out = Vec::with_capacity(size * size * 4);
    for line in rgba.chunks_exact(stride).skip(y).take(size) {
        out.extend_from_slice(&line[x * 4..(x + size) * 4]);
    }
    Some(out.into())
}

type RowRenderer =
    Arc<dyn Fn(TileRow) -> BoxFuture<'static, Result<Bytes, TilerError>> + Send + Sync>;
type TileResult = Result<Bytes, Arc<TilerError>>;
#[derive(Debug)]
struct Demand {
    result: oneshot::Sender<Option<TileResult>>,
    cancelled: oneshot::Receiver<()>,
}
type Requests = BTreeMap<Tile, Vec<Demand>>;

#[derive(Debug)]
struct Queue {
    requests: Requests,
    deadline: watch::Sender<Instant>,
    waiting: bool,
}

impl Queue {
    fn has_pending_neighbor(&self, tile: Tile) -> bool {
        neighbors(tile).any(|n| {
            self.requests
                .get(&n)
                .is_some_and(|ds| ds.iter().any(|d| !d.result.is_closed()))
        })
    }
}

// A collector can disappear before its first poll during runtime shutdown.
// Release queued channels so an engine reused on another runtime can retry.
struct Collector {
    scheduler: Arc<DynamicMetatileScheduler>,
    key: MetatileCompatKey,
    armed: bool,
}

impl Drop for Collector {
    fn drop(&mut self) {
        if self.armed {
            self.scheduler.queues().remove(&self.key);
        }
    }
}

/// A solitary request runs on the next executor turn. Only observed adjacent demand
/// opens a timed collection window.
#[derive(Debug)]
pub struct DynamicMetatileScheduler {
    window: Duration,
    queues: Mutex<HashMap<MetatileCompatKey, Queue>>,
}

impl DynamicMetatileScheduler {
    pub fn new(window: Duration) -> Self {
        Self {
            window,
            queues: Default::default(),
        }
    }

    fn queues(&self) -> MutexGuard<'_, HashMap<MetatileCompatKey, Queue>> {
        self.queues
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The callback renders one rectangular row strip (including any unrequested holes)
    /// into tightly packed, already halo-cropped RGBA8 at the key's tile size.
    pub async fn render_metatile_rows<F, Fut>(
        self: &Arc<Self>,
        key: MetatileCompatKey,
        tile: Tile,
        render: F,
    ) -> Result<Bytes, TilerError>
    where
        F: Fn(TileRow) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Bytes, TilerError>> + Send + 'static,
    {
        self.render_metatile_rows_if(key, tile, |_| true, render)
            .await
    }

    /// Split a proposed strip into single tiles when its grid is incompatible.
    pub async fn render_metatile_rows_if<F, Fut>(
        self: &Arc<Self>,
        key: MetatileCompatKey,
        tile: Tile,
        can_merge: impl Fn(TileRow) -> bool + Send + Sync + 'static,
        render: F,
    ) -> Result<Bytes, TilerError>
    where
        F: Fn(TileRow) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Bytes, TilerError>> + Send + 'static,
    {
        if key.tile_size == 0 {
            return Err(TilerError::BadRequest(
                "metatile tile size must be positive".into(),
            ));
        }
        // Reader::render enforces a pixel dimension limit on each strip.
        let max_dim = (crate::reader::MAX_GEOTIFF_RENDER_DIM / key.tile_size).clamp(1, 4);
        let single = TileRow {
            first_x: tile.0,
            y: tile.1,
            columns: 1,
        };
        let render: RowRenderer = Arc::new(move |row| Box::pin(render(row)));
        if max_dim == 1 {
            return render(single).await;
        }
        let (result, rx) = oneshot::channel();
        let (_alive, cancelled) = oneshot::channel();
        let budget = cogzilla_io::current_batching_deadline();
        let mut collector = None;
        {
            let mut queues = self.queues();
            let queue = queues.entry(key.clone()).or_insert_with(|| {
                let window_end = Instant::now() + self.window;
                let (deadline, rx) = watch::channel(budget.unwrap_or(window_end).min(window_end));
                collector = Some(rx);
                Queue {
                    requests: Requests::new(),
                    deadline,
                    waiting: false,
                }
            });
            if queue.waiting && !queue.has_pending_neighbor(tile) {
                let _ = result.send(None);
            } else {
                queue
                    .requests
                    .entry(tile)
                    .or_default()
                    .push(Demand { result, cancelled });
                if let Some(limit) = budget {
                    queue.deadline.send_if_modified(|deadline| {
                        if limit >= *deadline {
                            return false;
                        }
                        *deadline = limit;
                        true
                    });
                }
            }
        }
        if let Some(deadline) = collector {
            let mut owner = Collector {
                scheduler: self.clone(),
                key,
                armed: true,
            };
            let render = render.clone();
            tokio::spawn(async move {
                let mut requests = owner.scheduler.collect(&owner.key, deadline).await;
                owner.armed = false;
                for cluster in cluster_tiles(requests.keys().copied(), max_dim, 0.5) {
                    let group = cluster
                        .into_iter()
                        .filter_map(|t| requests.remove(&t).map(|ds| (t, ds)))
                        .collect();
                    start_cluster(group, owner.key.tile_size, &can_merge, &render);
                }
                drop(owner);
            });
        }
        let response = {
            let _wait = cogzilla_io::track_upstream_wait();
            rx.await
                .map_err(|_| TilerError::Upstream("metatile worker stopped".into()))?
        };
        if let Some(result) = response {
            return result.map_err(TilerError::Shared);
        }
        // Isolated demand resumes on the requesting task with its original I/O budget.
        render(single).await
    }

    async fn collect(
        &self,
        key: &MetatileCompatKey,
        mut deadline: watch::Receiver<Instant>,
    ) -> Requests {
        tokio::task::yield_now().await;
        {
            let mut queues = self.queues();
            let Some(queue) = queues.get_mut(key) else {
                return Requests::new();
            };
            let singles: Vec<_> = queue
                .requests
                .keys()
                .copied()
                .filter(|&t| !queue.has_pending_neighbor(t))
                .collect();
            for tile in singles {
                let Some(demands) = queue.requests.remove(&tile) else {
                    continue;
                };
                for demand in demands {
                    let _ = demand.result.send(None);
                }
            }
            if queue.requests.is_empty() {
                queues.remove(key);
                return Requests::new();
            }
            queue.waiting = true;
        }
        loop {
            let end = *deadline.borrow_and_update();
            if end <= Instant::now() {
                break;
            }
            tokio::select! {
                _ = tokio::time::sleep_until(end) => break,
                _ = deadline.changed() => {}
            }
        }
        let Some(queue) = self.queues().remove(key) else {
            return Requests::new();
        };
        let mut requests = queue.requests;
        requests.retain(|_, ds| {
            ds.retain(|d| !d.result.is_closed());
            !ds.is_empty()
        });
        requests
    }
}

fn start_cluster(
    requests: Requests,
    size: u32,
    check: &impl Fn(TileRow) -> bool,
    render: &RowRenderer,
) {
    let mut rows = BTreeMap::<u32, BTreeMap<u32, Vec<Demand>>>::new();
    for ((x, y), demands) in requests {
        rows.entry(y).or_default().insert(x, demands);
    }
    for (y, tiles) in rows {
        let mut xs = tiles.keys().copied();
        let Some(first_x) = xs.next() else { continue };
        let columns = xs.next_back().unwrap_or(first_x) - first_x + 1;
        let row = TileRow {
            first_x,
            y,
            columns,
        };
        if columns == 1 || check(row) {
            start_row(row, tiles, size, render.clone());
        } else {
            for (x, ds) in tiles {
                start_row(
                    TileRow {
                        first_x: x,
                        y,
                        columns: 1,
                    },
                    BTreeMap::from([(x, ds)]),
                    size,
                    render.clone(),
                );
            }
        }
    }
}

fn start_row(row: TileRow, tiles: BTreeMap<u32, Vec<Demand>>, size: u32, render: RowRenderer) {
    let mut cancelled = Vec::new();
    let tiles: Vec<_> = tiles
        .into_iter()
        .map(|(x, ds)| {
            let waiters: Vec<_> = ds
                .into_iter()
                .map(|d| {
                    cancelled.push(d.cancelled);
                    d.result
                })
                .collect();
            (x, waiters)
        })
        .collect();
    let work = async move {
        let TileRow {
            first_x, columns, ..
        } = row;
        let data = render(row).await.map_err(Arc::new);
        for (x, waiters) in tiles {
            let tile = data.as_ref().map_err(Arc::clone).and_then(|rgba| {
                if columns == 1
                    && size != 0
                    && (size as usize)
                        .checked_pow(2)
                        .and_then(|n| n.checked_mul(4))
                        == Some(rgba.len())
                {
                    return Ok(rgba.clone());
                }
                slice_metatile_rgba(
                    rgba,
                    size as usize * columns as usize,
                    size as usize,
                    size as usize,
                    (x - first_x, 0),
                    0,
                )
                .ok_or_else(|| {
                    Arc::new(TilerError::Upstream(
                        "invalid metatile strip dimensions".into(),
                    ))
                })
            });
            for tx in waiters {
                let _ = tx.send(Some(tile.clone()));
            }
        }
    };
    tokio::spawn(async move {
        tokio::select! {
            biased;
            _ = join_all(cancelled) => {},
            (_, trigger) = crate::cancellation::request(with_batching_budget(BatchingBudget::already_batched(), work)) => trigger.disarm(),
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CogReader, DatasetReader, DemAlgorithm, GeoBox, MemoryByteStore, OutputFormat, RenderPlan,
        TilerContext, TilerOutputFormat,
    };
    use futures_util::FutureExt;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::{Notify, mpsc};

    fn key() -> MetatileCompatKey {
        MetatileCompatKey {
            source_uri: "scene".into(),
            validator_or_gen: 1,
            z: 2,
            tms_id: "WebMercatorQuad".into(),
            tile_size: 1,
            ifd_idx: 0,
            render_fingerprint: "hillshade".into(),
        }
    }

    #[test]
    fn clusters_bound_dimensions_and_fill_and_preserve_islands() {
        let square = [(0, 0), (0, 1), (1, 0), (1, 1)];
        let clusters = cluster_tiles(
            square.into_iter().chain([(8, 8), (9, 8), (u32::MAX, 0)]),
            4,
            0.5,
        );
        assert_eq!(clusters.iter().map(Vec::len).collect::<Vec<_>>(), [4, 2, 1]);
        let l_shape = (0..6).map(|x| (x, 0)).chain((1..6).map(|y| (0, y)));
        let groups = cluster_tiles(l_shape, 4, 0.5);
        assert_eq!(groups.iter().map(Vec::len).sum::<usize>(), 11);
        for g in groups {
            let w = 1 + g.iter().map(|p| p.0).max().unwrap() - g.iter().map(|p| p.0).min().unwrap();
            let h = 1 + g.iter().map(|p| p.1).max().unwrap() - g.iter().map(|p| p.1).min().unwrap();
            assert!(w <= 4 && h <= 4 && g.len() * 2 >= (w * h) as usize);
        }
    }

    #[tokio::test]
    async fn isolated_tile_bypasses_collection_window() {
        let scheduler = Arc::new(DynamicMetatileScheduler::new(Duration::from_secs(60)));
        let render = scheduler.render_metatile_rows(key(), (3, 4), |row| async move {
            assert_eq!((row.first_x, row.y, row.columns), (3, 4, 1));
            Ok(Bytes::from_static(b"rgba"))
        });
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), render)
                .await
                .unwrap()
                .unwrap(),
            &b"rgba"[..]
        );
    }

    #[tokio::test]
    async fn different_overview_keys_and_incompatible_widened_grids_stay_separate() {
        let scheduler = Arc::new(DynamicMetatileScheduler::new(Duration::ZERO));
        let request = |x, ifd_idx| {
            scheduler.render_metatile_rows_if(
                MetatileCompatKey { ifd_idx, ..key() },
                (x, 0),
                move |row| {
                    // Only the two tiles with overview 1 can reach the strip check.
                    assert_eq!((ifd_idx, row.first_x, row.columns), (1, 1, 2));
                    false
                },
                move |row| async move {
                    assert_eq!(row.columns, 1);
                    Ok(vec![ifd_idx as u8; 4].into())
                },
            )
        };
        let (a, b, c) = tokio::join!(request(0, 0), request(1, 1), request(2, 1));
        assert_eq!([a.unwrap()[0], b.unwrap()[0], c.unwrap()[0]], [0, 1, 1]);
    }

    #[tokio::test]
    async fn already_batched_skips_metatile_collection_wait() {
        let scheduler = Arc::new(DynamicMetatileScheduler::new(Duration::from_secs(60)));
        let request = |x| {
            scheduler.render_metatile_rows(key(), (x, 0), |row| async move {
                assert_eq!(row.columns, 2);
                Ok(vec![0; 8].into())
            })
        };
        tokio::time::timeout(
            Duration::from_secs(1),
            with_batching_budget(BatchingBudget::already_batched(), async {
                tokio::try_join!(request(0), request(1))
            }),
        )
        .await
        .unwrap()
        .unwrap();
    }

    #[tokio::test]
    async fn shared_row_wait_is_charged_to_each_caller() {
        let scheduler = Arc::new(DynamicMetatileScheduler::new(Duration::ZERO));
        let gate = Arc::new(Notify::new());
        let (started, mut entered) = mpsc::unbounded_channel();
        let mut requests = Vec::new();
        for x in 0..2 {
            let tracker = Arc::new(cogzilla_io::UpstreamWaitTracker::new());
            let gate = gate.clone();
            let started = started.clone();
            let render = scheduler.render_metatile_rows(key(), (x, 0), move |row| {
                let gate = gate.clone();
                let started = started.clone();
                async move {
                    assert_eq!(row.columns, 2);
                    started.send(()).unwrap();
                    gate.notified().await;
                    Ok(vec![0; 8].into())
                }
            });
            let mut request = Box::pin(cogzilla_io::scope_upstream_wait(tracker.clone(), render));
            assert!(request.as_mut().now_or_never().is_none());
            requests.push((request, tracker));
        }
        entered.recv().await.unwrap();
        assert!(requests.iter().all(|(_, t)| t.elapsed() > Duration::ZERO));
        gate.notify_one();
        for (request, tracker) in requests {
            request.await.unwrap();
            let elapsed = tracker.elapsed();
            tokio::task::yield_now().await;
            assert_eq!(tracker.elapsed(), elapsed);
        }
    }

    #[tokio::test]
    async fn earlier_arrival_deadline_wakes_waiting_collector() {
        let scheduler = Arc::new(DynamicMetatileScheduler::new(Duration::from_secs(60)));
        let request = |x| {
            scheduler.render_metatile_rows(key(), (x, 0), |row| async move {
                assert_eq!(row.columns, 3);
                Ok(vec![0; 12].into())
            })
        };
        let mut pair = Box::pin(async { tokio::try_join!(request(0), request(1)) });
        assert!(pair.as_mut().now_or_never().is_none());
        tokio::time::timeout(Duration::from_secs(1), async {
            while !scheduler.queues()[&key()].waiting {
                tokio::task::yield_now().await;
            }
            let early = BatchingBudget::deadline(Instant::now() + Duration::from_millis(10));
            tokio::try_join!(pair, with_batching_budget(early, request(2)))
        })
        .await
        .unwrap()
        .unwrap();
    }

    #[tokio::test]
    async fn dispatched_neighbor_does_not_open_a_collection_window() {
        let scheduler = Arc::new(DynamicMetatileScheduler::new(Duration::from_secs(60)));
        let (started, mut entered) = mpsc::unbounded_channel();
        let worker = scheduler.clone();
        let first = tokio::spawn(async move {
            worker
                .render_metatile_rows(key(), (0, 0), move |_| {
                    started.send(()).unwrap();
                    std::future::pending()
                })
                .await
        });
        tokio::time::timeout(Duration::from_secs(1), entered.recv())
            .await
            .unwrap()
            .unwrap();
        let second = scheduler.render_metatile_rows(key(), (1, 0), |row| async move {
            assert_eq!(row.columns, 1);
            Ok(Bytes::from_static(b"rgba"))
        });
        tokio::time::timeout(Duration::from_secs(1), second)
            .await
            .unwrap()
            .unwrap();
        first.abort();
    }

    #[tokio::test]
    async fn formats_share_a_strip_and_generations_stay_separate() {
        let scheduler = Arc::new(DynamicMetatileScheduler::new(Duration::ZERO));
        let calls = Arc::new(AtomicUsize::new(0));
        let req = |x, generation, fmt| {
            let calls = calls.clone();
            let scheduler = scheduler.clone();
            async move {
                let rgba = scheduler
                    .render_metatile_rows(
                        MetatileCompatKey {
                            validator_or_gen: generation,
                            ..key()
                        },
                        (x, 0),
                        move |row| {
                            calls.fetch_add(1, Ordering::SeqCst);
                            async move {
                                assert_eq!(row.columns, if generation == 1 { 2 } else { 1 });
                                Ok(vec![generation as u8; 4 * row.columns as usize].into())
                            }
                        },
                    )
                    .await
                    .unwrap();
                assert_eq!(rgba[0], generation as u8);
                crate::encode_rgba_output(1, 1, &rgba, fmt, true)
            }
        };
        let (png, webp, _) = tokio::join!(
            req(0, 1, OutputFormat::Png),
            req(1, 1, OutputFormat::Webp { quality: None }),
            req(2, 2, OutputFormat::Png)
        );
        assert!(png.starts_with(b"\x89PNG"));
        #[cfg(feature = "full-codecs")]
        assert!(webp.starts_with(b"RIFF"));
        let _ = webp;
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn completed_rows_wake_and_one_cancel_keeps_other_three() {
        let scheduler = Arc::new(DynamicMetatileScheduler::new(Duration::ZERO));
        let gates = Arc::new([Notify::new(), Notify::new()]);
        let (entered, mut rows) = mpsc::unbounded_channel();
        let mut requests = Vec::new();
        for tile in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let gates = gates.clone();
            let entered = entered.clone();
            let mut req = Box::pin(scheduler.render_metatile_rows(key(), tile, move |row| {
                let gates = gates.clone();
                let entered = entered.clone();
                async move {
                    assert_eq!(row.columns, 2);
                    entered.send(row.y).unwrap();
                    gates[row.y as usize].notified().await;
                    Ok(vec![row.y as u8; 8].into())
                }
            }));
            assert!(req.as_mut().now_or_never().is_none());
            requests.push(req);
        }
        let mut running = tokio::time::timeout(Duration::from_secs(1), async {
            [rows.recv().await.unwrap(), rows.recv().await.unwrap()]
        })
        .await
        .unwrap();
        running.sort();
        assert_eq!(running, [0, 1]);
        drop(requests.remove(0));
        gates[0].notify_one();
        assert_eq!(requests.remove(0).await.unwrap()[0], 0);
        assert!(requests[0].as_mut().now_or_never().is_none());
        gates[1].notify_one();
        for req in requests {
            assert_eq!(req.await.unwrap()[0], 1);
        }
    }

    #[tokio::test]
    async fn last_of_four_dropped_waiters_aborts_pending_render() {
        let scheduler = Arc::new(DynamicMetatileScheduler::new(Duration::ZERO));
        let (started, mut entered) = mpsc::unbounded_channel();
        let mut requests = Vec::new();
        for tile in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let started = started.clone();
            let mut req = Box::pin(scheduler.render_metatile_rows(key(), tile, move |row| {
                let started = started.clone();
                async move {
                    assert_eq!(row.columns, 2);
                    let (_guard, dropped) = oneshot::channel::<()>();
                    started.send((row.y, dropped)).unwrap();
                    std::future::pending().await
                }
            }));
            assert!(req.as_mut().now_or_never().is_none());
            requests.push(req);
        }
        let mut running = tokio::time::timeout(Duration::from_secs(1), async {
            [entered.recv().await.unwrap(), entered.recv().await.unwrap()]
        })
        .await
        .unwrap();
        running.sort_by_key(|(y, _)| *y);
        let [(_, mut dropped), (_, other_row)] = running;
        requests.truncate(1);
        tokio::time::timeout(Duration::from_secs(1), other_row)
            .await
            .unwrap()
            .unwrap_err();
        assert!(
            dropped
                .try_recv()
                .is_err_and(|e| e == oneshot::error::TryRecvError::Empty)
        );
        drop(requests);
        tokio::time::timeout(Duration::from_secs(1), dropped)
            .await
            .unwrap()
            .unwrap_err();
    }

    #[tokio::test]
    async fn halo_cropped_dem_tiles_match_direct_renders() {
        use cogzilla_tiff::fixture::GeoTiffBuilder;
        let store = MemoryByteStore::new();
        let bounds = [0., 0., 64., 64.];
        store.insert(
            "mem://dem",
            GeoTiffBuilder::new(64, 64)
                .bounds(bounds)
                .epsg(3857)
                .build_f32_fn(1, |_, x, y| ((x * x + x * y + y * y) % 97) as f32),
        );
        let reader = CogReader::open(Arc::new(TilerContext::new(store, 1024 * 1024)), "mem://dem")
            .await
            .unwrap();
        let plan = RenderPlan {
            style: RenderStyle::Dem {
                band_1based: 1,
                algorithm: DemAlgorithm::Roughness { normalize: false },
                rescale: (0., 100.),
                colormap: crate::ColormapName::Grayscale,
                math: None,
            },
            format: TilerOutputFormat::Raster(OutputFormat::RawRgba),
            ..Default::default()
        };
        let grid = |bounds, w, h| {
            GeoBox::from_bbox(bounds, crate::CrsModel::from_epsg(3857).unwrap(), w, h).unwrap()
        };
        let meta = reader
            .render(&grid([15., 15., 49., 49.], 34, 34), &plan)
            .await
            .unwrap()
            .bytes;
        assert!(meta.chunks_exact(4).any(|p| p[0] != meta[0]));
        for y in 0..2 {
            for x in 0..2 {
                let left = (16 + 16 * x) as f64;
                let top = (48 - 16 * y) as f64;
                let tile = reader
                    .render(&grid([left, top - 16., left + 16., top], 16, 16), &plan)
                    .await
                    .unwrap();
                assert_eq!(
                    slice_metatile_rgba(&meta, 34, 34, 16, (x, y), 1).unwrap(),
                    tile.bytes
                );
            }
        }
    }
}
