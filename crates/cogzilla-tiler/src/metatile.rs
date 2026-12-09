//! Demand-driven batching of compatible native tile renders.
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use bytes::Bytes;
use cogzilla_io::{BatchingBudget, with_batching_budget};
use futures_util::future::{BoxFuture, join_all};
use tokio::sync::oneshot;

use crate::{RenderStyle, TilerError};

pub type Tile = (u32, u32);

#[derive(Clone, Debug, Hash, Eq, PartialEq)]
pub struct MetatileCompatKey {
    pub source_uri: String,
    pub validator_or_gen: u64,
    pub z: u8,
    pub tms_id: String,
    pub tile_size: u32,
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

#[derive(Default, Debug)]
struct Queue {
    requests: Requests,
    live: BTreeMap<Tile, usize>,
    phase: CollectionPhase,
}

#[derive(Default, Debug, PartialEq)]
enum CollectionPhase {
    #[default]
    Idle,
    CheckingNeighbors,
    Waiting,
}

struct Interest<'a> {
    scheduler: &'a DynamicMetatileScheduler,
    key: MetatileCompatKey,
    tile: Tile,
}

impl Drop for Interest<'_> {
    fn drop(&mut self) {
        let mut queues = self.scheduler.queues();
        let Some(queue) = queues.get_mut(&self.key) else {
            return;
        };
        let Some(count) = queue.live.get_mut(&self.tile) else {
            return;
        };
        *count -= 1;
        if *count == 0 {
            queue.live.remove(&self.tile);
        }
        if queue.live.is_empty() && queue.phase == CollectionPhase::Idle {
            queues.remove(&self.key);
        }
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
            let mut queues = self.scheduler.queues();
            if let Some(queue) = queues.get_mut(&self.key) {
                queue.requests.clear();
                queue.phase = CollectionPhase::Idle;
                if queue.live.is_empty() {
                    queues.remove(&self.key);
                }
            }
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
        if max_dim == 1 {
            return render(single).await;
        }
        let render: RowRenderer = Arc::new(move |row| Box::pin(render(row)));
        let (result, rx) = oneshot::channel();
        let (_alive, cancelled) = oneshot::channel();
        let _interest = Interest {
            scheduler: self,
            key: key.clone(),
            tile,
        };
        let collect = {
            let mut queues = self.queues();
            let queue = queues.entry(key.clone()).or_default();
            *queue.live.entry(tile).or_default() += 1;
            let demand = Demand { result, cancelled };
            if queue.phase == CollectionPhase::Waiting
                && !neighbors(tile).any(|n| queue.live.contains_key(&n))
            {
                let _ = demand.result.send(None);
                false
            } else {
                queue.requests.entry(tile).or_default().push(demand);
                if queue.phase == CollectionPhase::Idle {
                    queue.phase = CollectionPhase::CheckingNeighbors;
                    true
                } else {
                    false
                }
            }
        };
        if collect {
            let mut owner = Collector {
                scheduler: self.clone(),
                key,
                armed: true,
            };
            let render = render.clone();
            let deadline = tokio::time::Instant::now() + self.window;
            tokio::spawn(async move {
                owner
                    .scheduler
                    .collect(&owner.key, deadline, max_dim, render)
                    .await;
                owner.armed = false;
                drop(owner);
            });
        }
        if let Some(result) = rx
            .await
            .map_err(|_| TilerError::Upstream("metatile worker stopped".into()))?
        {
            return result.map_err(TilerError::Shared);
        }
        // Isolated demand resumes on the requesting task with its original I/O budget.
        render(single).await
    }

    async fn collect(
        &self,
        key: &MetatileCompatKey,
        deadline: tokio::time::Instant,
        max_dim: u32,
        render: RowRenderer,
    ) {
        tokio::task::yield_now().await;
        {
            let mut queues = self.queues();
            let Some(queue) = queues.get_mut(key) else {
                return;
            };
            let singles: Vec<_> = queue
                .requests
                .keys()
                .copied()
                .filter(|&t| !neighbors(t).any(|n| queue.live.contains_key(&n)))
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
                queue.phase = CollectionPhase::Idle;
                if queue.live.is_empty() {
                    queues.remove(key);
                }
                return;
            }
            queue.phase = CollectionPhase::Waiting;
        }
        tokio::time::sleep_until(deadline).await;
        let mut requests = {
            let mut queues = self.queues();
            let Some(queue) = queues.get_mut(key) else {
                return;
            };
            queue.phase = CollectionPhase::Idle;
            let requests = std::mem::take(&mut queue.requests);
            if queue.live.is_empty() {
                queues.remove(key);
            }
            requests
        };
        requests.retain(|_, ds| {
            ds.retain(|d| !d.result.is_closed());
            !ds.is_empty()
        });
        for cluster in cluster_tiles(requests.keys().copied(), max_dim, 0.5) {
            let group = cluster
                .into_iter()
                .filter_map(|t| requests.remove(&t).map(|ds| (t, ds)))
                .collect();
            start_cluster(group, key.tile_size, render.clone());
        }
    }
}

fn start_cluster(requests: Requests, size: u32, render: RowRenderer) {
    let mut cancelled = Vec::new();
    let mut rows = BTreeMap::<u32, BTreeMap<u32, Vec<_>>>::new();
    for ((x, y), demands) in requests {
        let waiters = rows.entry(y).or_default().entry(x).or_default();
        for d in demands {
            cancelled.push(d.cancelled);
            waiters.push(d.result);
        }
    }
    let work = async move {
        for (y, tiles) in rows {
            let mut xs = tiles.keys().copied();
            let Some(first_x) = xs.next() else { continue };
            let columns = xs.next_back().unwrap_or(first_x) - first_x + 1;
            let data = render(TileRow {
                first_x,
                y,
                columns,
            })
            .await
            .map_err(Arc::new);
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
        assert_eq!(rows.recv().await, Some(0));
        drop(requests.remove(0));
        gates[0].notify_one();
        assert_eq!(requests.remove(0).await.unwrap()[0], 0);
        assert_eq!(rows.recv().await, Some(1));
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
                    started.send(dropped).unwrap();
                    std::future::pending().await
                }
            }));
            assert!(req.as_mut().now_or_never().is_none());
            requests.push(req);
        }
        let mut dropped = entered.recv().await.unwrap();
        requests.truncate(1);
        tokio::task::yield_now().await;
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
