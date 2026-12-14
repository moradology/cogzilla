//! Range-read GTG grids from the trusted PROJ grid store: the header once per file, then only
//! the blocks a window or a set of points touches (adjacent blocks share one request).
//!
//! Each file is one [`GridFile`] behind a single lock: either a header read in flight
//! (`Loading`, which concurrent readers wait on) or a header `Pinned` to the validator
//! (`ETag` / `Last-Modified`) it was read with, holding that generation's blocks. Every pin
//! gets a fresh epoch; blocks are only published into the pin whose epoch they were fetched
//! under, so a reply that lands after its file was re-pinned is dropped instead of cached.
//! A reply from another generation evicts the pin (once, by epoch), bumps
//! [`RemoteGtg::generation`], and the read is retried once against the new file, so a window
//! never mixes two generations.

use super::{BlockRef, Blocks, GtgHeader, LonLatBox, bad};
use crate::TilerError;
use bytes::Bytes;
use cogzilla_io::{IoError, ProjGridStore};
use cogzilla_proj::grids::ShiftGrid;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use tokio::sync::watch;

/// First header read; grown on demand up to [`MAX_HEADER`].
const FIRST_HEADER: u64 = 16 * 1024;
const MAX_HEADER: u64 = 64 * 1024 * 1024;
/// Raw block cache budget across all grid files.
const MAX_CACHED_BYTES: usize = 64 * 1024 * 1024;
/// Blocks fetched and decoded per batch when sampling points.
const POINT_BATCH: usize = 16;

/// A run of adjacent blocks: `(start, end, [(offset, len)])`.
type Run = (u64, u64, Vec<BlockRef>);

struct Pinned {
    header: GtgHeader,
    validator: Option<String>,
}

/// `None` until the leader finishes; its outcome (pin or error) is shared with every waiter.
/// The channel closes without a value only when the leader is cancelled, and waiters retry.
type Outcome = Option<Result<Arc<Pinned>, Arc<TilerError>>>;

enum GridFile {
    Loading {
        epoch: u64,
        tx: Arc<watch::Sender<Outcome>>,
    },
    Pinned {
        epoch: u64,
        pinned: Arc<Pinned>,
        blocks: HashMap<u64, Bytes>,
    },
}

#[derive(Default)]
struct State {
    files: HashMap<String, GridFile>,
    /// Bytes of every `Pinned::blocks`, kept under [`MAX_CACHED_BYTES`].
    bytes: usize,
    next_epoch: u64,
}

impl State {
    fn drop_file(&mut self, file: &str) {
        if let Some(GridFile::Pinned { blocks, .. }) = self.files.remove(file) {
            self.bytes -= blocks.values().map(Bytes::len).sum::<usize>();
        }
    }
}

/// Network GTG reader over a [`ProjGridStore`].
pub struct RemoteGtg {
    store: ProjGridStore,
    state: Mutex<State>,
    generation: AtomicU64,
}

impl std::fmt::Debug for RemoteGtg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemoteGtg")
            .field("store", &self.store)
            .field("generation", &self.generation())
            .finish_non_exhaustive()
    }
}

fn changed(file: &str) -> TilerError {
    TilerError::Io(IoError::SourceChanged {
        url: file.to_string(),
    })
}

fn is_changed(e: &TilerError) -> bool {
    matches!(e, TilerError::Io(IoError::SourceChanged { .. }))
}

/// Held by the header-read leader. Dropped without [`LoadGuard::finish`] (cancellation), it
/// removes its `Loading` entry; the last sender then goes and waiters see a closed channel.
struct LoadGuard<'a> {
    gtg: &'a RemoteGtg,
    file: &'a str,
    epoch: u64,
    tx: Arc<watch::Sender<Outcome>>,
    armed: bool,
}

impl LoadGuard<'_> {
    /// Replace the `Loading` entry (a pin on success, nothing on error), then publish.
    fn finish(mut self, got: Result<Pinned, TilerError>) -> Result<(u64, Arc<Pinned>), TilerError> {
        let got = got.map(Arc::new).map_err(Arc::new);
        {
            let mut st = self.gtg.lock();
            match &got {
                Ok(pinned) => {
                    st.files.insert(
                        self.file.to_string(),
                        GridFile::Pinned {
                            epoch: self.epoch,
                            pinned: Arc::clone(pinned),
                            blocks: HashMap::new(),
                        },
                    );
                }
                Err(_) => self.remove(&mut st),
            }
        }
        self.armed = false;
        self.tx.send_replace(Some(got.clone()));
        got.map(|p| (self.epoch, p)).map_err(TilerError::Shared)
    }

    fn remove(&self, st: &mut State) {
        if matches!(st.files.get(self.file), Some(GridFile::Loading { epoch, .. }) if *epoch == self.epoch)
        {
            st.files.remove(self.file);
        }
    }
}

impl Drop for LoadGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.remove(&mut self.gtg.lock());
        }
    }
}

enum Step<'a> {
    Ready(u64, Arc<Pinned>),
    Wait(u64, watch::Receiver<Outcome>),
    Lead(LoadGuard<'a>),
}

impl RemoteGtg {
    pub fn new(store: ProjGridStore) -> Self {
        Self {
            store,
            state: Mutex::default(),
            generation: AtomicU64::new(0),
        }
    }

    pub fn store(&self) -> &ProjGridStore {
        &self.store
    }

    /// Bumped whenever a grid file is seen to change; part of cached-output identities.
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Relaxed)
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        // Every critical section leaves `State` consistent, so a poisoned lock is still usable.
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Evict `file` if it is still pinned at `epoch`; returns whether this call did it (and
    /// bumped the generation). Racing invalidations of one pin bump it once, and a newer pin
    /// is never evicted on behalf of an older one.
    fn repin(&self, file: &str, epoch: u64) -> bool {
        let mut st = self.lock();
        if !matches!(st.files.get(file), Some(GridFile::Pinned { epoch: e, .. }) if *e == epoch) {
            return false;
        }
        st.drop_file(file);
        self.generation.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Cache `got` under `file`'s pin if it is still the one at `epoch` with `validator`;
    /// returns false (and caches nothing) for a reply that outlived its pin.
    fn publish(
        &self,
        file: &str,
        epoch: u64,
        validator: &Option<String>,
        got: &[(u64, Bytes)],
    ) -> bool {
        let mut st = self.lock();
        let add: usize = match st.files.get(file) {
            Some(GridFile::Pinned {
                epoch: e,
                pinned,
                blocks,
            }) if *e == epoch && pinned.validator == *validator => got
                .iter()
                .filter(|(off, _)| !blocks.contains_key(off))
                .map(|(_, b)| b.len())
                .sum(),
            _ => return false,
        };
        if add > MAX_CACHED_BYTES {
            // Larger than the whole budget: serve it uncached rather than overshoot.
            return true;
        }
        if st.bytes + add > MAX_CACHED_BYTES {
            for f in st.files.values_mut() {
                if let GridFile::Pinned { blocks, .. } = f {
                    blocks.clear();
                }
            }
            st.bytes = 0;
        }
        let State { files, bytes, .. } = &mut *st;
        if let Some(GridFile::Pinned { blocks, .. }) = files.get_mut(file) {
            for (off, b) in got {
                // An offset already cached holds the same pinned bytes: keep it.
                if let std::collections::hash_map::Entry::Vacant(v) = blocks.entry(*off) {
                    *bytes += b.len();
                    v.insert(b.clone());
                }
            }
        }
        true
    }

    /// The pinned header of `file` and its epoch; concurrent first reads share one fetch.
    async fn header(&self, file: &str) -> Result<(u64, Arc<Pinned>), TilerError> {
        loop {
            let step = {
                let mut st = self.lock();
                match st.files.get(file) {
                    Some(GridFile::Pinned { epoch, pinned, .. }) => {
                        Step::Ready(*epoch, Arc::clone(pinned))
                    }
                    Some(GridFile::Loading { epoch, tx }) => Step::Wait(*epoch, tx.subscribe()),
                    None => {
                        st.next_epoch += 1;
                        let epoch = st.next_epoch;
                        let tx = Arc::new(watch::channel(None).0);
                        st.files.insert(
                            file.to_string(),
                            GridFile::Loading {
                                epoch,
                                tx: Arc::clone(&tx),
                            },
                        );
                        Step::Lead(LoadGuard {
                            gtg: self,
                            file,
                            epoch,
                            tx,
                            armed: true,
                        })
                    }
                }
            };
            match step {
                Step::Ready(epoch, p) => return Ok((epoch, p)),
                Step::Wait(epoch, mut rx) => {
                    // Closed without a value: the leader was cancelled; go again.
                    let outcome = rx
                        .wait_for(Option::is_some)
                        .await
                        .ok()
                        .and_then(|v| v.clone());
                    match outcome {
                        Some(Ok(p)) => return Ok((epoch, p)),
                        Some(Err(e)) => return Err(TilerError::Shared(e)),
                        None => {}
                    }
                }
                Step::Lead(guard) => {
                    let got = self.read_header(file).await;
                    return guard.finish(got);
                }
            }
        }
    }

    async fn read_header(&self, file: &str) -> Result<Pinned, TilerError> {
        let mut len = FIRST_HEADER;
        let mut validator: Option<String> = None;
        loop {
            let reply = self.store.get_range(file, 0, len).await?;
            if validator.is_some() && reply.validator != validator {
                return Err(changed(file));
            }
            validator = reply.validator;
            match GtgHeader::parse(&reply.bytes) {
                Ok(header) => return Ok(Pinned { header, validator }),
                Err(Ok(required))
                    if (reply.bytes.len() as u64) == len && required <= MAX_HEADER =>
                {
                    len = required.max(len * 2).min(MAX_HEADER);
                }
                Err(Ok(_)) => {
                    return Err(bad(format!("'{file}' header is truncated or too large")));
                }
                Err(Err(e)) => return Err(e),
            }
        }
    }

    /// Fetch `refs` of `file` (cache first), all from the generation pinned at `epoch`.
    async fn fetch(
        &self,
        file: &str,
        epoch: u64,
        pinned: &Pinned,
        refs: &[BlockRef],
    ) -> Result<HashMap<u64, Bytes>, TilerError> {
        let mut have = HashMap::new();
        let mut missing = Vec::new();
        {
            let st = self.lock();
            let cached = match st.files.get(file) {
                Some(GridFile::Pinned {
                    epoch: e, blocks, ..
                }) if *e == epoch => Some(blocks),
                _ => None,
            };
            for &(off, len) in refs {
                match cached.and_then(|c| c.get(&off)) {
                    Some(b) => {
                        have.insert(off, b.clone());
                    }
                    None => missing.push((off, len)),
                }
            }
        }
        let mut runs: Vec<Run> = Vec::new();
        for (off, len) in missing {
            match runs.last_mut() {
                Some((_, end, parts)) if *end == off => {
                    *end = off + len;
                    parts.push((off, len));
                }
                _ => runs.push((off, off + len, vec![(off, len)])),
            }
        }
        let fetched = futures_util::future::try_join_all(
            runs.iter()
                .map(|(start, end, _)| self.store.get_range(file, *start, end - start)),
        )
        .await?;
        if fetched.iter().any(|r| r.validator != pinned.validator) {
            self.repin(file, epoch);
            return Err(changed(file));
        }
        let mut got = Vec::new();
        for ((start, _, parts), reply) in runs.iter().zip(fetched) {
            for &(off, len) in parts {
                let at = (off - start) as usize;
                if reply.bytes.len() < at + len as usize {
                    return Err(bad(format!("'{file}' is truncated")));
                }
                got.push((off, reply.bytes.slice(at..at + len as usize)));
            }
        }
        if !got.is_empty() {
            self.publish(file, epoch, &pinned.validator, &got);
        }
        have.extend(got);
        Ok(have)
    }

    /// Horizontal shift grid of `file` over `bbox` (lon/lat degrees in the source datum).
    pub async fn horizontal(
        &self,
        file: &str,
        bbox: LonLatBox,
    ) -> Result<Option<ShiftGrid>, TilerError> {
        let mut retried = false;
        loop {
            let (epoch, p) = self.header(file).await?;
            match self
                .fetch(file, epoch, &p, &p.header.blocks_for(Some(bbox)))
                .await
            {
                Ok(blocks) => {
                    return p
                        .header
                        .horizontal(Some(bbox), &Blocks::Fetched(&blocks), None);
                }
                // The file changed under the pinned header: retry once against the new one.
                Err(e) if is_changed(&e) && !retried => retried = true,
                Err(e) => return Err(e),
            }
        }
    }

    /// Geoid undulations of `file` at `points`, reading blocks in small batches so memory
    /// stays bounded by the number of points.
    pub async fn geoid_points(
        &self,
        file: &str,
        points: &[(f64, f64)],
    ) -> Result<Vec<Option<f64>>, TilerError> {
        let mut retried = false;
        loop {
            match self.geoid_points_once(file, points).await {
                Err(e) if is_changed(&e) && !retried => retried = true,
                other => return other,
            }
        }
    }

    async fn geoid_points_once(
        &self,
        file: &str,
        points: &[(f64, f64)],
    ) -> Result<Vec<Option<f64>>, TilerError> {
        let (epoch, p) = self.header(file).await?;
        let mut plan = p.header.geoid_plan(points)?;
        for batch in plan.blocks().chunks(POINT_BATCH) {
            let blocks = self.fetch(file, epoch, &p, batch).await?;
            for (off, _) in batch {
                if let Some(b) = blocks.get(off) {
                    plan.absorb(&p.header, *off, b)?;
                }
            }
        }
        Ok(plan.finish())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::multi_grid::{check_analytic, fixture, fixture_v2};
    use super::*;
    use cogzilla_io::test_http::{MockHttpServer, MockResponse};
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::time::Duration;

    const WEST: LonLatBox = [-97.9, 42.1, -97.4, 42.6];
    const EAST: LonLatBox = [-90.0, 38.0, -89.0, 39.0];
    /// Parent-only, away from `EAST`'s blocks.
    const MID: LonLatBox = [-95.0, 40.0, -94.0, 41.0];

    fn gtg(srv: &MockHttpServer) -> Arc<RemoteGtg> {
        Arc::new(RemoteGtg::new(
            ProjGridStore::with_base(&format!("{}/", srv.url())).unwrap(),
        ))
    }

    /// Receivers waiting on `file`'s in-flight header read, if one is in flight.
    fn waiting(net: &RemoteGtg, file: &str) -> Option<usize> {
        match net.lock().files.get(file) {
            Some(GridFile::Loading { tx, .. }) => Some(tx.receiver_count()),
            _ => None,
        }
    }

    /// Poll `cond` every few ms, failing the test after 10 s.
    async fn until(mut cond: impl FnMut() -> bool) {
        tokio::time::timeout(Duration::from_secs(10), async {
            while !cond() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("condition never held");
    }

    fn assert_v2(g: &ShiftGrid, lon: f64, lat: f64) {
        let (dlon, dlat) = g.sample(lon, lat).unwrap();
        assert!(
            (dlon - 0.002).abs() < 1e-9 && (dlat - 0.002).abs() < 1e-9,
            "{dlon} {dlat}"
        );
    }

    #[tokio::test]
    async fn a_reply_that_outlives_its_pin_is_never_cached() {
        let (v1, v2) = (fixture(), fixture_v2());
        let swapped = Arc::new(AtomicBool::new(false));
        let sw = Arc::clone(&swapped);
        let srv = MockHttpServer::spawn(move |req| {
            let v = sw.load(Ordering::SeqCst);
            MockResponse::range_bytes(&req, if v { &v2 } else { &v1 })
                .header("ETag", format!("\"g{}\"", u8::from(v)))
        })
        .await;
        let net = gtg(&srv);
        // Request A pins v1 and has its blocks for MID in flight.
        let (e1, p1) = net.header("g.tif").await.unwrap();
        let refs = p1.header.blocks_for(Some(MID));
        let mut a_got = Vec::new();
        for &(off, len) in &refs {
            let r = net.store.get_range("g.tif", off, len).await.unwrap();
            assert_eq!(r.validator, p1.validator);
            a_got.push((off, r.bytes));
        }
        // The file changes; request B sees it, re-pins v2 and reads EAST.
        swapped.store(true, Ordering::SeqCst);
        assert_v2(
            &net.horizontal("g.tif", EAST).await.unwrap().unwrap(),
            -89.5,
            38.5,
        );
        assert_eq!(net.generation(), 1);
        // A's v1 reply lands now: it must be dropped, not cached under B's pin.
        assert!(!net.publish("g.tif", e1, &p1.validator, &a_got));
        // B's read of MID is wholly v2.
        assert_v2(
            &net.horizontal("g.tif", MID).await.unwrap().unwrap(),
            -94.5,
            40.5,
        );
        assert_eq!(net.generation(), 1);
    }

    #[tokio::test]
    async fn concurrent_first_reads_share_one_header_fetch_and_survive_a_cancelled_leader() {
        let data = fixture();
        let headers = Arc::new(AtomicUsize::new(0));
        let h = Arc::clone(&headers);
        let srv = MockHttpServer::spawn_async(move |req| {
            let data = data.clone();
            let n = if req.range_span(data.len()).is_some_and(|(s, _)| s == 0) {
                h.fetch_add(1, Ordering::SeqCst)
            } else {
                usize::MAX
            };
            async move {
                // The first header read hangs (its leader gets cancelled); the next is slow.
                match n {
                    0 => tokio::time::sleep(Duration::from_secs(3600)).await,
                    1 => tokio::time::sleep(Duration::from_millis(100)).await,
                    _ => {}
                }
                MockResponse::range_bytes(&req, &data)
            }
        })
        .await;
        let net = gtg(&srv);
        let n = Arc::clone(&net);
        let leader = tokio::spawn(async move { n.header("g.tif").await.map(|_| ()) });
        until(|| headers.load(Ordering::SeqCst) == 1).await;
        let waiters: Vec<_> = (0..8)
            .map(|_| {
                let n = Arc::clone(&net);
                tokio::spawn(async move { n.horizontal("g.tif", WEST).await })
            })
            .collect();
        until(|| waiting(&net, "g.tif") == Some(8)).await;
        leader.abort();
        for w in waiters {
            let g = tokio::time::timeout(Duration::from_secs(10), w)
                .await
                .expect("waiter hung")
                .unwrap()
                .unwrap()
                .unwrap();
            check_analytic(&g);
        }
        // One hung read by the cancelled leader, then exactly one shared by all eight waiters.
        assert_eq!(headers.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn racing_invalidations_of_one_pin_bump_the_generation_once() {
        let data = fixture();
        let srv = MockHttpServer::spawn(move |req| {
            MockResponse::range_bytes(&req, &data).header("ETag", "\"g\"")
        })
        .await;
        let net = gtg(&srv);
        let (e1, _) = net.header("g.tif").await.unwrap();
        let barrier = std::sync::Barrier::new(2);
        let won: usize = std::thread::scope(|s| {
            let hs: Vec<_> = (0..2)
                .map(|_| {
                    s.spawn(|| {
                        barrier.wait();
                        usize::from(net.repin("g.tif", e1))
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).sum()
        });
        assert_eq!((won, net.generation()), (1, 1));
        // A late invalidation of the old pin leaves the new one alone.
        let (e2, _) = net.header("g.tif").await.unwrap();
        assert_ne!(e1, e2);
        assert!(!net.repin("g.tif", e1));
        assert_eq!(net.header("g.tif").await.unwrap().0, e2);
        assert_eq!(net.generation(), 1);
    }

    #[tokio::test]
    async fn a_failed_header_read_is_shared_with_its_waiters() {
        let headers = Arc::new(AtomicUsize::new(0));
        let h = Arc::clone(&headers);
        let srv = MockHttpServer::spawn_async(move |_req| {
            h.fetch_add(1, Ordering::SeqCst);
            async {
                tokio::time::sleep(Duration::from_millis(200)).await;
                MockResponse::status(404, [])
            }
        })
        .await;
        let net = gtg(&srv);
        let n = Arc::clone(&net);
        let leader = tokio::spawn(async move { n.header("g.tif").await.map(|_| ()) });
        until(|| headers.load(Ordering::SeqCst) == 1).await;
        let waiters: Vec<_> = (0..8)
            .map(|_| {
                let n = Arc::clone(&net);
                tokio::spawn(async move { n.header("g.tif").await.map(|_| ()) })
            })
            .collect();
        until(|| waiting(&net, "g.tif") == Some(8)).await;
        assert!(leader.await.unwrap().is_err());
        for w in waiters {
            let e = tokio::time::timeout(Duration::from_secs(10), w)
                .await
                .expect("waiter hung")
                .unwrap()
                .unwrap_err();
            assert!(matches!(e, TilerError::Shared(_)), "{e:?}");
        }
        assert_eq!(headers.load(Ordering::SeqCst), 1);
        // Failures are not cached: the next read tries again.
        assert!(net.lock().files.is_empty());
    }

    #[tokio::test]
    async fn the_block_budget_is_never_exceeded() {
        let data = fixture();
        let srv = MockHttpServer::spawn(move |req| {
            MockResponse::range_bytes(&req, &data).header("ETag", "\"g\"")
        })
        .await;
        let net = gtg(&srv);
        let (e, p) = net.header("g.tif").await.unwrap();
        let v = &p.validator;
        let cached = |off: u64| match net.lock().files.get("g.tif") {
            Some(GridFile::Pinned { blocks, .. }) => blocks.contains_key(&off),
            _ => false,
        };
        let half = Bytes::from(vec![0u8; MAX_CACHED_BYTES / 2]);
        // Re-publishing a cached offset adds nothing.
        assert!(net.publish("g.tif", e, v, &[(0, half.clone())]));
        assert!(net.publish("g.tif", e, v, &[(0, half.clone())]));
        assert_eq!(net.lock().bytes, MAX_CACHED_BYTES / 2);
        // A batch larger than the whole budget is served uncached and evicts nothing.
        let big = [
            (1, half.clone()),
            (2, half.clone()),
            (3, Bytes::from_static(b"x")),
        ];
        assert!(net.publish("g.tif", e, v, &big));
        assert_eq!(net.lock().bytes, MAX_CACHED_BYTES / 2);
        assert!(cached(0) && !cached(1));
        // One that fits only after eviction evicts, then fits.
        assert!(net.publish(
            "g.tif",
            e,
            v,
            &[(1, half.clone()), (2, Bytes::from_static(b"x"))]
        ));
        assert_eq!(net.lock().bytes, MAX_CACHED_BYTES / 2 + 1);
        assert!(!cached(0) && cached(1) && cached(2));
    }
}
