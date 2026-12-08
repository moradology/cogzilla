//! Range-read GTG grids from the trusted PROJ grid store: the header once per file, then only
//! the blocks a window or a set of points touches (adjacent blocks share one request).
//!
//! Every range of a file is pinned to the validator (`ETag` / `Last-Modified`) its header was
//! read with. A reply from another generation drops that file's header and blocks, bumps
//! [`RemoteGtg::generation`], and the read is retried once against the new file, so a window
//! never mixes two generations.

use super::{Blocks, BlockRef, GtgHeader, LonLatBox, bad};
use crate::TilerError;
use bytes::Bytes;
use cogzilla_io::{IoError, ProjGridStore};
use cogzilla_proj::ShiftGrid;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// First header read; grown on demand up to [`MAX_HEADER`].
const FIRST_HEADER: u64 = 16 * 1024;
const MAX_HEADER: u64 = 64 * 1024 * 1024;
/// Raw block cache budget across all grid files.
const MAX_CACHED_BYTES: usize = 64 * 1024 * 1024;
/// Blocks fetched and decoded per batch when sampling points.
const POINT_BATCH: usize = 16;

/// A run of adjacent blocks: `(start, end, [(offset, len)])`.
type Run = (u64, u64, Vec<BlockRef>);

#[derive(Default)]
struct BlockCache {
    map: HashMap<(String, u64), Bytes>,
    bytes: usize,
}

#[derive(Clone)]
struct Pinned {
    header: Arc<GtgHeader>,
    validator: Option<String>,
}

/// Network GTG reader over a [`ProjGridStore`].
pub struct RemoteGtg {
    store: ProjGridStore,
    headers: Mutex<HashMap<String, Pinned>>,
    blocks: Mutex<BlockCache>,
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
    TilerError::Io(IoError::SourceChanged { url: file.to_string() })
}

fn is_changed(e: &TilerError) -> bool {
    matches!(e, TilerError::Io(IoError::SourceChanged { .. }))
}

impl RemoteGtg {
    pub fn new(store: ProjGridStore) -> Self {
        Self { store, headers: Mutex::default(), blocks: Mutex::default(), generation: AtomicU64::new(0) }
    }

    pub fn store(&self) -> &ProjGridStore {
        &self.store
    }

    /// Bumped whenever a grid file is seen to change; part of cached-output identities.
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Relaxed)
    }

    fn invalidate(&self, file: &str) {
        if let Ok(mut m) = self.headers.lock() {
            m.remove(file);
        }
        if let Ok(mut c) = self.blocks.lock() {
            let before = c.map.len();
            c.map.retain(|(f, _), _| f != file);
            if c.map.len() != before {
                c.bytes = c.map.values().map(Bytes::len).sum();
            }
        }
        self.generation.fetch_add(1, Ordering::Relaxed);
    }

    async fn header(&self, file: &str) -> Result<Pinned, TilerError> {
        if let Some(p) = self.headers.lock().ok().and_then(|m| m.get(file).cloned()) {
            return Ok(p);
        }
        let mut len = FIRST_HEADER;
        let mut validator: Option<String> = None;
        let header = loop {
            let reply = self.store.get_range(file, 0, len).await?;
            if validator.is_some() && reply.validator != validator {
                return Err(changed(file));
            }
            validator = reply.validator;
            match GtgHeader::parse(&reply.bytes) {
                Ok(h) => break Arc::new(h),
                Err(Ok(required)) if (reply.bytes.len() as u64) == len && required <= MAX_HEADER => {
                    len = required.max(len * 2).min(MAX_HEADER);
                }
                Err(Ok(_)) => return Err(bad(format!("'{file}' header is truncated or too large"))),
                Err(Err(e)) => return Err(e),
            }
        };
        let pinned = Pinned { header, validator };
        if let Ok(mut m) = self.headers.lock() {
            m.insert(file.to_string(), pinned.clone());
        }
        Ok(pinned)
    }

    /// Fetch `refs` of `file` (cache first), all from the pinned generation.
    async fn fetch(&self, file: &str, pinned: &Pinned, refs: &[BlockRef]) -> Result<HashMap<u64, Bytes>, TilerError> {
        let mut have = HashMap::new();
        let mut missing = Vec::new();
        match self.blocks.lock() {
            Ok(cache) => {
                for &(off, len) in refs {
                    match cache.map.get(&(file.to_string(), off)) {
                        Some(b) => {
                            have.insert(off, b.clone());
                        }
                        None => missing.push((off, len)),
                    }
                }
            }
            Err(_) => missing.extend_from_slice(refs),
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
        let fetched =
            futures_util::future::try_join_all(runs.iter().map(|(start, end, _)| self.store.get_range(file, *start, end - start)))
                .await?;
        if fetched.iter().any(|r| r.validator != pinned.validator) {
            self.invalidate(file);
            return Err(changed(file));
        }
        let mut cache = self.blocks.lock().ok();
        for ((start, _, parts), reply) in runs.iter().zip(fetched) {
            for &(off, len) in parts {
                let at = (off - start) as usize;
                if reply.bytes.len() < at + len as usize {
                    return Err(bad(format!("'{file}' is truncated")));
                }
                let b = reply.bytes.slice(at..at + len as usize);
                if let Some(c) = cache.as_mut() {
                    if c.bytes + b.len() > MAX_CACHED_BYTES {
                        c.map.clear();
                        c.bytes = 0;
                    }
                    c.bytes += b.len();
                    c.map.insert((file.to_string(), off), b.clone());
                }
                have.insert(off, b);
            }
        }
        Ok(have)
    }

    /// Horizontal shift grid of `file` over `bbox` (lon/lat degrees in the source datum).
    pub async fn horizontal(&self, file: &str, bbox: LonLatBox) -> Result<Option<ShiftGrid>, TilerError> {
        let mut retried = false;
        loop {
            let p = self.header(file).await?;
            match self.fetch(file, &p, &p.header.blocks_for(Some(bbox))).await {
                Ok(blocks) => return p.header.horizontal(Some(bbox), &Blocks::Fetched(&blocks)),
                // The file changed under the pinned header: retry once against the new one.
                Err(e) if is_changed(&e) && !retried => retried = true,
                Err(e) => return Err(e),
            }
        }
    }

    /// Geoid undulations of `file` at `points`, reading blocks in small batches so memory
    /// stays bounded by the number of points.
    pub async fn geoid_points(&self, file: &str, points: &[(f64, f64)]) -> Result<Vec<Option<f64>>, TilerError> {
        let mut retried = false;
        loop {
            match self.geoid_points_once(file, points).await {
                Err(e) if is_changed(&e) && !retried => retried = true,
                other => return other,
            }
        }
    }

    async fn geoid_points_once(&self, file: &str, points: &[(f64, f64)]) -> Result<Vec<Option<f64>>, TilerError> {
        let p = self.header(file).await?;
        let mut plan = p.header.geoid_plan(points)?;
        for batch in plan.blocks().chunks(POINT_BATCH) {
            let blocks = self.fetch(file, &p, batch).await?;
            for (off, _) in batch {
                if let Some(b) = blocks.get(off) {
                    plan.absorb(&p.header, *off, b)?;
                }
            }
        }
        Ok(plan.finish())
    }
}
