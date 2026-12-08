//! Range-read GTG grids from the trusted PROJ grid store: the header once per file, then only
//! the blocks a window touches (adjacent blocks share one request).

use super::{Blocks, GtgHeader, LonLatBox, bad};
use crate::TilerError;
use bytes::Bytes;
use cogzilla_io::ProjGridStore;
use cogzilla_proj::{GeoidGrid, ShiftGrid};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// First header read; grown on demand up to [`MAX_HEADER`].
const FIRST_HEADER: u64 = 16 * 1024;
const MAX_HEADER: u64 = 64 * 1024 * 1024;
/// Raw block cache budget across all grid files.
const MAX_CACHED_BYTES: usize = 64 * 1024 * 1024;

/// A run of adjacent blocks: `(start, end, [(offset, len)])`.
type Run = (u64, u64, Vec<(u64, u64)>);

#[derive(Default)]
struct BlockCache {
    map: HashMap<(String, u64), Bytes>,
    bytes: usize,
}

/// Network GTG reader over a [`ProjGridStore`].
pub struct RemoteGtg {
    store: ProjGridStore,
    headers: Mutex<HashMap<String, Arc<GtgHeader>>>,
    blocks: Mutex<BlockCache>,
}

impl std::fmt::Debug for RemoteGtg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemoteGtg").field("store", &self.store).finish_non_exhaustive()
    }
}

impl RemoteGtg {
    pub fn new(store: ProjGridStore) -> Self {
        Self { store, headers: Mutex::default(), blocks: Mutex::default() }
    }

    pub fn store(&self) -> &ProjGridStore {
        &self.store
    }

    async fn header(&self, file: &str) -> Result<Arc<GtgHeader>, TilerError> {
        if let Some(h) = self.headers.lock().ok().and_then(|m| m.get(file).cloned()) {
            return Ok(h);
        }
        let mut len = FIRST_HEADER;
        let header = loop {
            let prefix = self.store.get_range(file, 0, len).await?;
            match GtgHeader::parse(&prefix) {
                Ok(h) => break Arc::new(h),
                Err(Ok(required)) if (prefix.len() as u64) == len && required <= MAX_HEADER => {
                    len = required.max(len * 2).min(MAX_HEADER);
                }
                Err(Ok(_)) => return Err(bad(format!("'{file}' header is truncated or too large"))),
                Err(Err(e)) => return Err(e),
            }
        };
        if let Ok(mut m) = self.headers.lock() {
            m.insert(file.to_string(), Arc::clone(&header));
        }
        Ok(header)
    }

    /// Fetch the blocks `window` of every grid touches, from cache where possible.
    async fn blocks(&self, file: &str, header: &GtgHeader, bbox: LonLatBox) -> Result<HashMap<u64, Bytes>, TilerError> {
        let refs = header.blocks_for(Some(bbox));
        let mut have = HashMap::new();
        let mut missing = Vec::new();
        if let Ok(cache) = self.blocks.lock() {
            for &(off, len) in &refs {
                match cache.map.get(&(file.to_string(), off)) {
                    Some(b) => {
                        have.insert(off, b.clone());
                    }
                    None => missing.push((off, len)),
                }
            }
        } else {
            missing = refs;
        }
        // One request per run of adjacent blocks.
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
            runs.iter().map(|(start, end, _)| self.store.get_range(file, *start, end - start)),
        )
        .await?;
        let mut cache = self.blocks.lock().ok();
        for ((start, _, parts), data) in runs.iter().zip(fetched) {
            for &(off, len) in parts {
                let at = (off - start) as usize;
                if data.len() < at + len as usize {
                    return Err(bad(format!("'{file}' is truncated")));
                }
                let b = data.slice(at..at + len as usize);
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
        let header = self.header(file).await?;
        let blocks = self.blocks(file, &header, bbox).await?;
        header.horizontal(Some(bbox), &Blocks::Fetched(&blocks))
    }

    /// Geoid undulation grid of `file` over `bbox` (lon/lat degrees).
    pub async fn geoid(&self, file: &str, bbox: LonLatBox) -> Result<Option<GeoidGrid>, TilerError> {
        let header = self.header(file).await?;
        let blocks = self.blocks(file, &header, bbox).await?;
        header.geoid(Some(bbox), &Blocks::Fetched(&blocks))
    }
}
