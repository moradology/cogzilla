use cogzilla_zarr::{TimeseriesTzSlab, ZarrWindowBlocks};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{
    ZarrDecodedChunkCache, ZarrHierarchyCache, ZarrRefCache, ZarrRemoteChunkCache,
    ZarrShardIndexCache,
};

pub const MAX_ZARR_REMOTE_CHUNK_CACHE_BYTES: u64 = 128 * 1024 * 1024;
pub const MAX_ZARR_DECODED_CHUNK_CACHE_BYTES: u64 = 128 * 1024 * 1024;
pub const MAX_ZARR_SHARD_INDEX_CACHE_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_ZARR_GEO_CACHE_ENTRIES: usize = 256;
pub const MAX_ZARR_REF_CACHE_ENTRIES: usize = 1024;
pub const MAX_ZARR_SIZE_CACHE_ENTRIES: usize = 8192;

/// Observability counters for Zarr reads, holes, decoded bytes, cap refusals, and geo cache hits.
#[derive(Debug, Default)]
pub struct ZarrMetrics {
    pub stores_opened: AtomicU64,
    pub chunks_fetched: AtomicU64,
    pub chunk_holes: AtomicU64,
    pub bytes_decoded: AtomicU64,
    pub cap_refusals: AtomicU64,
    pub geo_cache_hits: AtomicU64,
    pub geo_cache_misses: AtomicU64,
}

/// Point-in-time snapshot of [`ZarrMetrics`] counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ZarrMetricsSnapshot {
    pub stores_opened: u64,
    pub chunks_fetched: u64,
    pub chunk_holes: u64,
    pub bytes_decoded: u64,
    pub cap_refusals: u64,
    pub geo_cache_hits: u64,
    pub geo_cache_misses: u64,
}

impl ZarrMetrics {
    pub fn snapshot(&self) -> ZarrMetricsSnapshot {
        ZarrMetricsSnapshot {
            stores_opened: self.stores_opened.load(Ordering::Relaxed),
            chunks_fetched: self.chunks_fetched.load(Ordering::Relaxed),
            chunk_holes: self.chunk_holes.load(Ordering::Relaxed),
            bytes_decoded: self.bytes_decoded.load(Ordering::Relaxed),
            cap_refusals: self.cap_refusals.load(Ordering::Relaxed),
            geo_cache_hits: self.geo_cache_hits.load(Ordering::Relaxed),
            geo_cache_misses: self.geo_cache_misses.load(Ordering::Relaxed),
        }
    }
}

/// Point-in-time snapshot of [`ZarrCaches`] telemetry and cache occupancy.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ZarrCacheStats {
    pub stores_opened: u64,
    pub chunks_fetched: u64,
    pub chunk_holes: u64,
    pub bytes_decoded: u64,
    pub cap_refusals: u64,
    pub geo_cache_hits: u64,
    pub geo_cache_misses: u64,
    pub hierarchy_cache_entries: usize,
    pub remote_chunk_cache_bytes: u64,
    pub decoded_chunk_cache_bytes: u64,
    pub shard_index_cache_bytes: u64,
}

/// All Zarr caches + observability metrics scoped to a single [`crate::TilerContext`].
#[derive(Debug)]
pub struct ZarrCaches {
    pub refs: ZarrRefCache,
    pub hierarchies: ZarrHierarchyCache,
    pub remote_chunks: ZarrRemoteChunkCache,
    pub decoded_chunks: ZarrDecodedChunkCache,
    pub shard_indexes: ZarrShardIndexCache,
    pub metrics: ZarrMetrics,
    /// Shared transient working-memory budget for Zarr zonal & raster operations.
    pub working_mem: Arc<cogzilla_rt::WorkingMemoryBudget>,
}

impl Default for ZarrCaches {
    fn default() -> Self {
        Self::new()
    }
}

impl ZarrCaches {
    pub fn new() -> Self {
        Self::with_budgets(
            MAX_ZARR_REMOTE_CHUNK_CACHE_BYTES,
            MAX_ZARR_SHARD_INDEX_CACHE_BYTES,
        )
    }

    /// Construct `ZarrCaches` from one total byte budget, split 1/9 shard index and 8/9 chunks
    /// (half raw, half decoded). 144 MiB reproduces the
    /// [`Self::new`] split of 16 + 64 + 64 MiB; `0` disables every Zarr byte cache.
    pub fn with_total_budget(total_bytes: u64) -> Self {
        let shard_index_bytes = total_bytes / 9;
        let chunk_bytes = total_bytes - shard_index_bytes;
        let decoded_chunk_bytes = chunk_bytes / 2;
        Self::with_split_budgets(
            chunk_bytes - decoded_chunk_bytes,
            decoded_chunk_bytes,
            shard_index_bytes,
        )
    }

    pub fn with_budgets(remote_chunk_bytes: u64, shard_index_bytes: u64) -> Self {
        // Carve the decoded-chunk budget out of `remote_chunk_bytes` so total default Zarr chunk
        // cache memory remains bounded by `remote_chunk_bytes` instead of doubling.
        let decoded_chunk_bytes = (remote_chunk_bytes / 2).min(MAX_ZARR_DECODED_CHUNK_CACHE_BYTES);
        let raw_chunk_bytes = remote_chunk_bytes.saturating_sub(decoded_chunk_bytes);
        Self::with_split_budgets(raw_chunk_bytes, decoded_chunk_bytes, shard_index_bytes)
    }

    /// Construct `ZarrCaches` with explicit independent budgets for raw compressed chunks,
    /// decoded chunks, and sharding index footers. Passing `0` for `raw_chunk_bytes` disables
    /// raw compressed chunk retention (useful on WASM32 where compressed HTTP ranges are
    /// already cached once in JS `SharedFetchPool`).
    pub fn with_split_budgets(
        raw_chunk_bytes: u64,
        decoded_chunk_bytes: u64,
        shard_index_bytes: u64,
    ) -> Self {
        Self {
            refs: ZarrRefCache::new(),
            hierarchies: ZarrHierarchyCache::new(),
            remote_chunks: ZarrRemoteChunkCache::new(raw_chunk_bytes),
            decoded_chunks: ZarrDecodedChunkCache::new(decoded_chunk_bytes),
            shard_indexes: ZarrShardIndexCache::new(shard_index_bytes),
            metrics: ZarrMetrics::default(),
            working_mem: Arc::new(cogzilla_rt::WorkingMemoryBudget::unlimited()),
        }
    }

    /// Attach a shared transient [`cogzilla_rt::WorkingMemoryBudget`] to this cache bundle.
    pub fn with_working_mem(mut self, budget: Arc<cogzilla_rt::WorkingMemoryBudget>) -> Self {
        self.working_mem = budget;
        self
    }

    /// Flush all cached Zarr refs, hierarchies (and their per-store `ZarrGeoCache`s),
    /// remote chunks, decoded chunks, and shard indexes.
    pub fn clear(&self) {
        self.refs.clear();
        self.hierarchies.clear();
        self.remote_chunks.clear();
        self.decoded_chunks.clear();
        self.shard_indexes.clear();
    }

    /// Snapshot current Zarr metrics and cache occupancy.
    pub fn stats(&self) -> ZarrCacheStats {
        let m = self.metrics.snapshot();
        ZarrCacheStats {
            stores_opened: m.stores_opened,
            chunks_fetched: m.chunks_fetched,
            chunk_holes: m.chunk_holes,
            bytes_decoded: m.bytes_decoded,
            cap_refusals: m.cap_refusals,
            geo_cache_hits: m.geo_cache_hits,
            geo_cache_misses: m.geo_cache_misses,
            hierarchy_cache_entries: self.hierarchies.len(),
            remote_chunk_cache_bytes: self.remote_chunks.current_bytes(),
            decoded_chunk_cache_bytes: self.decoded_chunks.current_bytes(),
            shard_index_cache_bytes: self.shard_indexes.current_bytes(),
        }
    }

    fn record_chunk_metrics(&self, chunks: impl IntoIterator<Item = Option<u64>>) {
        let (mut present, mut holes, mut decoded_bytes) = (0u64, 0u64, 0u64);
        for bytes in chunks {
            match bytes {
                Some(n) => {
                    present += 1;
                    decoded_bytes = decoded_bytes.saturating_add(n);
                }
                None => holes += 1,
            }
        }
        self.metrics
            .chunks_fetched
            .fetch_add(present, Ordering::Relaxed);
        self.metrics.chunk_holes.fetch_add(holes, Ordering::Relaxed);
        self.metrics
            .bytes_decoded
            .fetch_add(decoded_bytes, Ordering::Relaxed);
    }

    /// Record chunk/hole/decoded-byte metrics for a completed Zarr window read.
    pub(crate) fn record_window_metrics(&self, wb: &ZarrWindowBlocks) {
        self.record_chunk_metrics(
            wb.blocks
                .iter()
                .map(|b| b.as_ref().map(|b| b.data.byte_len() as u64)),
        );
    }

    /// Record chunk/hole/decoded-byte metrics for an exact 64-bit integer Zarr window read.
    pub(crate) fn record_exact_int64_window_metrics(
        &self,
        wb: &cogzilla_zarr::ZarrExactInt64Window,
    ) {
        self.record_chunk_metrics(
            wb.blocks
                .iter()
                .map(|b| b.as_ref().map(|b| (b.data.len() as u64).saturating_mul(8))),
        );
    }

    /// Record chunk/hole/decoded-byte metrics for a streamed timeseries `tz` slab.
    pub(crate) fn record_timeseries_slab_metrics(&self, slab: &TimeseriesTzSlab) {
        self.record_chunk_metrics(
            slab.chunks
                .iter()
                .map(|b| b.as_ref().map(|b| b.len() as u64)),
        );
    }

    /// Record a Zarr cap refusal (called when `ZarrError::CapExceeded` / `ChunkTooLarge` is hit).
    #[inline]
    pub fn record_cap_refusal(&self) {
        self.metrics.cap_refusals.fetch_add(1, Ordering::Relaxed);
    }
}
