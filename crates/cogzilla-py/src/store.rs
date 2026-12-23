//! Concrete [`PyByteStore`] enum wrapping either the tuned native [`CogStore`] or an in-memory
//! [`MemoryByteStore`] (backed by `bytes::Bytes`) so non-generic
//! PyO3 `#[pyclass]` structs can wrap `TilerContext<PyByteStore>` without dynamic dispatch.
//!
//! Zero `unsafe` code.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use cogzilla_tiler::{
    ByteStore, CoarseBlockSample, CogBlockStore, CogStore, DecodedTile, IoError, MemoryByteStore,
    OpenedCog, RangeResponse, RawBlockCache, RemoteValidator, SingleflightBlockCache, TileByteReq,
};

/// Concrete `ByteStore` + `CogBlockStore` for PyO3 classes.
///
/// `Native` forwards every `ByteStore` and `CogBlockStore` call directly to `CogStore`'s tuned
/// native sync-mmap, range coalescer, tier-2 disk cache, and singleflight LRU implementation.
/// `Memory` serves in-memory `Bytes` (zero-copy for immutable Python `bytes` and full-span
/// `memoryview(bytes)` via `Bytes::from_owner`; `bytearray` and sliced buffers are copied).
#[derive(Clone)]
pub enum PyByteStore {
    Native(Arc<CogStore>),
    Memory(MemoryByteStore),
}

impl PyByteStore {
    pub fn from_memory_bytes(uri: &str, data: Bytes) -> Self {
        let mem = MemoryByteStore::new();
        mem.insert(uri, data);
        Self::Memory(mem)
    }
}

macro_rules! dispatch_store {
    ($this:expr, $s:ident => $body:expr) => {
        match $this {
            Self::Native($s) => $body,
            Self::Memory($s) => $body,
        }
    };
    (cog_block $this:expr, $s:ident => $method:ident($($arg:expr),* $(,)?)) => {
        match $this {
            Self::Native($s) => <CogStore as CogBlockStore>::$method($s.as_ref(), $($arg),*),
            Self::Memory($s) => <MemoryByteStore as CogBlockStore>::$method(&$s, $($arg),*),
        }
    };
    (cog_block_async $this:expr, $s:ident => $method:ident($($arg:expr),* $(,)?)) => {
        match $this {
            Self::Native($s) => <CogStore as CogBlockStore>::$method($s.as_ref(), $($arg),*).await,
            Self::Memory($s) => <MemoryByteStore as CogBlockStore>::$method(&$s, $($arg),*).await,
        }
    };
}

impl ByteStore for PyByteStore {
    fn decode_working_memory(&self) -> Option<&Arc<cogzilla_tiler::WorkingMemoryBudget>> {
        dispatch_store!(self, s => s.decode_working_memory())
    }

    async fn get_range(&self, uri: &str, offset: u64, len: u64) -> Result<RangeResponse, IoError> {
        dispatch_store!(self, s => s.get_range(uri, offset, len).await)
    }

    async fn get_byte_range(
        &self,
        uri: &str,
        range: cogzilla_tiler::ByteRange,
    ) -> Result<RangeResponse, IoError> {
        dispatch_store!(self, s => s.get_byte_range(uri, range).await)
    }

    async fn get_range_validated(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
        validator: Option<&RemoteValidator>,
    ) -> Result<RangeResponse, IoError> {
        dispatch_store!(self, s => s.get_range_validated(uri, offset, len, validator).await)
    }

    async fn get_byte_range_validated(
        &self,
        uri: &str,
        range: cogzilla_tiler::ByteRange,
        validator: Option<&RemoteValidator>,
    ) -> Result<RangeResponse, IoError> {
        dispatch_store!(self, s => s.get_byte_range_validated(uri, range, validator).await)
    }

    async fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> Result<Option<RangeResponse>, IoError> {
        dispatch_store!(self, s => s.get_suffix(uri, suffix_len).await)
    }

    async fn get_size(&self, uri: &str) -> Result<Option<u64>, IoError> {
        dispatch_store!(self, s => s.get_size(uri).await)
    }

    async fn get_ranges(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        max_concurrency: usize,
    ) -> Result<Vec<Bytes>, IoError> {
        dispatch_store!(self, s => s.get_ranges(uri, reqs, max_concurrency).await)
    }

    async fn get_ranges_validated(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        max_concurrency: usize,
        validator: Option<&RemoteValidator>,
    ) -> Result<Vec<Bytes>, IoError> {
        dispatch_store!(
            self,
            s => s.get_ranges_validated(uri, reqs, max_concurrency, validator).await
        )
    }

    async fn get_bytes_capped(&self, uri: &str, max_bytes: usize) -> Result<Bytes, IoError> {
        dispatch_store!(self, s => s.get_bytes_capped(uri, max_bytes).await)
    }

    async fn list_prefix(&self, uri_prefix: &str, max_keys: usize) -> Result<Vec<String>, IoError> {
        dispatch_store!(self, s => s.list_prefix(uri_prefix, max_keys).await)
    }

    async fn head_validator(&self, uri: &str) -> Option<String> {
        dispatch_store!(self, s => s.head_validator(uri).await)
    }

    async fn get_object_conditional(
        &self,
        uri: &str,
        max_bytes: usize,
        validator: Option<&RemoteValidator>,
    ) -> Result<cogzilla_tiler::ConditionalBytes, IoError> {
        dispatch_store!(self, s => s.get_object_conditional(uri, max_bytes, validator).await)
    }

    async fn is_unchanged(&self, uri: &str, validator: &RemoteValidator) -> Result<bool, IoError> {
        dispatch_store!(self, s => s.is_unchanged(uri, validator).await)
    }

    fn remote_cache_ttl(&self) -> Duration {
        dispatch_store!(self, s => s.remote_cache_ttl())
    }

    fn max_open_uris(&self) -> usize {
        dispatch_store!(self, s => s.max_open_uris())
    }

    fn is_local_fs(&self) -> bool {
        dispatch_store!(self, s => s.is_local_fs())
    }

    fn handles_custom_uri(&self, uri: &str) -> bool {
        dispatch_store!(self, s => s.handles_custom_uri(uri))
    }

    fn invalidate_source(&self, uri: &str) {
        dispatch_store!(self, s => s.invalidate_source(uri))
    }

    fn invalidate_all_sources(&self) {
        dispatch_store!(self, s => s.invalidate_all_sources())
    }

    fn store_id(&self) -> u64 {
        dispatch_store!(self, s => s.store_id())
    }

    async fn head_validator_probe(&self, uri: &str) -> Result<cogzilla_tiler::HeadProbe, IoError> {
        dispatch_store!(self, s => s.head_validator_probe(uri).await)
    }

    fn provider_mount_id(&self, uri: &str) -> Option<u64> {
        dispatch_store!(self, s => s.provider_mount_id(uri))
    }
}

/// Explicitly forwards [`CogBlockStore`] methods (including `with_nodata` and `with_rpc`) so
/// [`PyByteStore::Native`] hits `CogStore`'s tuned native mmap / coalescer / disk-cache /
/// singleflight-LRU / handle-preserving view paths.
impl CogBlockStore for PyByteStore {
    fn block_caches(&self, total: usize) -> (Arc<SingleflightBlockCache>, Arc<RawBlockCache>) {
        dispatch_store!(cog_block self, s => block_caches(total))
    }

    fn native_caches(&self) -> Option<(Arc<SingleflightBlockCache>, Arc<RawBlockCache>)> {
        dispatch_store!(cog_block self, s => native_caches())
    }

    fn native_execution_resources(
        &self,
    ) -> Option<(
        Arc<tokio::sync::Semaphore>,
        Arc<cogzilla_tiler::WorkingMemoryBudget>,
        bool,
    )> {
        dispatch_store!(cog_block self, s => native_execution_resources())
    }

    fn caches_opened_cogs(&self) -> bool {
        dispatch_store!(cog_block self, s => caches_opened_cogs())
    }

    async fn cached_cog_is_current(&self, cog: &OpenedCog) -> Result<bool, IoError> {
        dispatch_store!(cog_block_async self, s => cached_cog_is_current(cog))
    }

    async fn reopen_stale_cog(&self, uri: &str, id: u64) -> Result<Arc<OpenedCog>, IoError> {
        dispatch_store!(cog_block_async self, s => reopen_stale_cog(uri, id))
    }

    async fn open_cog(&self, uri: &str, id: u64) -> Result<Arc<OpenedCog>, IoError> {
        dispatch_store!(cog_block_async self, s => open_cog(uri, id))
    }

    async fn get_blocks(
        &self,
        cache: &Arc<SingleflightBlockCache>,
        raw_cache: &Arc<RawBlockCache>,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<Vec<Option<Arc<DecodedTile>>>, IoError> {
        dispatch_store!(cog_block_async self, s => get_blocks(cache, raw_cache, cog, ifd_idx, tile_indices))
    }

    async fn get_blocks_unmasked(
        &self,
        cache: &Arc<SingleflightBlockCache>,
        raw_cache: &Arc<RawBlockCache>,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<Vec<Option<Arc<DecodedTile>>>, IoError> {
        dispatch_store!(cog_block_async self, s => get_blocks_unmasked(cache, raw_cache, cog, ifd_idx, tile_indices))
    }

    fn try_get_blocks_sync(
        &self,
        cache: &Arc<SingleflightBlockCache>,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<Option<Vec<Option<Arc<DecodedTile>>>>, IoError> {
        dispatch_store!(cog_block self, s => try_get_blocks_sync(cache, cog, ifd_idx, tile_indices))
    }

    async fn get_raw_block(
        &self,
        raw_cache: &Arc<RawBlockCache>,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_idx: u32,
        offset: u64,
        byte_len: u32,
    ) -> Result<Bytes, IoError> {
        dispatch_store!(cog_block_async self, s => get_raw_block(raw_cache, cog, ifd_idx, tile_idx, offset, byte_len))
    }

    async fn sample_coarse_blocks(
        &self,
        cache: &Arc<SingleflightBlockCache>,
        raw_cache: &Arc<RawBlockCache>,
        cog: &OpenedCog,
        bands_1based: &[u16],
        max_tiles: usize,
        apply_mask: bool,
    ) -> Result<CoarseBlockSample, IoError> {
        dispatch_store!(cog_block_async self, s => sample_coarse_blocks(cache, raw_cache, cog, bands_1based, max_tiles, apply_mask))
    }

    fn try_open_native_source(
        &self,
        uri: &str,
    ) -> Result<Option<cogzilla_tiler::CogSource>, IoError> {
        dispatch_store!(cog_block self, s => try_open_native_source(uri))
    }

    fn with_nodata(&self, cog: &Arc<OpenedCog>, nodata: Option<f64>) -> Arc<OpenedCog> {
        dispatch_store!(cog_block self, s => with_nodata(cog, nodata))
    }

    fn with_rpc(&self, cog: &Arc<OpenedCog>, rpc: cogzilla_tiler::RpcCoeffs) -> Arc<OpenedCog> {
        dispatch_store!(cog_block self, s => with_rpc(cog, rpc))
    }

    async fn ensure_uris_fresh(
        &self,
        uris: &[String],
    ) -> Result<cogzilla_tiler::UriFreshness, IoError> {
        dispatch_store!(cog_block_async self, s => ensure_uris_fresh(uris))
    }

    async fn post_json_capped(
        &self,
        url: &str,
        body: &str,
        max_bytes: usize,
    ) -> Result<Bytes, IoError> {
        dispatch_store!(cog_block_async self, s => post_json_capped(url, body, max_bytes))
    }

    async fn run_heavy_cpu<F, R>(&self, f: F) -> Result<R, IoError>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        dispatch_store!(cog_block_async self, s => run_heavy_cpu(f))
    }
}

#[cfg(test)]
mod tests;
