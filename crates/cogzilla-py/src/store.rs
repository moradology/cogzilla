//! Concrete [`PyByteStore`] enum wrapping either the tuned native [`CogStore`] or an in-memory
//! [`MemoryByteStore`] (backed by `bytes::Bytes`) so non-generic
//! PyO3 `#[pyclass]` structs can wrap `TilerContext<PyByteStore>` without dynamic dispatch.
//!
//! Zero `unsafe` code.

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use cogzilla_tiler::{
    ByteStore, CoarseBlockSample, CogBlockStore, CogStore, DecodedTile, IoError, MaybeSend,
    MemoryByteStore, OpenedCog, RangeResponse, RawBlockCache, RemoteValidator,
    SingleflightBlockCache, TileByteReq,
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

    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let (this, uri) = (self.clone(), uri.to_string());
        async move { dispatch_store!(this, s => s.get_range(&uri, offset, len).await) }
    }

    fn get_byte_range(
        &self,
        uri: &str,
        range: cogzilla_tiler::ByteRange,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let (this, uri) = (self.clone(), uri.to_string());
        async move { dispatch_store!(this, s => s.get_byte_range(&uri, range).await) }
    }

    fn get_range_validated(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let (this, uri, val) = (self.clone(), uri.to_string(), validator.cloned());
        async move {
            dispatch_store!(this, s => s.get_range_validated(&uri, offset, len, val.as_ref()).await)
        }
    }

    fn get_byte_range_validated(
        &self,
        uri: &str,
        range: cogzilla_tiler::ByteRange,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let (this, uri, val) = (self.clone(), uri.to_string(), validator.cloned());
        async move {
            dispatch_store!(this, s => s.get_byte_range_validated(&uri, range, val.as_ref()).await)
        }
    }

    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend {
        let (this, uri) = (self.clone(), uri.to_string());
        async move { dispatch_store!(this, s => s.get_suffix(&uri, suffix_len).await) }
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        let (this, uri) = (self.clone(), uri.to_string());
        async move { dispatch_store!(this, s => s.get_size(&uri).await) }
    }

    fn get_ranges(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        max_concurrency: usize,
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        let (this, uri, reqs) = (self.clone(), uri.to_string(), reqs.to_vec());
        async move { dispatch_store!(this, s => s.get_ranges(&uri, &reqs, max_concurrency).await) }
    }

    fn get_ranges_validated(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        max_concurrency: usize,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        let (this, uri, reqs, val) = (
            self.clone(),
            uri.to_string(),
            reqs.to_vec(),
            validator.cloned(),
        );
        async move {
            dispatch_store!(
                this,
                s => s.get_ranges_validated(&uri, &reqs, max_concurrency, val.as_ref()).await
            )
        }
    }

    fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        let (this, uri) = (self.clone(), uri.to_string());
        async move { dispatch_store!(this, s => s.get_bytes_capped(&uri, max_bytes).await) }
    }

    fn list_prefix(
        &self,
        uri_prefix: &str,
        max_keys: usize,
    ) -> impl Future<Output = Result<Vec<String>, IoError>> + MaybeSend {
        let (this, prefix) = (self.clone(), uri_prefix.to_string());
        async move { dispatch_store!(this, s => s.list_prefix(&prefix, max_keys).await) }
    }

    fn head_validator(&self, uri: &str) -> impl Future<Output = Option<String>> + MaybeSend {
        let (this, uri) = (self.clone(), uri.to_string());
        async move { dispatch_store!(this, s => s.head_validator(&uri).await) }
    }

    fn get_object_conditional(
        &self,
        uri: &str,
        max_bytes: usize,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<cogzilla_tiler::ConditionalBytes, IoError>> + MaybeSend {
        let (this, uri, val) = (self.clone(), uri.to_string(), validator.cloned());
        async move {
            dispatch_store!(this, s => s.get_object_conditional(&uri, max_bytes, val.as_ref()).await)
        }
    }

    fn is_unchanged(
        &self,
        uri: &str,
        validator: &RemoteValidator,
    ) -> impl Future<Output = bool> + MaybeSend {
        let (this, uri, val) = (self.clone(), uri.to_string(), validator.clone());
        async move { dispatch_store!(this, s => s.is_unchanged(&uri, &val).await) }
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

    fn head_validator_probe(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<cogzilla_tiler::HeadProbe, IoError>> + MaybeSend {
        let (this, uri) = (self.clone(), uri.to_string());
        async move { dispatch_store!(this, s => s.head_validator_probe(&uri).await) }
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

    fn cached_cog_is_current(
        &self,
        cog: &OpenedCog,
    ) -> impl Future<Output = Result<bool, IoError>> + MaybeSend {
        let this = self.clone();
        async move { dispatch_store!(cog_block_async this, s => cached_cog_is_current(cog)) }
    }

    fn reopen_stale_cog(
        &self,
        uri: &str,
        id: u64,
    ) -> impl Future<Output = Result<Arc<OpenedCog>, IoError>> + MaybeSend {
        let (this, uri) = (self.clone(), uri.to_string());
        async move { dispatch_store!(cog_block_async this, s => reopen_stale_cog(&uri, id)) }
    }

    fn open_cog(
        &self,
        uri: &str,
        id: u64,
    ) -> impl Future<Output = Result<Arc<OpenedCog>, IoError>> + MaybeSend {
        let (this, uri) = (self.clone(), uri.to_string());
        async move { dispatch_store!(cog_block_async this, s => open_cog(&uri, id)) }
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

    fn ensure_uris_fresh(
        &self,
        uris: &[String],
    ) -> impl Future<Output = Result<cogzilla_tiler::UriFreshness, IoError>> + MaybeSend {
        let this = self.clone();
        let owned = uris.to_vec();
        async move { dispatch_store!(cog_block_async this, s => ensure_uris_fresh(&owned)) }
    }

    fn post_json_capped(
        &self,
        url: &str,
        body: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        let (this, url, body) = (self.clone(), url.to_string(), body.to_string());
        async move {
            dispatch_store!(cog_block_async this, s => post_json_capped(&url, &body, max_bytes))
        }
    }

    fn run_heavy_cpu<F, R>(&self, f: F) -> impl Future<Output = Result<R, IoError>> + MaybeSend
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        let this = self.clone();
        async move { dispatch_store!(cog_block_async this, s => run_heavy_cpu(f)) }
    }
}

#[cfg(test)]
mod tests;
