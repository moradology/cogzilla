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
    SingleflightBlockCache, TileByteReq, ZarrByteStore,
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
    pub fn native(store: Arc<CogStore>) -> Self {
        Self::Native(store)
    }

    pub fn from_memory_bytes(uri: &str, data: Bytes) -> Self {
        let mem = MemoryByteStore::new();
        mem.insert(uri, data);
        Self::Memory(mem)
    }

    pub fn as_native(&self) -> Option<&Arc<CogStore>> {
        match self {
            Self::Native(s) => Some(s),
            Self::Memory(_) => None,
        }
    }
}

impl ByteStore for PyByteStore {
    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let this = self.clone();
        let uri_owned = uri.to_string();
        async move {
            match this {
                Self::Native(s) => s.get_range(&uri_owned, offset, len).await,
                Self::Memory(m) => m.get_range(&uri_owned, offset, len).await,
            }
        }
    }

    fn get_range_validated(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let this = self.clone();
        let uri_owned = uri.to_string();
        let val_owned = validator.cloned();
        async move {
            match this {
                Self::Native(s) => {
                    s.get_range_validated(&uri_owned, offset, len, val_owned.as_ref())
                        .await
                }
                Self::Memory(m) => {
                    m.get_range_validated(&uri_owned, offset, len, val_owned.as_ref())
                        .await
                }
            }
        }
    }

    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend {
        let this = self.clone();
        let uri_owned = uri.to_string();
        async move {
            match this {
                Self::Native(s) => s.get_suffix(&uri_owned, suffix_len).await,
                Self::Memory(m) => m.get_suffix(&uri_owned, suffix_len).await,
            }
        }
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        let this = self.clone();
        let uri_owned = uri.to_string();
        async move {
            match this {
                Self::Native(s) => s.get_size(&uri_owned).await,
                Self::Memory(m) => m.get_size(&uri_owned).await,
            }
        }
    }

    fn get_ranges(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        max_concurrency: usize,
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        let this = self.clone();
        let uri_owned = uri.to_string();
        let reqs_owned = reqs.to_vec();
        async move {
            match this {
                Self::Native(s) => s.get_ranges(&uri_owned, &reqs_owned, max_concurrency).await,
                Self::Memory(m) => m.get_ranges(&uri_owned, &reqs_owned, max_concurrency).await,
            }
        }
    }

    fn get_ranges_validated(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        max_concurrency: usize,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        let this = self.clone();
        let uri_owned = uri.to_string();
        let reqs_owned = reqs.to_vec();
        let val_owned = validator.cloned();
        async move {
            match this {
                Self::Native(s) => {
                    s.get_ranges_validated(&uri_owned, &reqs_owned, max_concurrency, val_owned.as_ref())
                        .await
                }
                Self::Memory(m) => {
                    m.get_ranges_validated(&uri_owned, &reqs_owned, max_concurrency, val_owned.as_ref())
                        .await
                }
            }
        }
    }

    fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        let this = self.clone();
        let uri_owned = uri.to_string();
        async move {
            match this {
                Self::Native(s) => s.get_bytes_capped(&uri_owned, max_bytes).await,
                Self::Memory(m) => m.get_bytes_capped(&uri_owned, max_bytes).await,
            }
        }
    }

    fn list_prefix(
        &self,
        uri_prefix: &str,
        max_keys: usize,
    ) -> impl Future<Output = Result<Vec<String>, IoError>> + MaybeSend {
        let this = self.clone();
        let prefix_owned = uri_prefix.to_string();
        async move {
            match this {
                Self::Native(s) => s.list_prefix(&prefix_owned, max_keys).await,
                Self::Memory(m) => m.list_prefix(&prefix_owned, max_keys).await,
            }
        }
    }
}

/// Explicitly overrides ALL six [`CogBlockStore`] methods so [`PyByteStore::Native`] hits
/// `CogStore`'s tuned native mmap / coalescer / disk-cache / singleflight-LRU fast paths.
impl CogBlockStore for PyByteStore {
    fn caches_opened_cogs(&self) -> bool {
        matches!(self, Self::Native(_))
    }

    fn open_cog(
        &self,
        uri: &str,
        id: u64,
    ) -> impl Future<Output = Result<Arc<OpenedCog>, IoError>> + MaybeSend {
        let this = self.clone();
        let uri_owned = uri.to_string();
        async move {
            match this {
                Self::Native(s) => <CogStore as CogBlockStore>::open_cog(s.as_ref(), &uri_owned, id).await,
                Self::Memory(m) => <MemoryByteStore as CogBlockStore>::open_cog(&m, &uri_owned, id).await,
            }
        }
    }

    async fn get_blocks(
        &self,
        cache: &Arc<SingleflightBlockCache>,
        raw_cache: &Arc<RawBlockCache>,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<Vec<Option<Arc<DecodedTile>>>, IoError> {
        match self {
            Self::Native(s) => {
                <CogStore as CogBlockStore>::get_blocks(
                    s.as_ref(),
                    cache,
                    raw_cache,
                    cog,
                    ifd_idx,
                    tile_indices,
                )
                .await
            }
            Self::Memory(m) => {
                <MemoryByteStore as CogBlockStore>::get_blocks(
                    m,
                    cache,
                    raw_cache,
                    cog,
                    ifd_idx,
                    tile_indices,
                )
                .await
            }
        }
    }

    async fn get_blocks_unmasked(
        &self,
        cache: &Arc<SingleflightBlockCache>,
        raw_cache: &Arc<RawBlockCache>,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<Vec<Option<Arc<DecodedTile>>>, IoError> {
        match self {
            Self::Native(s) => {
                <CogStore as CogBlockStore>::get_blocks_unmasked(
                    s.as_ref(),
                    cache,
                    raw_cache,
                    cog,
                    ifd_idx,
                    tile_indices,
                )
                .await
            }
            Self::Memory(m) => {
                <MemoryByteStore as CogBlockStore>::get_blocks_unmasked(
                    m,
                    cache,
                    raw_cache,
                    cog,
                    ifd_idx,
                    tile_indices,
                )
                .await
            }
        }
    }

    fn try_get_blocks_sync(
        &self,
        cache: &Arc<SingleflightBlockCache>,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<Option<Vec<Option<Arc<DecodedTile>>>>, IoError> {
        match self {
            Self::Native(s) => {
                <CogStore as CogBlockStore>::try_get_blocks_sync(s.as_ref(), cache, cog, ifd_idx, tile_indices)
            }
            Self::Memory(m) => {
                <MemoryByteStore as CogBlockStore>::try_get_blocks_sync(m, cache, cog, ifd_idx, tile_indices)
            }
        }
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
        match self {
            Self::Native(s) => {
                <CogStore as CogBlockStore>::get_raw_block(
                    s.as_ref(),
                    raw_cache,
                    cog,
                    ifd_idx,
                    tile_idx,
                    offset,
                    byte_len,
                )
                .await
            }
            Self::Memory(m) => {
                <MemoryByteStore as CogBlockStore>::get_raw_block(
                    m,
                    raw_cache,
                    cog,
                    ifd_idx,
                    tile_idx,
                    offset,
                    byte_len,
                )
                .await
            }
        }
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
        match self {
            Self::Native(s) => {
                <CogStore as CogBlockStore>::sample_coarse_blocks(
                    s.as_ref(),
                    cache,
                    raw_cache,
                    cog,
                    bands_1based,
                    max_tiles,
                    apply_mask,
                )
                .await
            }
            Self::Memory(m) => {
                <MemoryByteStore as CogBlockStore>::sample_coarse_blocks(
                    m,
                    cache,
                    raw_cache,
                    cog,
                    bands_1based,
                    max_tiles,
                    apply_mask,
                )
                .await
            }
        }
    }
}

/// Explicitly forward [`ZarrByteStore`] methods so `ZarrReader<PyByteStore>` hits `CogStore`'s
/// tuned native range/prefix/validator paths and `MemoryByteStore`'s in-memory path.
impl ZarrByteStore for PyByteStore {
    fn zarr_list_prefix(
        &self,
        uri_prefix: &str,
        max_keys: usize,
    ) -> impl Future<Output = Result<Option<Vec<String>>, IoError>> + MaybeSend {
        let this = self.clone();
        let prefix = uri_prefix.to_string();
        async move {
            match this {
                Self::Native(s) => s.zarr_list_prefix(&prefix, max_keys).await,
                Self::Memory(m) => m.zarr_list_prefix(&prefix, max_keys).await,
            }
        }
    }

    fn zarr_head_validator(
        &self,
        uri: &str,
    ) -> impl Future<Output = Option<String>> + MaybeSend {
        let this = self.clone();
        let uri_owned = uri.to_string();
        async move {
            match this {
                Self::Native(s) => s.zarr_head_validator(&uri_owned).await,
                Self::Memory(m) => m.zarr_head_validator(&uri_owned).await,
            }
        }
    }

    fn zarr_remote_cache_ttl(&self) -> Duration {
        match self {
            Self::Native(s) => s.zarr_remote_cache_ttl(),
            Self::Memory(m) => m.zarr_remote_cache_ttl(),
        }
    }

    fn zarr_max_open_uris(&self) -> usize {
        match self {
            Self::Native(s) => s.zarr_max_open_uris(),
            Self::Memory(m) => m.zarr_max_open_uris(),
        }
    }

    fn zarr_is_local_fs(&self) -> bool {
        match self {
            Self::Native(s) => s.zarr_is_local_fs(),
            Self::Memory(m) => m.zarr_is_local_fs(),
        }
    }

    fn zarr_fetch_ranges(
        &self,
        uri: &str,
        ranges: &[(u64, u64)],
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        let this = self.clone();
        let uri_owned = uri.to_string();
        let reqs = ranges.to_vec();
        async move {
            match this {
                Self::Native(s) => s.zarr_fetch_ranges(&uri_owned, &reqs).await,
                Self::Memory(m) => m.zarr_fetch_ranges(&uri_owned, &reqs).await,
            }
        }
    }

    fn zarr_fetch_suffix_with_size(
        &self,
        uri: &str,
        suffix_bytes: u64,
    ) -> impl Future<Output = Result<Option<(Bytes, u64)>, IoError>> + MaybeSend {
        let this = self.clone();
        let uri_owned = uri.to_string();
        async move {
            match this {
                Self::Native(s) => s.zarr_fetch_suffix_with_size(&uri_owned, suffix_bytes).await,
                Self::Memory(m) => m.zarr_fetch_suffix_with_size(&uri_owned, suffix_bytes).await,
            }
        }
    }

    fn zarr_fetch_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        let this = self.clone();
        let uri_owned = uri.to_string();
        async move {
            match this {
                Self::Native(s) => s.zarr_fetch_size(&uri_owned).await,
                Self::Memory(m) => m.zarr_fetch_size(&uri_owned).await,
            }
        }
    }

    fn zarr_fetch_range(
        &self,
        uri: &str,
        start: u64,
        end: u64,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        let this = self.clone();
        let uri_owned = uri.to_string();
        async move {
            match this {
                Self::Native(s) => s.zarr_fetch_range(&uri_owned, start, end).await,
                Self::Memory(m) => m.zarr_fetch_range(&uri_owned, start, end).await,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn py_byte_store_memory_roundtrip() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("rt");
        let payload = Bytes::from_static(b"hello cogzilla-py zero-copy store");
        let store = PyByteStore::from_memory_bytes("memory://test.tif", payload.clone());
        rt.block_on(async move {
            assert_eq!(
                store.get_size("memory://test.tif").await.unwrap(),
                Some(payload.len() as u64)
            );
            let range = store.get_range("memory://test.tif", 6, 8).await.unwrap();
            assert_eq!(&range.bytes[..], b"cogzilla");
            let full = store.get_bytes_capped("memory://test.tif", 1024).await.unwrap();
            assert_eq!(full, payload);
        });
    }

    #[test]
    fn py_byte_store_native_constructs() {
        let cog_store = Arc::new(CogStore::new(16 * 1024 * 1024));
        let store = PyByteStore::native(Arc::clone(&cog_store));
        assert!(store.as_native().is_some());
    }
}
