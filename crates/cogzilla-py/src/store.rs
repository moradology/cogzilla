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

    fn store_id(&self) -> u64 {
        match self {
            Self::Native(s) => s.store_id(),
            Self::Memory(m) => m.store_id(),
        }
    }
}

<<<<<<< HEAD
/// Explicitly overrides [`CogBlockStore`] methods (including `with_nodata`) so
/// [`PyByteStore::Native`] hits `CogStore`'s tuned native mmap / coalescer / disk-cache /
/// singleflight-LRU / handle-preserving view paths.
=======
/// Explicitly forwards [`CogBlockStore`] methods so [`PyByteStore::Native`] hits
/// `CogStore`'s tuned native mmap / coalescer / disk-cache / singleflight-LRU / memoized-view fast paths.
>>>>>>> 1687cc61 (fix(io,proj,wasm,py): resolve #1995, #1996, #1997, #1998)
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
    fn with_nodata(&self, cog: &Arc<OpenedCog>, nodata: Option<f64>) -> Arc<OpenedCog> {
        match self {
            Self::Native(s) => <CogStore as CogBlockStore>::with_nodata(s.as_ref(), cog, nodata),
            Self::Memory(m) => <MemoryByteStore as CogBlockStore>::with_nodata(m, cog, nodata),
        }
    }

    fn with_rpc(
        &self,
        cog: &Arc<OpenedCog>,
        rpc: cogzilla_tiler::RpcCoeffs,
    ) -> Arc<OpenedCog> {
        match self {
            Self::Native(s) => <CogStore as CogBlockStore>::with_rpc(s.as_ref(), cog, rpc),
            Self::Memory(m) => <MemoryByteStore as CogBlockStore>::with_rpc(m, cog, rpc),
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
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);

    /// Minimal RAII temp directory without external test dependencies.
    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let path = std::env::temp_dir().join(format!("cogzilla_py_{prefix}_{pid}_{id}"));
            std::fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn block_on<F: Future>(fut: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("tokio current_thread runtime")
            .block_on(fut)
    }

    /// Deterministic payload large enough to exercise multi-range coalescing, overlapping
    /// slices, suffix reads, and capped-read limits without excessive I/O.
    fn sample_payload(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| ((i.wrapping_mul(31).wrapping_add(17)) & 0xff) as u8)
            .collect()
    }

    fn is_not_found_error(err: &IoError) -> bool {
        match err.root() {
            IoError::HttpStatus { status: 404, .. } => true,
            IoError::Fs(io_err) => io_err.kind() == std::io::ErrorKind::NotFound,
            _ => false,
        }
    }

    fn is_too_large_error(err: &IoError) -> bool {
        matches!(err.root(), IoError::ResponseTooLarge { .. })
    }

    fn is_source_changed_error(err: &IoError) -> bool {
        matches!(err.root(), IoError::SourceChanged { .. })
    }

    /// Shared [`ByteStore`] conformance harness exercised against both [`PyByteStore::Memory`]
    /// and [`PyByteStore::Native`] (`Part of #1021`).
    async fn run_py_bytestore_conformance(
        store: &PyByteStore,
        existing_uri: &str,
        missing_uri: &str,
        expected: &[u8],
    ) {
        let total = expected.len() as u64;
        assert!(
            expected.len() >= 128,
            "conformance payload must be at least 128 bytes"
        );

        // 1. store_id() is non-zero and preserved across Clone
        let cloned = store.clone();
        assert_ne!(
            store.store_id(),
            0,
            "PyByteStore::store_id() must forward non-zero ID from inner store"
        );
        assert_eq!(
            store.store_id(),
            cloned.store_id(),
            "store_id() must be preserved across Clone"
        );

        // 2. get_size() for existing & missing objects
        assert_eq!(
            store
                .get_size(existing_uri)
                .await
                .expect("get_size(existing) should succeed"),
            Some(total),
            "get_size() must equal expected.len()"
        );
        assert_eq!(
            store
                .get_size(missing_uri)
                .await
                .expect("get_size(missing) should return Ok(None)"),
            None,
            "get_size(missing) must return Ok(None)"
        );

        // 3. get_range: full range, interior slice, single-byte (first/mid/last), end-aligned
        let full = store
            .get_range(existing_uri, 0, total)
            .await
            .expect("full get_range should succeed");
        assert_eq!(full.bytes.as_ref(), expected, "full range bytes mismatch");
        assert_eq!(full.total_size, Some(total), "full range total_size mismatch");

        let interior = store
            .get_range(existing_uri, 13, 77)
            .await
            .expect("interior get_range should succeed");
        assert_eq!(interior.bytes.as_ref(), &expected[13..90]);
        assert_eq!(interior.total_size, Some(total));

        for &pos in &[0usize, expected.len() / 2, expected.len() - 1] {
            let one = store
                .get_range(existing_uri, pos as u64, 1)
                .await
                .expect("single-byte get_range should succeed");
            assert_eq!(
                one.bytes.as_ref(),
                &expected[pos..pos + 1],
                "single-byte read at offset {pos} mismatch"
            );
        }

        let tail_off = expected.len() - 32;
        let end_aligned = store
            .get_range(existing_uri, tail_off as u64, 32)
            .await
            .expect("end-aligned get_range should succeed");
        assert_eq!(end_aligned.bytes.as_ref(), &expected[tail_off..]);

        // 4. get_range edge cases: zero-length, past-EOF clamping, at-EOF, well-past-EOF
        let zero = store
            .get_range(existing_uri, 10, 0)
            .await
            .expect("zero-length get_range should succeed");
        assert!(zero.bytes.is_empty(), "zero-length range must return empty");

        let clamp_off = expected.len() - 11;
        let clamped = store
            .get_range(existing_uri, clamp_off as u64, 256)
            .await
            .expect("clamped past-EOF get_range should succeed");
        assert_eq!(
            clamped.bytes.as_ref(),
            &expected[clamp_off..],
            "clamped past-EOF read must truncate cleanly at EOF"
        );

        let at_eof = store
            .get_range(existing_uri, total, 16)
            .await
            .expect("at-EOF get_range should succeed");
        assert!(at_eof.bytes.is_empty(), "read at EOF must return empty");

        let past_eof = store
            .get_range(existing_uri, total + 100, 32)
            .await
            .expect("past-EOF get_range should succeed");
        assert!(past_eof.bytes.is_empty(), "read past EOF must return empty");

        // 5. get_ranges: empty, single, multi (disjoint, overlapping, out-of-order, zero-length,
        //    and past-EOF clamping)
        let empty_batch = store
            .get_ranges(existing_uri, &[], 4)
            .await
            .expect("empty get_ranges should succeed");
        assert!(empty_batch.is_empty());

        let single_req = [TileByteReq {
            slot: 0,
            offset: 25,
            len: 37,
        }];
        let single_batch = store
            .get_ranges(existing_uri, &single_req, 2)
            .await
            .expect("single get_ranges should succeed");
        assert_eq!(single_batch.len(), 1);
        assert_eq!(single_batch[0].as_ref(), &expected[25..62]);

        let multi_reqs = [
            // Out-of-order tail slice
            TileByteReq {
                slot: 0,
                offset: (expected.len() - 16) as u64,
                len: 16,
            },
            // Overlapping pair (10..40 and 24..60)
            TileByteReq {
                slot: 1,
                offset: 10,
                len: 30,
            },
            TileByteReq {
                slot: 2,
                offset: 24,
                len: 36,
            },
            // Disjoint interior slice
            TileByteReq {
                slot: 3,
                offset: 512,
                len: 64,
            },
            // Zero-length slice
            TileByteReq {
                slot: 4,
                offset: 100,
                len: 0,
            },
            // Past-EOF clamped slice (starts 9 bytes before EOF, requests 64 bytes)
            TileByteReq {
                slot: 5,
                offset: (expected.len() - 9) as u64,
                len: 64,
            },
            // Starting at/past EOF
            TileByteReq {
                slot: 6,
                offset: total + 10,
                len: 16,
            },
            // Start of object (out-of-order)
            TileByteReq {
                slot: 7,
                offset: 0,
                len: 8,
            },
        ];
        let multi_batch = store
            .get_ranges(existing_uri, &multi_reqs, 2)
            .await
            .expect("multi get_ranges should succeed");
        assert_eq!(multi_batch.len(), multi_reqs.len());
        for (req, got) in multi_reqs.iter().zip(&multi_batch) {
            let start = (req.offset as usize).min(expected.len());
            let end = start.saturating_add(req.len as usize).min(expected.len());
            assert_eq!(
                got.as_ref(),
                &expected[start..end],
                "get_ranges slot {} (offset={}, len={}) mismatch",
                req.slot,
                req.offset,
                req.len
            );
        }

        // 6. get_suffix: partial, larger-than-object clamped, zero
        let suffix = store
            .get_suffix(existing_uri, 24)
            .await
            .expect("get_suffix(24) should succeed")
            .expect("backend should return Some for get_suffix");
        assert_eq!(suffix.bytes.as_ref(), &expected[expected.len() - 24..]);
        assert_eq!(suffix.total_size, Some(total));

        let suffix_clamped = store
            .get_suffix(existing_uri, total + 64)
            .await
            .expect("clamped get_suffix should succeed")
            .expect("backend should return Some for clamped get_suffix");
        assert_eq!(suffix_clamped.bytes.as_ref(), expected);
        assert_eq!(suffix_clamped.total_size, Some(total));

        let suffix_zero = store
            .get_suffix(existing_uri, 0)
            .await
            .expect("get_suffix(0) should succeed");
        if let Some(sz) = suffix_zero {
            assert!(sz.bytes.is_empty(), "get_suffix(0) must return empty bytes");
        }

        // 7. get_range_validated & get_ranges_validated: None, matching, and mismatched validator
        let validated_none = store
            .get_range_validated(existing_uri, 20, 40, None)
            .await
            .expect("get_range_validated(None) should succeed");
        assert_eq!(validated_none.bytes.as_ref(), &expected[20..60]);

        let matching_validator = RemoteValidator::from_response(&full)
            .expect("both MemoryByteStore and local CogStore should return an ETag validator");
        let stale_validator = RemoteValidator {
            etag: Some("\"stale-validator-1021\"".to_string()),
            last_modified: None,
        };

        let validated_ok = store
            .get_range_validated(existing_uri, 20, 40, Some(&matching_validator))
            .await
            .expect("get_range_validated with matching validator should succeed");
        assert_eq!(validated_ok.bytes.as_ref(), &expected[20..60]);

        let validated_err = store
            .get_range_validated(existing_uri, 20, 40, Some(&stale_validator))
            .await
            .expect_err("get_range_validated with mismatched validator must fail");
        assert!(
            is_source_changed_error(&validated_err),
            "expected IoError::SourceChanged, got {validated_err:?}"
        );

        let val_reqs = [
            TileByteReq {
                slot: 0,
                offset: 64,
                len: 32,
            },
            TileByteReq {
                slot: 1,
                offset: 4,
                len: 20,
            },
            TileByteReq {
                slot: 2,
                offset: 16,
                len: 24,
            },
        ];
        let ranges_val_none = store
            .get_ranges_validated(existing_uri, &val_reqs, 2, None)
            .await
            .expect("get_ranges_validated(None) should succeed");
        let ranges_val_ok = store
            .get_ranges_validated(existing_uri, &val_reqs, 2, Some(&matching_validator))
            .await
            .expect("get_ranges_validated with matching validator should succeed");
        assert_eq!(ranges_val_none, ranges_val_ok);
        for (req, got) in val_reqs.iter().zip(&ranges_val_ok) {
            let s = req.offset as usize;
            let e = s + req.len as usize;
            assert_eq!(got.as_ref(), &expected[s..e]);
        }

        let ranges_val_err = store
            .get_ranges_validated(existing_uri, &val_reqs, 2, Some(&stale_validator))
            .await
            .expect_err("get_ranges_validated with mismatched validator must fail");
        assert!(
            is_source_changed_error(&ranges_val_err),
            "expected IoError::SourceChanged for get_ranges_validated, got {ranges_val_err:?}"
        );

        // 8. get_bytes_capped: exact cap succeeds, cap < len returns ResponseTooLarge
        let capped_ok = store
            .get_bytes_capped(existing_uri, expected.len())
            .await
            .expect("get_bytes_capped at exact size should succeed");
        assert_eq!(capped_ok.as_ref(), expected);

        let capped_err = store
            .get_bytes_capped(existing_uri, expected.len() - 1)
            .await
            .expect_err("get_bytes_capped below object size must fail");
        assert!(
            is_too_large_error(&capped_err),
            "expected IoError::ResponseTooLarge, got {capped_err:?}"
        );

        // 9. Missing object error semantics across all read methods
        let missing_range = store
            .get_range(missing_uri, 0, 16)
            .await
            .expect_err("get_range(missing) must fail");
        assert!(
            is_not_found_error(&missing_range),
            "expected NotFound/404 for get_range(missing), got {missing_range:?}"
        );

        let missing_ranges = store
            .get_ranges(
                missing_uri,
                &[TileByteReq {
                    slot: 0,
                    offset: 0,
                    len: 16,
                }],
                2,
            )
            .await
            .expect_err("get_ranges(missing) must fail");
        assert!(
            is_not_found_error(&missing_ranges),
            "expected NotFound/404 for get_ranges(missing), got {missing_ranges:?}"
        );

        let missing_suffix = store
            .get_suffix(missing_uri, 16)
            .await
            .expect_err("get_suffix(missing) must fail");
        assert!(
            is_not_found_error(&missing_suffix),
            "expected NotFound/404 for get_suffix(missing), got {missing_suffix:?}"
        );

        let missing_capped = store
            .get_bytes_capped(missing_uri, 1024)
            .await
            .expect_err("get_bytes_capped(missing) must fail");
        assert!(
            is_not_found_error(&missing_capped),
            "expected NotFound/404 for get_bytes_capped(missing), got {missing_capped:?}"
        );

        // 10. Repeated reads across Clone return identical bytes
        for round in 0..3 {
            let r1 = store
                .get_range(existing_uri, 0, total)
                .await
                .expect("repeated full read should succeed");
            let r2 = cloned
                .get_range(existing_uri, 17, 53)
                .await
                .expect("repeated cloned interior read should succeed");
            assert_eq!(r1.bytes.as_ref(), expected, "round {round} full read drifted");
            assert_eq!(
                r2.bytes.as_ref(),
                &expected[17..70],
                "round {round} cloned read drifted"
            );
        }
    }

    /// Shared [`ZarrByteStore`] and [`CogBlockStore`] forwarding conformance harness for
    /// [`PyByteStore`].
    async fn run_py_zarr_and_block_store_conformance(
        store: &PyByteStore,
        existing_uri: &str,
        missing_uri: &str,
        expected: &[u8],
        expect_native: bool,
    ) {
        let total = expected.len() as u64;

        // CogBlockStore metadata & missing-object forwarding
        assert_eq!(store.caches_opened_cogs(), expect_native);
        let missing_cog = store
            .open_cog(missing_uri, 1)
            .await
            .expect_err("open_cog(missing) must fail");
        assert!(
            is_not_found_error(&missing_cog),
            "expected NotFound/404 for open_cog(missing), got {missing_cog:?}"
        );

        // ZarrByteStore trait forwarding
        assert_eq!(store.zarr_is_local_fs(), expect_native);
        assert!(store.zarr_max_open_uris() > 0);
        if !expect_native {
            assert_eq!(store.zarr_remote_cache_ttl(), Duration::ZERO);
            assert_eq!(store.zarr_head_validator(existing_uri).await, None);
        }

        assert_eq!(
            store
                .zarr_fetch_size(existing_uri)
                .await
                .expect("zarr_fetch_size(existing)"),
            Some(total)
        );
        assert_eq!(
            store
                .zarr_fetch_size(missing_uri)
                .await
                .expect("zarr_fetch_size(missing)"),
            None
        );

        let z_range = store
            .zarr_fetch_range(existing_uri, 16, 80)
            .await
            .expect("zarr_fetch_range");
        assert_eq!(z_range.as_ref(), &expected[16..80]);

        let z_ranges = store
            .zarr_fetch_ranges(existing_uri, &[(100, 20), (0, 12), (10, 25)])
            .await
            .expect("zarr_fetch_ranges");
        assert_eq!(z_ranges.len(), 3);
        assert_eq!(z_ranges[0].as_ref(), &expected[100..120]);
        assert_eq!(z_ranges[1].as_ref(), &expected[0..12]);
        assert_eq!(z_ranges[2].as_ref(), &expected[10..35]);

        let z_suffix = store
            .zarr_fetch_suffix_with_size(existing_uri, 32)
            .await
            .expect("zarr_fetch_suffix_with_size")
            .expect("Some suffix");
        assert_eq!(z_suffix.0.as_ref(), &expected[expected.len() - 32..]);
        assert_eq!(z_suffix.1, total);

        let z_suffix_meta = store
            .zarr_fetch_suffix_with_meta(existing_uri, 32)
            .await
            .expect("zarr_fetch_suffix_with_meta")
            .expect("Some suffix meta");
        assert_eq!(z_suffix_meta.bytes.as_ref(), &expected[expected.len() - 32..]);
        assert_eq!(z_suffix_meta.total_size, Some(total));

        let validator = RemoteValidator::from_response(&z_suffix_meta)
            .expect("zarr_fetch_suffix_with_meta should return validator");
        let stale = RemoteValidator {
            etag: Some("\"stale-zarr-1021\"".to_string()),
            last_modified: None,
        };

        let z_range_meta = store
            .zarr_fetch_range_with_meta(existing_uri, 8, 40, Some(&validator))
            .await
            .expect("zarr_fetch_range_with_meta matching validator");
        assert_eq!(z_range_meta.bytes.as_ref(), &expected[8..40]);

        let z_range_stale = store
            .zarr_fetch_range_with_meta(existing_uri, 8, 40, Some(&stale))
            .await
            .expect_err("zarr_fetch_range_with_meta stale validator must fail");
        assert!(is_source_changed_error(&z_range_stale));

        let z_ranges_ok = store
            .zarr_fetch_ranges_validated(existing_uri, &[(0, 16), (48, 24)], Some(&validator))
            .await
            .expect("zarr_fetch_ranges_validated matching validator");
        assert_eq!(z_ranges_ok[0].as_ref(), &expected[0..16]);
        assert_eq!(z_ranges_ok[1].as_ref(), &expected[48..72]);

        let z_ranges_stale = store
            .zarr_fetch_ranges_validated(existing_uri, &[(0, 16), (48, 24)], Some(&stale))
            .await
            .expect_err("zarr_fetch_ranges_validated stale validator must fail");
        assert!(is_source_changed_error(&z_ranges_stale));
    }

    #[test]
    fn py_byte_store_memory_roundtrip() {
        let payload = Bytes::from_static(b"hello cogzilla-py zero-copy store");
        let store = PyByteStore::from_memory_bytes("memory://test.tif", payload.clone());
        block_on(async move {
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

    #[test]
    fn py_byte_store_memory_conformance() {
        let payload = sample_payload(4096);
        let existing = "memory://conformance-1021/object.bin";
        let missing = "memory://conformance-1021/missing.bin";

        // 1. Constructed via PyByteStore::from_memory_bytes
        let from_bytes = PyByteStore::from_memory_bytes(existing, Bytes::from(payload.clone()));
        assert!(from_bytes.as_native().is_none());

        // 2. Constructed directly from MemoryByteStore
        let mem = MemoryByteStore::new();
        mem.insert(existing, payload.clone());
        let expected_mem_id = mem.store_id();
        let from_mem = PyByteStore::Memory(mem);
        assert_eq!(from_mem.store_id(), expected_mem_id);
        assert_ne!(
            from_bytes.store_id(),
            from_mem.store_id(),
            "distinct PyByteStore::Memory instances must have distinct store_ids"
        );

        block_on(async move {
            run_py_bytestore_conformance(&from_bytes, existing, missing, &payload).await;
            run_py_zarr_and_block_store_conformance(&from_bytes, existing, missing, &payload, false)
                .await;

            run_py_bytestore_conformance(&from_mem, existing, missing, &payload).await;
            run_py_zarr_and_block_store_conformance(&from_mem, existing, missing, &payload, false)
                .await;
        });
    }

    #[test]
    fn py_byte_store_native_conformance() {
        let tmp = TempDir::new("bytestore_1021");
        let payload = sample_payload(4096);
        let existing_path = tmp.path().join("object.bin");
        let missing_path = tmp.path().join("missing.bin");
        std::fs::write(&existing_path, &payload).expect("write fixture file");

        let cog_store = Arc::new(CogStore::builder().cache_mb(4).raw_cache_mb(2).build());
        let other_cog_store = Arc::new(CogStore::builder().cache_mb(4).build());
        let store = PyByteStore::native(Arc::clone(&cog_store));
        let other = PyByteStore::native(other_cog_store);
        assert!(store.as_native().is_some());
        assert_eq!(store.store_id(), cog_store.store_id());
        assert_ne!(
            store.store_id(),
            other.store_id(),
            "distinct PyByteStore::Native instances must have distinct store_ids"
        );
        assert_eq!(store.zarr_remote_cache_ttl(), cog_store.remote_cache_ttl());

        let existing_str = existing_path.to_str().expect("utf8 path").to_string();
        let missing_str = missing_path.to_str().expect("utf8 path").to_string();
        let existing_uri = format!("file://{existing_str}");
        let missing_uri = format!("file://{missing_str}");

        block_on(async move {
            // Plain filesystem path
            run_py_bytestore_conformance(&store, &existing_str, &missing_str, &payload).await;
            run_py_zarr_and_block_store_conformance(
                &store,
                &existing_str,
                &missing_str,
                &payload,
                true,
            )
            .await;

            // file:// URI
            run_py_bytestore_conformance(&store, &existing_uri, &missing_uri, &payload).await;
            run_py_zarr_and_block_store_conformance(
                &store,
                &existing_uri,
                &missing_uri,
                &payload,
                true,
            )
            .await;
        });
    }

    #[test]
    fn py_byte_store_list_prefix_agrees_across_memory_and_native() {
        let tmp = TempDir::new("list_prefix_1021");
        let sub = tmp.path().join("refs").join("branch.main");
        std::fs::create_dir_all(&sub).expect("create prefix subdir");

        let names = ["0003.json", "0001.json", "0002.json"];
        let mem = MemoryByteStore::new();
        let mem_prefix = "memory://repo/refs/branch.main";
        for name in names {
            std::fs::write(sub.join(name), b"{}").expect("write prefix item");
            mem.insert(format!("{mem_prefix}/{name}"), b"{}".as_slice());
        }

        let py_mem = PyByteStore::Memory(mem);
        let py_native = PyByteStore::native(Arc::new(CogStore::builder().cache_mb(4).build()));
        let local_prefix = sub.to_str().expect("utf8 subdir").to_string();

        block_on(async move {
            let mem_all = py_mem
                .list_prefix(mem_prefix, 10)
                .await
                .expect("PyByteStore::Memory::list_prefix");
            let native_all = py_native
                .list_prefix(&local_prefix, 10)
                .await
                .expect("PyByteStore::Native::list_prefix");
            assert_eq!(mem_all, vec!["0001.json", "0002.json", "0003.json"]);
            assert_eq!(
                native_all, mem_all,
                "list_prefix must agree across PyByteStore::Memory and PyByteStore::Native"
            );

            let mem_capped = py_mem
                .list_prefix(mem_prefix, 2)
                .await
                .expect("PyByteStore::Memory::list_prefix capped");
            let native_capped = py_native
                .list_prefix(&local_prefix, 2)
                .await
                .expect("PyByteStore::Native::list_prefix capped");
            assert_eq!(mem_capped, vec!["0001.json", "0002.json"]);
            assert_eq!(native_capped, mem_capped);

            // ZarrByteStore::zarr_list_prefix forwarding agrees as well
            let z_mem = py_mem
                .zarr_list_prefix(mem_prefix, 2)
                .await
                .expect("zarr_list_prefix memory");
            let z_native = py_native
                .zarr_list_prefix(&local_prefix, 2)
                .await
                .expect("zarr_list_prefix native");
            assert_eq!(z_mem, Some(vec!["0001.json".to_string(), "0002.json".to_string()]));
            assert_eq!(z_native, z_mem);
        });
    }

    #[test]
    fn py_byte_store_memory_validator_detects_mutation() {
        let uri = "memory://conformance-1021/mutable.bin";
        let v1 = sample_payload(512);
        let v2: Vec<u8> = sample_payload(512).into_iter().map(|b| b ^ 0x5a).collect();

        let mem = MemoryByteStore::new();
        mem.insert(uri, v1.clone());
        let store = PyByteStore::Memory(mem.clone());

        block_on(async move {
            let resp1 = store.get_range(uri, 0, 64).await.expect("initial read");
            let val1 = RemoteValidator::from_response(&resp1).expect("v1 validator");

            // Mutate underlying entry -> ETag changes
            mem.insert(uri, v2.clone());

            let reqs = [
                TileByteReq {
                    slot: 0,
                    offset: 0,
                    len: 32,
                },
                TileByteReq {
                    slot: 1,
                    offset: 64,
                    len: 48,
                },
            ];
            let err_single = store
                .get_range_validated(uri, 0, 32, Some(&val1))
                .await
                .expect_err("stale validator must fail get_range_validated after mutation");
            assert!(is_source_changed_error(&err_single));

            let err_multi = store
                .get_ranges_validated(uri, &reqs, 2, Some(&val1))
                .await
                .expect_err("stale validator must fail get_ranges_validated after mutation");
            assert!(is_source_changed_error(&err_multi));

            // Re-pinning with the new validator succeeds with v2 bytes
            let resp2 = store.get_range(uri, 0, 32).await.expect("re-read v2");
            let val2 = RemoteValidator::from_response(&resp2).expect("v2 validator");
            assert_ne!(val1, val2);
            let ok_multi = store
                .get_ranges_validated(uri, &reqs, 2, Some(&val2))
                .await
                .expect("fresh validator must succeed");
            assert_eq!(ok_multi[0].as_ref(), &v2[0..32]);
            assert_eq!(ok_multi[1].as_ref(), &v2[64..112]);
        });
    }

    /// Build a minimal uncompressed single-band uint8 EPSG:4326 GeoTIFF covering `[0, 0, w, h]`.
    fn make_minimal_geotiff(width: u32, height: u32, fill: u8) -> Vec<u8> {
        let pixel_data = vec![fill; (width * height) as usize];
        let ifd_offset: u32 = 8;
        let scale_offset: u32 = 176;
        let tie_offset: u32 = 200;
        let geokey_offset: u32 = 248;
        let strip_offset: u32 = 272;

        let entries: [(u16, u16, u32, u32); 13] = [
            (256, 4, 1, width),
            (257, 4, 1, height),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, strip_offset),
            (277, 3, 1, 1),
            (278, 4, 1, height),
            (279, 4, 1, pixel_data.len() as u32),
            (339, 3, 1, 1),
            (33550, 12, 3, scale_offset),
            (33922, 12, 6, tie_offset),
            (34735, 3, 8, geokey_offset),
        ];

        let mut buf = Vec::with_capacity(strip_offset as usize + pixel_data.len());
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&ifd_offset.to_le_bytes());
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, typ, count, val) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&typ.to_le_bytes());
            buf.extend_from_slice(&count.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.resize(scale_offset as usize, 0);
        for v in [1.0f64, 1.0, 0.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for v in [0.0f64, 0.0, 0.0, 0.0, height as f64, 0.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for v in [1u16, 1, 0, 1, 2048, 0, 1, 4326] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.resize(strip_offset as usize, 0);
        buf.extend_from_slice(&pixel_data);
        buf
    }

    /// Regression test for #1996: `PyByteStore::Native::with_nodata` must forward to
    /// `CogStore::with_nodata` so the open local file handle and view memoization are preserved.
    ///
    /// Failure mode without the fix: opening local TIFF A, atomically replacing its path on disk
    /// with same-layout TIFF B, calling `with_nodata`, and reading a cold block would reopen the
    /// path on disk and read TIFF B's pixels using TIFF A's offsets.
    #[test]
    fn py_byte_store_native_with_nodata_preserves_open_file_handle_after_atomic_replace() {
        let tmp = TempDir::new("with_nodata_1996");
        let path_a = tmp.path().join("scene.tif");
        let path_b = tmp.path().join("scene_replacement.tif");

        let tif_a = make_minimal_geotiff(16, 16, 42);
        let tif_b = make_minimal_geotiff(16, 16, 99);
        assert_eq!(tif_a.len(), tif_b.len(), "TIFF A and B must share layout");
        std::fs::write(&path_a, &tif_a).expect("write TIFF A");
        std::fs::write(&path_b, &tif_b).expect("write TIFF B");

        let cog_store = Arc::new(CogStore::builder().cache_mb(4).raw_cache_mb(2).build());
        let store = PyByteStore::native(cog_store);
        let uri = path_a.to_str().expect("utf8 path").to_string();
        let cache = Arc::new(SingleflightBlockCache::new(1024 * 1024));
        let raw_cache = Arc::new(RawBlockCache::new(1024 * 1024));

        block_on(async move {
            // 1. Open TIFF A (header/IFD only; block 0 is still cold).
            let cog = store.open_cog(&uri, 1).await.expect("open TIFF A");

            // 2. Atomically replace `scene.tif` on disk with same-layout TIFF B (pixel value 99).
            std::fs::rename(&path_b, &path_a).expect("atomic rename B over A");

            // 3. Create a nodata view via `PyByteStore::with_nodata` and verify memoization.
            let view1 = store.with_nodata(&cog, Some(255.0));
            let view2 = store.with_nodata(&cog, Some(255.0));
            assert!(
                Arc::ptr_eq(&view1, &view2),
                "PyByteStore::Native::with_nodata must memoize views via CogStore::with_nodata"
            );
            assert_eq!(view1.index.nodata_f64, Some(255.0));

            // 4. Read the cold block through `view1`: must read TIFF A's bytes (42) from the
            //    preserved open handle, NOT TIFF B's bytes (99) from the replaced path.
            let blocks = store
                .get_blocks(&cache, &raw_cache, &view1, 0, &[Some(0)])
                .await
                .expect("read cold block from nodata view");
            let tile = blocks[0].as_ref().expect("block 0 present");
            let sample = tile.bands[0].data.sample(0).expect("pixel 0 present");
            assert!(sample.valid, "pixel 42 should be valid with nodata=255");
            assert_eq!(
                tile.bands[0].data.get_f64(0),
                42.0,
                "cold block read via nodata view must read TIFF A's preserved open handle (42), not replaced TIFF B (99)"
            );
        });
    }

    #[test]
    fn py_byte_store_memory_with_nodata_overrides_nodata() {
        let uri = "memory://with_nodata_1996/scene.tif";
        let tif = make_minimal_geotiff(16, 16, 42);
        let store = PyByteStore::from_memory_bytes(uri, Bytes::from(tif));
        let cache = Arc::new(SingleflightBlockCache::new(1024 * 1024));
        let raw_cache = Arc::new(RawBlockCache::new(1024 * 1024));

        block_on(async move {
            let cog = store.open_cog(uri, 1).await.expect("open memory TIFF");
            let view = store.with_nodata(&cog, Some(42.0));
            assert_eq!(view.index.nodata_f64, Some(42.0));

            let blocks = store
                .get_blocks(&cache, &raw_cache, &view, 0, &[Some(0)])
                .await
                .expect("read block from memory nodata view");
            let tile = blocks[0].as_ref().expect("block 0 present");
            let sample = tile.bands[0].data.sample(0).expect("pixel 0 present");
            assert!(
                !sample.valid,
                "pixel 42 must be marked invalid when nodata override is 42.0"
            );
        });
    }
}
