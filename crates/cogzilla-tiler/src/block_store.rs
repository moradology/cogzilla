//! Block-level storage seam (`CogBlockStore`) preserving `CogStore`'s tuned native fast paths
//! (sync mmap, coalescer, tier-2 disk cache, singleflight LRU) while supporting generic
//! `ByteStore` backends (`MemoryByteStore`, `FetchByteStore`, `CogSource`) on all targets.

use std::future::Future;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_codec::DecodedTile;
use cogzilla_io::{
    BlockKey, ByteStore, CoarseBlockSample, IoError, MaybeSend, MemoryByteStore, OpenedCog,
    RawBlockCache, SingleflightBlockCache, fetch_cog_blocks_with_store, open_cog_with_store,
    pick_strided_coords,
};
use cogzilla_tiff::PlanarConfig;

#[cfg(any(
    feature = "zarr",
    all(
        feature = "pmtiles",
        feature = "native-io",
        not(target_arch = "wasm32")
    )
))]
pub(crate) const DEFAULT_MAX_OPEN_URIS: usize = 1024;

/// Allocate a process-unique [`OpenedCog::id`] for generic [`CogBlockStore`] views and
/// standalone opens, from the same counter every other opener uses.
#[inline]
#[allow(dead_code)]
pub(crate) fn next_block_store_cog_id() -> u64 {
    cogzilla_io::internal::next_dataset_id()
}

/// Generic fallback helper for fetching COG blocks over any [`ByteStore`].
pub(crate) async fn generic_get_blocks<S: ByteStore, const APPLY_MASK: bool>(
    store: &S,
    cache: &Arc<SingleflightBlockCache>,
    raw_cache: &Arc<RawBlockCache>,
    cog: &OpenedCog,
    ifd_idx: usize,
    tile_indices: &[Option<u32>],
) -> Result<Vec<Option<Arc<DecodedTile>>>, IoError> {
    let mut present_slots = Vec::with_capacity(tile_indices.len());
    let mut present_indices = Vec::with_capacity(tile_indices.len());
    for (slot, idx_opt) in tile_indices.iter().enumerate() {
        if let Some(idx) = idx_opt {
            present_slots.push(slot);
            present_indices.push(*idx);
        }
    }
    if present_indices.is_empty() {
        return Ok(vec![None; tile_indices.len()]);
    }
    let fetched = fetch_cog_blocks_with_store::<S, APPLY_MASK>(
        store,
        cache,
        Some(raw_cache),
        cog,
        ifd_idx,
        &present_indices,
        16,
    )
    .await?;
    let mut out: Vec<Option<Arc<DecodedTile>>> = vec![None; tile_indices.len()];
    for (slot, tile) in present_slots.into_iter().zip(fetched) {
        out[slot] = tile;
    }
    Ok(out)
}

/// Generic fallback helper for sampling coarse overview blocks over any [`ByteStore`].
pub(crate) async fn generic_sample_coarse_blocks<S: ByteStore>(
    store: &S,
    cache: &Arc<SingleflightBlockCache>,
    raw_cache: &Arc<RawBlockCache>,
    cog: &OpenedCog,
    bands_1based: &[u16],
    max_tiles: usize,
    apply_mask: bool,
) -> Result<CoarseBlockSample, IoError> {
    let ifd_idx = cog.index.ifds.len().saturating_sub(1);
    let ifd = &cog.index.ifds[ifd_idx];
    let planar = matches!(ifd.planar_config, PlanarConfig::Planar);
    let tile_coords = pick_strided_coords(ifd.tiles_across, ifd.tiles_down, max_tiles.clamp(1, 64));
    if tile_coords.is_empty() || bands_1based.is_empty() {
        return Ok(CoarseBlockSample {
            ifd_idx,
            tile_coords: Vec::new(),
            planar,
            planes: Vec::new(),
            tiles: Vec::new(),
        });
    }
    let planes: Vec<u16> = if planar {
        let mut p: Vec<u16> = bands_1based
            .iter()
            .filter_map(|&b| {
                if b >= 1 && b <= ifd.samples_per_pixel {
                    Some(b - 1)
                } else {
                    None
                }
            })
            .collect();
        p.sort_unstable();
        p.dedup();
        p
    } else {
        vec![0]
    };
    let mut indices = Vec::with_capacity(planes.len() * tile_coords.len());
    for &plane in &planes {
        for &(tx, ty) in &tile_coords {
            indices.push(Some(ifd.tile_index(tx, ty, plane) as u32));
        }
    }
    let tiles = if apply_mask {
        generic_get_blocks::<S, true>(store, cache, raw_cache, cog, ifd_idx, &indices).await?
    } else {
        generic_get_blocks::<S, false>(store, cache, raw_cache, cog, ifd_idx, &indices).await?
    };
    Ok(CoarseBlockSample {
        ifd_idx,
        tile_coords,
        planar,
        planes,
        tiles,
    })
}

/// Block-level COG storage seam extending [`ByteStore`].
///
/// Generic stores (`MemoryByteStore`, `FetchByteStore`, `CogSource`) use the default
/// `ByteStore`-based implementations; `cogzilla_io::CogStore` overrides every method to
/// hit its tuned native sync-mmap, coalescer, tier-2 disk cache, and singleflight LRU paths
/// with 0% latency regression.
pub trait CogBlockStore: ByteStore {
    /// Block caches used by a new context. Native stores reuse their configured pair.
    fn block_caches(&self, total: usize) -> (Arc<SingleflightBlockCache>, Arc<RawBlockCache>) {
        SingleflightBlockCache::linked_pair(total)
    }

    /// Authoritative store-owned block caches when the store ignores external cache parameters
    /// (such as native `CogStore`). `TilerContext::with_caches_and_gpu` resolves these so
    /// `stats()` / `clear()` and block reads always share one cache pair (#3358).
    fn native_caches(&self) -> Option<(Arc<SingleflightBlockCache>, Arc<RawBlockCache>)> {
        None
    }

    /// Authoritative store-owned native execution resources `(heavy_lane_sem, working_mem,
    /// working_mem_configured)` so generic [`crate::TilerContext`] construction inherits native
    /// `CogStore` concurrency and memory budgets without a `CogStore`-typed constructor (#3404).
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    fn native_execution_resources(
        &self,
    ) -> Option<(
        Arc<tokio::sync::Semaphore>,
        Arc<cogzilla_rt::WorkingMemoryBudget>,
        bool,
    )> {
        None
    }

    /// Returns `true` when this store maintains its own opened-COG cache with freshness /
    /// invalidation tracking (such as `cogzilla_io::CogStore`). When `true`,
    /// `TilerContext::open_cog` delegates directly to `self.open_cog` instead of caching
    /// handles in `TilerContext::cog_cache` (preventing stale handles across file
    /// replacements or `max_open_uris` eviction).
    fn caches_opened_cogs(&self) -> bool {
        false
    }

    /// Check whether a handle retained by the context can still serve this request.
    fn cached_cog_is_current(
        &self,
        _cog: &OpenedCog,
    ) -> impl Future<Output = Result<bool, IoError>> + MaybeSend {
        std::future::ready(Ok(true))
    }

    /// Reopen a source after its stale handle was evicted.
    fn reopen_stale_cog(
        &self,
        uri: &str,
        id: u64,
    ) -> impl Future<Output = Result<Arc<OpenedCog>, IoError>> + MaybeSend {
        self.open_cog(uri, id)
    }

    fn open_cog(
        &self,
        uri: &str,
        id: u64,
    ) -> impl Future<Output = Result<Arc<OpenedCog>, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move { Ok(Arc::new(open_cog_with_store(&store, &uri_owned, id).await?)) }
    }

    fn get_blocks(
        &self,
        cache: &Arc<SingleflightBlockCache>,
        raw_cache: &Arc<RawBlockCache>,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> impl Future<Output = Result<Vec<Option<Arc<DecodedTile>>>, IoError>> + MaybeSend {
        generic_get_blocks::<Self, true>(self, cache, raw_cache, cog, ifd_idx, tile_indices)
    }

    fn get_blocks_unmasked(
        &self,
        cache: &Arc<SingleflightBlockCache>,
        raw_cache: &Arc<RawBlockCache>,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> impl Future<Output = Result<Vec<Option<Arc<DecodedTile>>>, IoError>> + MaybeSend {
        generic_get_blocks::<Self, false>(self, cache, raw_cache, cog, ifd_idx, tile_indices)
    }

    fn try_get_blocks_sync(
        &self,
        _cache: &Arc<SingleflightBlockCache>,
        _cog: &OpenedCog,
        _ifd_idx: usize,
        _tile_indices: &[Option<u32>],
    ) -> Result<Option<Vec<Option<Arc<DecodedTile>>>>, IoError> {
        Ok(None)
    }

    fn get_raw_block(
        &self,
        raw_cache: &Arc<RawBlockCache>,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_idx: u32,
        offset: u64,
        byte_len: u32,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        let store = self.clone();
        let raw_cache = Arc::clone(raw_cache);
        let uri = cog.uri.clone();
        let validator = cog.validator.clone();
        let cog_id = cog.id;
        let decoded_block_bytes = cog
            .index
            .ifds
            .get(ifd_idx)
            .map(|ifd| {
                let bands = match ifd.planar_config {
                    PlanarConfig::Chunky => ifd.samples_per_pixel.max(1) as usize,
                    PlanarConfig::Planar => 1,
                };
                (ifd.tile_width as usize)
                    .saturating_mul(ifd.tile_height as usize)
                    .saturating_mul(bands)
                    .saturating_mul(ifd.sample_type.bytes_per_sample().max(1))
            })
            .unwrap_or(0);
        async move {
            let key = BlockKey {
                dataset_id: cog_id,
                ifd_idx,
                tile_idx,
            };
            if let Some(hit) = raw_cache.get(&key) {
                return Ok(hit);
            }
            let raw_epoch = raw_cache.epoch();
            let resp = store
                .get_range_validated(&uri, offset, u64::from(byte_len), validator.as_ref())
                .await?;
            raw_cache.put_if_epoch(
                raw_epoch,
                key,
                resp.bytes.clone(),
                decoded_block_bytes.max(resp.bytes.len()),
            );
            Ok(resp.bytes)
        }
    }

    fn sample_coarse_blocks(
        &self,
        cache: &Arc<SingleflightBlockCache>,
        raw_cache: &Arc<RawBlockCache>,
        cog: &OpenedCog,
        bands_1based: &[u16],
        max_tiles: usize,
        apply_mask: bool,
    ) -> impl Future<Output = Result<CoarseBlockSample, IoError>> + MaybeSend {
        generic_sample_coarse_blocks(
            self,
            cache,
            raw_cache,
            cog,
            bands_1based,
            max_tiles,
            apply_mask,
        )
    }

    /// Optional native [`cogzilla_io::CogSource`] fast-path opener for backends such as
    /// `CogStore` (preserving local mmap slices and HTTP ETag revalidation in PMTiles).
    /// Generic [`ByteStore`] implementations return `Ok(None)` and use `ByteStore::get_range_validated`.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    fn try_open_native_source(
        &self,
        _uri: &str,
    ) -> Result<Option<cogzilla_io::CogSource>, IoError> {
        Ok(None)
    }

    /// Return a view of `cog` with `nodata` replacing its own `GDAL_NODATA` (or `cog` itself
    /// when `nodata` is `None` or matches the file's nodata).
    fn with_nodata(&self, cog: &Arc<OpenedCog>, nodata: Option<f64>) -> Arc<OpenedCog> {
        let Some(nd) = nodata else {
            return Arc::clone(cog);
        };
        cog.nodata_view(nd, None, None)
            .map(Arc::new)
            .unwrap_or_else(|| Arc::clone(cog))
    }

    /// Return a view of `cog` with an external RPC00B sensor model attached.
    fn with_rpc(&self, cog: &Arc<OpenedCog>, rpc: cogzilla_tiff::RpcCoeffs) -> Arc<OpenedCog> {
        cog.rpc_view(rpc)
            .map(Arc::new)
            .unwrap_or_else(|| Arc::clone(cog))
    }

    /// Freshen cached validators for `uris` when backed by a store with freshness tracking.
    fn ensure_uris_fresh(
        &self,
        _uris: &[String],
    ) -> impl Future<Output = Result<cogzilla_io::UriFreshness, IoError>> + MaybeSend {
        async { Ok(cogzilla_io::UriFreshness::Fresh) }
    }

    /// Perform an HTTP `POST` with a JSON request body and a hard response byte cap.
    fn post_json_capped(
        &self,
        url: &str,
        _body: &str,
        _max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        let url_owned = url.to_string();
        async move {
            Err(IoError::Unsupported(format!(
                "HTTP POST JSON is not supported by this store ({url_owned})"
            )))
        }
    }

    /// Run a heavy synchronous CPU task on the store's blocking pool when available,
    /// falling back to inline execution on generic / wasm stores.
    fn run_heavy_cpu<F, R>(&self, f: F) -> impl Future<Output = Result<R, IoError>> + MaybeSend
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        async move { Ok(f()) }
    }
}

impl<T: CogBlockStore> CogBlockStore for Arc<T> {
    fn block_caches(&self, total: usize) -> (Arc<SingleflightBlockCache>, Arc<RawBlockCache>) {
        (**self).block_caches(total)
    }

    fn native_caches(&self) -> Option<(Arc<SingleflightBlockCache>, Arc<RawBlockCache>)> {
        (**self).native_caches()
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    fn native_execution_resources(
        &self,
    ) -> Option<(
        Arc<tokio::sync::Semaphore>,
        Arc<cogzilla_rt::WorkingMemoryBudget>,
        bool,
    )> {
        (**self).native_execution_resources()
    }

    fn caches_opened_cogs(&self) -> bool {
        (**self).caches_opened_cogs()
    }

    fn cached_cog_is_current(
        &self,
        cog: &OpenedCog,
    ) -> impl Future<Output = Result<bool, IoError>> + MaybeSend {
        (**self).cached_cog_is_current(cog)
    }

    /// Reopen a source after its stale handle was evicted.
    fn reopen_stale_cog(
        &self,
        uri: &str,
        id: u64,
    ) -> impl Future<Output = Result<Arc<OpenedCog>, IoError>> + MaybeSend {
        (**self).reopen_stale_cog(uri, id)
    }

    fn open_cog(
        &self,
        uri: &str,
        id: u64,
    ) -> impl Future<Output = Result<Arc<OpenedCog>, IoError>> + MaybeSend {
        (**self).open_cog(uri, id)
    }

    fn get_blocks(
        &self,
        cache: &Arc<SingleflightBlockCache>,
        raw_cache: &Arc<RawBlockCache>,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> impl Future<Output = Result<Vec<Option<Arc<DecodedTile>>>, IoError>> + MaybeSend {
        (**self).get_blocks(cache, raw_cache, cog, ifd_idx, tile_indices)
    }

    fn get_blocks_unmasked(
        &self,
        cache: &Arc<SingleflightBlockCache>,
        raw_cache: &Arc<RawBlockCache>,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> impl Future<Output = Result<Vec<Option<Arc<DecodedTile>>>, IoError>> + MaybeSend {
        (**self).get_blocks_unmasked(cache, raw_cache, cog, ifd_idx, tile_indices)
    }

    fn try_get_blocks_sync(
        &self,
        cache: &Arc<SingleflightBlockCache>,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<Option<Vec<Option<Arc<DecodedTile>>>>, IoError> {
        (**self).try_get_blocks_sync(cache, cog, ifd_idx, tile_indices)
    }

    fn get_raw_block(
        &self,
        raw_cache: &Arc<RawBlockCache>,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_idx: u32,
        offset: u64,
        byte_len: u32,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        (**self).get_raw_block(raw_cache, cog, ifd_idx, tile_idx, offset, byte_len)
    }

    fn sample_coarse_blocks(
        &self,
        cache: &Arc<SingleflightBlockCache>,
        raw_cache: &Arc<RawBlockCache>,
        cog: &OpenedCog,
        bands_1based: &[u16],
        max_tiles: usize,
        apply_mask: bool,
    ) -> impl Future<Output = Result<CoarseBlockSample, IoError>> + MaybeSend {
        (**self).sample_coarse_blocks(cache, raw_cache, cog, bands_1based, max_tiles, apply_mask)
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    fn try_open_native_source(&self, uri: &str) -> Result<Option<cogzilla_io::CogSource>, IoError> {
        (**self).try_open_native_source(uri)
    }

    fn with_nodata(&self, cog: &Arc<OpenedCog>, nodata: Option<f64>) -> Arc<OpenedCog> {
        (**self).with_nodata(cog, nodata)
    }

    fn with_rpc(&self, cog: &Arc<OpenedCog>, rpc: cogzilla_tiff::RpcCoeffs) -> Arc<OpenedCog> {
        (**self).with_rpc(cog, rpc)
    }

    fn ensure_uris_fresh(
        &self,
        uris: &[String],
    ) -> impl Future<Output = Result<cogzilla_io::UriFreshness, IoError>> + MaybeSend {
        (**self).ensure_uris_fresh(uris)
    }

    fn post_json_capped(
        &self,
        url: &str,
        body: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        (**self).post_json_capped(url, body, max_bytes)
    }

    fn run_heavy_cpu<F, R>(&self, f: F) -> impl Future<Output = Result<R, IoError>> + MaybeSend
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        (**self).run_heavy_cpu(f)
    }
}

/// Zero-cost adapter that lets any bare custom [`ByteStore`] (without implementing
/// [`CogBlockStore`] or wrapping in middleware) plug directly into [`crate::TilerContext`] and
/// [`crate::CogReader`].
#[derive(Debug, Clone)]
pub struct ByteStoreBlockAdapter<S>(pub S);

impl<S> ByteStoreBlockAdapter<S> {
    /// Wrap a custom [`ByteStore`] so it implements [`CogBlockStore`].
    #[inline]
    pub fn new(store: S) -> Self {
        Self(store)
    }

    /// Borrow the wrapped inner store.
    #[inline]
    pub fn inner(&self) -> &S {
        &self.0
    }

    /// Unwrap and return the inner store.
    #[inline]
    pub fn into_inner(self) -> S {
        self.0
    }
}

impl<S: ByteStore> ByteStore for ByteStoreBlockAdapter<S> {
    fn decode_working_memory(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
        self.0.decode_working_memory()
    }

    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<cogzilla_io::RangeResponse, IoError>> + MaybeSend {
        self.0.get_range(uri, offset, len)
    }

    fn get_byte_range(
        &self,
        uri: &str,
        range: cogzilla_io::ByteRange,
    ) -> impl Future<Output = Result<cogzilla_io::RangeResponse, IoError>> + MaybeSend {
        self.0.get_byte_range(uri, range)
    }

    fn get_range_validated(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
        validator: Option<&cogzilla_io::RemoteValidator>,
    ) -> impl Future<Output = Result<cogzilla_io::RangeResponse, IoError>> + MaybeSend {
        self.0.get_range_validated(uri, offset, len, validator)
    }

    fn get_byte_range_validated(
        &self,
        uri: &str,
        range: cogzilla_io::ByteRange,
        validator: Option<&cogzilla_io::RemoteValidator>,
    ) -> impl Future<Output = Result<cogzilla_io::RangeResponse, IoError>> + MaybeSend {
        self.0.get_byte_range_validated(uri, range, validator)
    }

    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl Future<Output = Result<Option<cogzilla_io::RangeResponse>, IoError>> + MaybeSend {
        self.0.get_suffix(uri, suffix_len)
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        self.0.get_size(uri)
    }

    fn get_ranges(
        &self,
        uri: &str,
        reqs: &[cogzilla_io::TileByteReq],
        max_concurrency: usize,
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        self.0.get_ranges(uri, reqs, max_concurrency)
    }

    fn get_ranges_validated(
        &self,
        uri: &str,
        reqs: &[cogzilla_io::TileByteReq],
        max_concurrency: usize,
        validator: Option<&cogzilla_io::RemoteValidator>,
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        self.0
            .get_ranges_validated(uri, reqs, max_concurrency, validator)
    }

    fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        self.0.get_bytes_capped(uri, max_bytes)
    }

    fn list_prefix(
        &self,
        uri_prefix: &str,
        max_keys: usize,
    ) -> impl Future<Output = Result<Vec<String>, IoError>> + MaybeSend {
        self.0.list_prefix(uri_prefix, max_keys)
    }

    fn head_validator(&self, uri: &str) -> impl Future<Output = Option<String>> + MaybeSend {
        self.0.head_validator(uri)
    }

    fn head_validator_probe(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<cogzilla_io::HeadProbe, IoError>> + MaybeSend {
        self.0.head_validator_probe(uri)
    }

    fn provider_mount_id(&self, uri: &str) -> Option<u64> {
        self.0.provider_mount_id(uri)
    }

    fn get_object_conditional(
        &self,
        uri: &str,
        max_bytes: usize,
        validator: Option<&cogzilla_io::RemoteValidator>,
    ) -> impl Future<Output = Result<cogzilla_io::ConditionalBytes, IoError>> + MaybeSend {
        self.0.get_object_conditional(uri, max_bytes, validator)
    }

    fn is_unchanged(
        &self,
        uri: &str,
        validator: &cogzilla_io::RemoteValidator,
    ) -> impl Future<Output = bool> + MaybeSend {
        self.0.is_unchanged(uri, validator)
    }

    fn remote_cache_ttl(&self) -> std::time::Duration {
        self.0.remote_cache_ttl()
    }

    fn max_open_uris(&self) -> usize {
        self.0.max_open_uris()
    }

    fn is_local_fs(&self) -> bool {
        self.0.is_local_fs()
    }

    fn handles_custom_uri(&self, uri: &str) -> bool {
        self.0.handles_custom_uri(uri)
    }

    fn invalidate_source(&self, uri: &str) {
        self.0.invalidate_source(uri);
    }

    fn invalidate_all_sources(&self) {
        self.0.invalidate_all_sources();
    }

    fn store_id(&self) -> u64 {
        self.0.store_id()
    }
}

impl<S: ByteStore> CogBlockStore for ByteStoreBlockAdapter<S> {}

impl CogBlockStore for MemoryByteStore {}

impl<S: ByteStore> CogBlockStore for cogzilla_io::AllowlistStore<S> {}
impl<S: ByteStore> CogBlockStore for cogzilla_io::CachedStore<S> {}
impl<S: ByteStore> CogBlockStore for cogzilla_io::CoalescedStore<S> {}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl<S: ByteStore> CogBlockStore for cogzilla_io::LimitedStore<S> {}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl<S: ByteStore> CogBlockStore for cogzilla_io::DiskCachedStore<S> {}

#[cfg(target_arch = "wasm32")]
impl CogBlockStore for cogzilla_io::FetchByteStore {}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl CogBlockStore for cogzilla_io::CogSource {}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl CogBlockStore for cogzilla_io::CogStore {
    fn block_caches(&self, _total: usize) -> (Arc<SingleflightBlockCache>, Arc<RawBlockCache>) {
        (Arc::clone(&self.cache), Arc::clone(&self.raw_cache))
    }

    fn native_caches(&self) -> Option<(Arc<SingleflightBlockCache>, Arc<RawBlockCache>)> {
        Some((Arc::clone(&self.cache), Arc::clone(&self.raw_cache)))
    }

    fn native_execution_resources(
        &self,
    ) -> Option<(
        Arc<tokio::sync::Semaphore>,
        Arc<cogzilla_rt::WorkingMemoryBudget>,
        bool,
    )> {
        let configured = cogzilla_io::ByteStore::decode_working_memory(self).is_some();
        Some((
            Arc::clone(&self.heavy_cpu_sem),
            Arc::clone(&self.working_mem),
            configured,
        ))
    }

    fn caches_opened_cogs(&self) -> bool {
        true
    }

    fn open_cog(
        &self,
        uri: &str,
        _id: u64,
    ) -> impl Future<Output = Result<Arc<OpenedCog>, IoError>> + MaybeSend {
        self.open_uri(uri)
    }

    fn get_blocks(
        &self,
        _cache: &Arc<SingleflightBlockCache>,
        _raw_cache: &Arc<RawBlockCache>,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> impl Future<Output = Result<Vec<Option<Arc<DecodedTile>>>, IoError>> + MaybeSend {
        cogzilla_io::CogStore::get_blocks(self, cog, ifd_idx, tile_indices)
    }

    fn get_blocks_unmasked(
        &self,
        _cache: &Arc<SingleflightBlockCache>,
        _raw_cache: &Arc<RawBlockCache>,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> impl Future<Output = Result<Vec<Option<Arc<DecodedTile>>>, IoError>> + MaybeSend {
        cogzilla_io::CogStore::get_blocks_unmasked(self, cog, ifd_idx, tile_indices)
    }

    fn try_get_blocks_sync(
        &self,
        _cache: &Arc<SingleflightBlockCache>,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<Option<Vec<Option<Arc<DecodedTile>>>>, IoError> {
        cogzilla_io::CogStore::try_get_blocks_sync(self, cog, ifd_idx, tile_indices)
    }

    fn get_raw_block(
        &self,
        _raw_cache: &Arc<RawBlockCache>,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_idx: u32,
        offset: u64,
        byte_len: u32,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        cogzilla_io::CogStore::get_raw_block(self, cog, ifd_idx, tile_idx, offset, byte_len)
    }

    fn sample_coarse_blocks(
        &self,
        _cache: &Arc<SingleflightBlockCache>,
        _raw_cache: &Arc<RawBlockCache>,
        cog: &OpenedCog,
        bands_1based: &[u16],
        max_tiles: usize,
        apply_mask: bool,
    ) -> impl Future<Output = Result<CoarseBlockSample, IoError>> + MaybeSend {
        cogzilla_io::CogStore::sample_coarse_blocks(self, cog, bands_1based, max_tiles, apply_mask)
    }

    fn try_open_native_source(&self, uri: &str) -> Result<Option<cogzilla_io::CogSource>, IoError> {
        self.open_source(uri).map(Some)
    }

    fn with_nodata(&self, cog: &Arc<OpenedCog>, nodata: Option<f64>) -> Arc<OpenedCog> {
        cogzilla_io::CogStore::with_nodata(self, cog, nodata)
    }

    fn with_rpc(&self, cog: &Arc<OpenedCog>, rpc: cogzilla_tiff::RpcCoeffs) -> Arc<OpenedCog> {
        cogzilla_io::CogStore::with_rpc(self, cog, rpc)
    }

    fn ensure_uris_fresh(
        &self,
        uris: &[String],
    ) -> impl Future<Output = Result<cogzilla_io::UriFreshness, IoError>> + MaybeSend {
        cogzilla_io::CogStore::ensure_uris_fresh(self, uris)
    }

    fn post_json_capped(
        &self,
        url: &str,
        body: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        let client = self.client.clone();
        let url_owned = url.to_string();
        let body_owned = body.to_string();
        async move {
            let resp = client
                .post(&url_owned)
                .header("content-type", "application/json")
                .body(body_owned)
                .send()
                .await
                .map_err(|e| {
                    // A URL the client cannot even send is bad input, not an upstream fault.
                    if e.is_builder() {
                        IoError::InvalidUri(cogzilla_io::redact_http_url(&url_owned))
                    } else {
                        cogzilla_io::internal::io_error_from_reqwest(e)
                    }
                })?;
            if !resp.status().is_success() {
                return Err(IoError::HttpStatus {
                    status: resp.status().as_u16(),
                    url: cogzilla_io::redact_http_url(&url_owned),
                });
            }
            cogzilla_io::internal::read_response_capped(resp, max_bytes).await
        }
    }

    fn run_heavy_cpu<F, R>(&self, f: F) -> impl Future<Output = Result<R, IoError>> + MaybeSend
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        cogzilla_io::CogStore::run_heavy_cpu(self, f)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
