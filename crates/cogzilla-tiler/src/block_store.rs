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

/// Generic fallback helper for fetching COG blocks over any [`ByteStore`].
pub async fn generic_get_blocks<S: ByteStore, const APPLY_MASK: bool>(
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
pub async fn generic_sample_coarse_blocks<S: ByteStore>(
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
    let tile_coords =
        pick_strided_coords(ifd.tiles_across, ifd.tiles_down, max_tiles.clamp(1, 64));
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
    /// Returns `true` when this store maintains its own opened-COG cache with freshness /
    /// invalidation tracking (such as `cogzilla_io::CogStore`). When `true`,
    /// `TilerContext::open_cog` delegates directly to `self.open_cog` instead of caching
    /// handles in `TilerContext::cog_cache` (preventing stale handles across file
    /// replacements or `max_open_uris` eviction).
    fn caches_opened_cogs(&self) -> bool {
        false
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
        async move {
            let key = BlockKey {
                dataset_id: cog_id,
                ifd_idx: ifd_idx as u16,
                tile_idx,
            };
            if let Some(hit) = raw_cache.get(&key) {
                return Ok(hit);
            }
            let resp = store
                .get_range_validated(&uri, offset, u64::from(byte_len), validator.as_ref())
                .await?;
            raw_cache.put(key, resp.bytes.clone(), resp.bytes.len());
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
    fn try_open_native_source(&self, _uri: &str) -> Result<Option<cogzilla_io::CogSource>, IoError> {
        Ok(None)
    }

    /// Remote metadata/archive cache revalidation TTL (defaults to zero for generic stores).
    fn remote_cache_ttl(&self) -> std::time::Duration {
        std::time::Duration::ZERO
    }

    /// Maximum number of open archive/dataset handles retained in downstream caches.
    fn max_open_uris(&self) -> usize {
        1024
    }
}

impl<T: CogBlockStore> CogBlockStore for Arc<T> {
    fn caches_opened_cogs(&self) -> bool {
        (**self).caches_opened_cogs()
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

    fn remote_cache_ttl(&self) -> std::time::Duration {
        (**self).remote_cache_ttl()
    }

    fn max_open_uris(&self) -> usize {
        (**self).max_open_uris()
    }
}

impl CogBlockStore for MemoryByteStore {}

#[cfg(target_arch = "wasm32")]
impl CogBlockStore for cogzilla_io::FetchByteStore {}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl CogBlockStore for cogzilla_io::CogSource {}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl CogBlockStore for cogzilla_io::CogStore {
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

    fn remote_cache_ttl(&self) -> std::time::Duration {
        cogzilla_io::CogStore::remote_cache_ttl(self)
    }

    fn max_open_uris(&self) -> usize {
        cogzilla_io::CogStore::max_open_uris(self)
    }
}
