//! Block-level storage seam (`CogBlockStore`) preserving `CogStore`'s tuned native fast paths
//! (sync mmap, coalescer, tier-2 disk cache, singleflight LRU) while supporting generic
//! `ByteStore` backends (`MemoryByteStore`, `FetchByteStore`, `CogSource`) on all targets.

use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_codec::DecodedTile;
use cogzilla_io::{
    BlockKey, ByteStore, CoarseBlockSample, IoError, MaybeSend, MemoryByteStore, OpenedCog,
    RawBlockCache, SingleflightBlockCache, fetch_cog_blocks_with_store, open_cog_with_store,
    pick_strided_coords,
};
use cogzilla_tiff::PlanarConfig;

static NEXT_BLOCK_STORE_COG_ID: AtomicU64 = AtomicU64::new(1u64 << 61);

/// Allocate a process-unique synthetic [`OpenedCog::id`] for generic [`CogBlockStore`]
/// views and standalone opens (disjoint from `TilerContext::next_cog_id`).
#[inline]
pub(crate) fn next_block_store_cog_id() -> u64 {
    NEXT_BLOCK_STORE_COG_ID.fetch_add(1, Ordering::Relaxed)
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

    /// Return a view of `cog` with `nodata` replacing its own `GDAL_NODATA` (or `cog` itself
    /// when `nodata` is `None` or matches the file's nodata).
    fn with_nodata(&self, cog: &Arc<OpenedCog>, nodata: Option<f64>) -> Arc<OpenedCog> {
        let Some(nd) = nodata else {
            return Arc::clone(cog);
        };
        let nd_i64 = cogzilla_raster::exact_i64_from_f64(nd);
        let nd_u64 = cogzilla_raster::exact_u64_from_f64(nd);
        let same = match cog.index.nodata_f64.or(cog.index.nodata.map(f64::from)) {
            Some(own) => {
                (own == nd || (own.is_nan() && nd.is_nan()))
                    && cog.index.nodata_i64 == nd_i64
                    && cog.index.nodata_u64 == nd_u64
            }
            None => nd.is_nan(),
        };
        if same {
            return Arc::clone(cog);
        }
        let fill = cog
            .index
            .nodata_f64
            .or(cog.index.nodata.map(f64::from))
            .unwrap_or(0.0);
        let masked = cog.index.ifds.iter().any(|ifd| {
            ifd.mask_ifd.is_some()
                || cogzilla_codec::alpha_channel_index(
                    ifd.samples_per_pixel as usize,
                    &ifd.extra_samples,
                )
                .is_some()
        });
        let sparse_fill = (!fill.is_nan() && fill != nd && !masked).then_some(fill);
        let mut index = (*cog.index).clone();
        index.nodata = Some(nd as f32);
        index.nodata_f64 = Some(nd);
        index.nodata_i64 = nd_i64;
        index.nodata_u64 = nd_u64;
        let mut view = OpenedCog::from_index(next_block_store_cog_id(), cog.uri.clone(), index)
            .with_validator(cog.validator.clone());
        view.source_id = cog.source_id;
        view.sparse_fill = sparse_fill;
        Arc::new(view)
    }

    /// Return a view of `cog` with an external RPC00B sensor model attached.
    fn with_rpc(
        &self,
        cog: &Arc<OpenedCog>,
        rpc: cogzilla_tiff::RpcCoeffs,
    ) -> Arc<OpenedCog> {
        if !cogzilla_tiff::rpc::rpc_is_valid(&rpc) {
            return Arc::clone(cog);
        }
        if cog.index.rpc.as_deref() == Some(&rpc) {
            return Arc::clone(cog);
        }
        let mut index = (*cog.index).clone();
        index.attach_rpc(rpc);
        let mut view = OpenedCog::from_index(next_block_store_cog_id(), cog.uri.clone(), index)
            .with_validator(cog.validator.clone());
        view.source_id = cog.source_id;
        view.sparse_fill = cog.sparse_fill;
        Arc::new(view)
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

    fn with_nodata(&self, cog: &Arc<OpenedCog>, nodata: Option<f64>) -> Arc<OpenedCog> {
        (**self).with_nodata(cog, nodata)
    }

    fn with_rpc(
        &self,
        cog: &Arc<OpenedCog>,
        rpc: cogzilla_tiff::RpcCoeffs,
    ) -> Arc<OpenedCog> {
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

    fn with_nodata(&self, cog: &Arc<OpenedCog>, nodata: Option<f64>) -> Arc<OpenedCog> {
        cogzilla_io::CogStore::with_nodata(self, cog, nodata)
    }

    fn with_rpc(
        &self,
        cog: &Arc<OpenedCog>,
        rpc: cogzilla_tiff::RpcCoeffs,
    ) -> Arc<OpenedCog> {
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
                .map_err(cogzilla_io::io_error_from_reqwest)?;
            if !resp.status().is_success() {
                return Err(IoError::HttpStatus {
                    status: resp.status().as_u16(),
                    url: url_owned,
                });
            }
            cogzilla_io::read_response_capped(resp, max_bytes).await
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
mod tests {
    use super::*;
    use cogzilla_tiff::geotiff::{
        GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, GeoTiffWriteOptions,
        write_geotiff_with_options,
    };

    #[allow(clippy::too_many_arguments)]
    fn make_u8_cog(
        width: u32,
        height: u32,
        bands: u16,
        layout: GeoTiffLayout,
        extra_samples: &[u16],
        nodata: Option<&str>,
        tile_size: Option<u32>,
        pixels: &[u8],
    ) -> Bytes {
        let spec = GeoTiffSpec {
            width,
            height,
            bands,
            sample: GeoTiffSample::U8,
            sample_format_tag: false,
            layout,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples,
            nodata,
            bbox: [0.0, 0.0, 10.0, 10.0],
            epsg: 4326,
        };
        let opts = GeoTiffWriteOptions {
            tile_size,
            ..GeoTiffWriteOptions::default()
        };
        write_geotiff_with_options(&spec, opts, |buf| buf.extend_from_slice(pixels))
    }

    fn valid_rpc() -> cogzilla_tiff::RpcCoeffs {
        let mut line_num_coeff = [0.0; 20];
        let mut line_den_coeff = [0.0; 20];
        let mut samp_num_coeff = [0.0; 20];
        let mut samp_den_coeff = [0.0; 20];
        line_den_coeff[0] = 1.0;
        samp_den_coeff[0] = 1.0;
        line_num_coeff[2] = -1.0; // lat -> -line
        samp_num_coeff[1] = 1.0; // lon -> +samp
        cogzilla_tiff::RpcCoeffs {
            err_bias: 0.0,
            err_rand: 0.0,
            line_off: 16.0,
            samp_off: 16.0,
            lat_off: 5.0,
            long_off: 5.0,
            height_off: 100.0,
            line_scale: 16.0,
            samp_scale: 16.0,
            lat_scale: 5.0,
            long_scale: 5.0,
            height_scale: 500.0,
            line_num_coeff,
            line_den_coeff,
            samp_num_coeff,
            samp_den_coeff,
            pixel_is_area: true,
        }
    }

    #[test]
    fn next_block_store_cog_id_is_monotonic_and_in_high_range() {
        let a = next_block_store_cog_id();
        let b = next_block_store_cog_id();
        let c = next_block_store_cog_id();
        assert!(a >= (1u64 << 61));
        assert!(b > a);
        assert!(c > b);
    }

    #[tokio::test]
    async fn memory_store_defaults_and_arc_forwarding() {
        let store = MemoryByteStore::new();
        let arc_store = Arc::new(store.clone());

        assert!(!store.caches_opened_cogs());
        assert!(!arc_store.caches_opened_cogs());
        assert_eq!(store.remote_cache_ttl(), std::time::Duration::ZERO);
        assert_eq!(arc_store.remote_cache_ttl(), std::time::Duration::ZERO);
        assert_eq!(store.max_open_uris(), 1024);
        assert_eq!(arc_store.max_open_uris(), 1024);

        #[cfg(feature = "native-io")]
        {
            assert!(store.try_open_native_source("mem://any.tif").unwrap().is_none());
            assert!(arc_store.try_open_native_source("mem://any.tif").unwrap().is_none());
        }

        store.ensure_uris_fresh(&["mem://a.tif".into()]).await.unwrap();
        arc_store.ensure_uris_fresh(&["mem://a.tif".into()]).await.unwrap();

        let err = store
            .post_json_capped("https://example.invalid/search", "{}", 1024)
            .await
            .unwrap_err();
        assert!(matches!(err, IoError::Unsupported(_)));
        let err_arc = arc_store
            .post_json_capped("https://example.invalid/search", "{}", 1024)
            .await
            .unwrap_err();
        assert!(matches!(err_arc, IoError::Unsupported(_)));

        assert_eq!(store.run_heavy_cpu(|| 21 * 2).await.unwrap(), 42);
        assert_eq!(arc_store.run_heavy_cpu(|| "ok").await.unwrap(), "ok");
    }

    #[tokio::test]
    async fn get_blocks_preserves_none_slots_and_get_raw_block_caches_hits() {
        let store = MemoryByteStore::new();
        let pixels: Vec<u8> = (0u8..=255).cycle().take(32 * 32).collect();
        let tif = make_u8_cog(
            32,
            32,
            1,
            GeoTiffLayout::Chunky,
            &[],
            None,
            Some(16),
            &pixels,
        );
        store.insert("mem://tiled.tif", tif);

        let cache = Arc::new(SingleflightBlockCache::new(1024 * 1024));
        let raw_cache = Arc::new(RawBlockCache::new(1024 * 1024));
        let cog = store.open_cog("mem://tiled.tif", 100).await.unwrap();

        // Sync fast path returns Ok(None) on generic MemoryByteStore.
        assert!(
            store
                .try_get_blocks_sync(&cache, &cog, 0, &[Some(0)])
                .unwrap()
                .is_none()
        );

        // All-None indices short-circuit cleanly without fetching.
        let empty = store
            .get_blocks(&cache, &raw_cache, &cog, 0, &[None, None])
            .await
            .unwrap();
        assert_eq!(empty.len(), 2);
        assert!(empty.iter().all(|t| t.is_none()));

        // Mixed Some/None indices preserve exact slot positions.
        let mixed = store
            .get_blocks(&cache, &raw_cache, &cog, 0, &[None, Some(0), None, Some(3)])
            .await
            .unwrap();
        assert_eq!(mixed.len(), 4);
        assert!(mixed[0].is_none());
        assert!(mixed[1].is_some());
        assert!(mixed[2].is_none());
        assert!(mixed[3].is_some());

        // Raw block fetch reads exact tile bytes on miss and serves pre-cached hits without I/O.
        let ifd = &cog.index.ifds[0];
        let offset = ifd.tile_offsets[1];
        let byte_len = ifd.tile_byte_counts[1] as u32;
        let fresh_raw_cache = Arc::new(RawBlockCache::new(1024 * 1024));
        let first = store
            .get_raw_block(&fresh_raw_cache, &cog, 0, 1, offset, byte_len)
            .await
            .unwrap();
        assert_eq!(first.len(), byte_len as usize);

        // Pre-populate RawBlockCache with a compressed-ratio entry, then remove backing object:
        // get_raw_block must serve directly from RawBlockCache without hitting the store.
        let key = BlockKey {
            dataset_id: cog.id,
            ifd_idx: 0,
            tile_idx: 1,
        };
        fresh_raw_cache.put(key, first.clone(), first.len() * 4);
        store.remove("mem://tiled.tif");
        let cached = Arc::new(store)
            .get_raw_block(&fresh_raw_cache, &cog, 0, 1, offset, byte_len)
            .await
            .unwrap();
        assert_eq!(cached, first);
    }

    #[tokio::test]
    async fn get_blocks_vs_unmasked_respects_alpha_channel() {
        let store = MemoryByteStore::new();
        // 16x16, 2 bands: band 0 = data (100), band 1 = unassociated alpha (0 on first pixel, 255 elsewhere).
        let mut pixels = vec![0u8; 16 * 16 * 2];
        for i in 0..(16 * 16) {
            pixels[i * 2] = 100;
            pixels[i * 2 + 1] = if i == 0 { 0 } else { 255 };
        }
        let tif = make_u8_cog(
            16,
            16,
            2,
            GeoTiffLayout::Chunky,
            &[2],
            None,
            Some(16),
            &pixels,
        );
        store.insert("mem://alpha.tif", tif);

        let cache = Arc::new(SingleflightBlockCache::new(1024 * 1024));
        let raw_cache = Arc::new(RawBlockCache::new(1024 * 1024));
        let cog = store.open_cog("mem://alpha.tif", 101).await.unwrap();

        let masked = store
            .get_blocks(&cache, &raw_cache, &cog, 0, &[Some(0)])
            .await
            .unwrap();
        let masked_tile = masked[0].as_ref().unwrap();
        assert!(masked_tile.bands[0].data.get_f64(0).is_nan());
        assert_eq!(masked_tile.bands[0].data.get_f64(1), 100.0);

        let unmasked = store
            .get_blocks_unmasked(&cache, &raw_cache, &cog, 0, &[Some(0)])
            .await
            .unwrap();
        let unmasked_tile = unmasked[0].as_ref().unwrap();
        assert_eq!(unmasked_tile.bands[0].data.get_f64(0), 100.0);
        assert_eq!(unmasked_tile.bands[0].data.get_f64(1), 100.0);
    }

    #[tokio::test]
    async fn sample_coarse_blocks_handles_chunky_planar_and_empty_bands() {
        let store = MemoryByteStore::new();
        let pixels_chunky = vec![42u8; 16 * 16 * 3];
        let chunky_tif = make_u8_cog(
            16,
            16,
            3,
            GeoTiffLayout::Chunky,
            &[0, 0],
            None,
            Some(16),
            &pixels_chunky,
        );
        store.insert("mem://chunky.tif", chunky_tif);

        let pixels_planar = vec![7u8; 16 * 16 * 3];
        let planar_tif = make_u8_cog(
            16,
            16,
            3,
            GeoTiffLayout::Planar,
            &[0, 0],
            None,
            Some(16),
            &pixels_planar,
        );
        store.insert("mem://planar.tif", planar_tif);

        let cache = Arc::new(SingleflightBlockCache::new(1024 * 1024));
        let raw_cache = Arc::new(RawBlockCache::new(1024 * 1024));

        let chunky_cog = store.open_cog("mem://chunky.tif", 201).await.unwrap();
        let empty_sample = store
            .sample_coarse_blocks(&cache, &raw_cache, &chunky_cog, &[], 4, true)
            .await
            .unwrap();
        assert!(empty_sample.tiles.is_empty());
        assert!(empty_sample.planes.is_empty());

        let chunky_sample = store
            .sample_coarse_blocks(&cache, &raw_cache, &chunky_cog, &[1, 3], 4, true)
            .await
            .unwrap();
        assert!(!chunky_sample.planar);
        assert_eq!(chunky_sample.planes, vec![0]);
        assert_eq!(chunky_sample.tiles.len(), 1);
        assert!(chunky_sample.tiles[0].is_some());

        let planar_cog = store.open_cog("mem://planar.tif", 202).await.unwrap();
        // Includes duplicate band (3, 3) and out-of-range bands (0, 99) -> deduplicated to planes [0, 2].
        let planar_sample = store
            .sample_coarse_blocks(&cache, &raw_cache, &planar_cog, &[3, 0, 1, 3, 99], 4, false)
            .await
            .unwrap();
        assert!(planar_sample.planar);
        assert_eq!(planar_sample.planes, vec![0, 2]);
        assert_eq!(planar_sample.tiles.len(), 2);
        assert!(planar_sample.tiles.iter().all(|t| t.is_some()));
    }

    #[tokio::test]
    async fn with_nodata_and_with_rpc_reuse_or_clone_views_correctly() {
        let store = MemoryByteStore::new();
        let tif_no_nd = make_u8_cog(16, 16, 1, GeoTiffLayout::Chunky, &[], None, Some(16), &vec![1u8; 256]);
        let tif_with_nd = make_u8_cog(
            16,
            16,
            1,
            GeoTiffLayout::Chunky,
            &[],
            Some("0"),
            Some(16),
            &vec![1u8; 256],
        );
        let tif_alpha = make_u8_cog(
            16,
            16,
            2,
            GeoTiffLayout::Chunky,
            &[2],
            Some("0"),
            Some(16),
            &vec![255u8; 512],
        );
        store.insert("mem://no_nd.tif", tif_no_nd);
        store.insert("mem://with_nd.tif", tif_with_nd);
        store.insert("mem://alpha_nd.tif", tif_alpha);

        let cog_no_nd = store.open_cog("mem://no_nd.tif", 301).await.unwrap();
        let cog_with_nd = store.open_cog("mem://with_nd.tif", 302).await.unwrap();
        let cog_alpha = store.open_cog("mem://alpha_nd.tif", 303).await.unwrap();

        // None or NaN on a file without nodata returns the same Arc.
        assert!(Arc::ptr_eq(&cog_no_nd, &store.with_nodata(&cog_no_nd, None)));
        assert!(Arc::ptr_eq(&cog_no_nd, &store.with_nodata(&cog_no_nd, Some(f64::NAN))));

        // Matching finite nodata returns the same Arc.
        assert!(Arc::ptr_eq(&cog_with_nd, &store.with_nodata(&cog_with_nd, Some(0.0))));

        // Different nodata on unmasked COG allocates a new view with sparse_fill set to prior fill.
        let view = store.with_nodata(&cog_with_nd, Some(255.0));
        assert!(!Arc::ptr_eq(&cog_with_nd, &view));
        assert_ne!(view.id, cog_with_nd.id);
        assert_eq!(view.source_id, cog_with_nd.source_id);
        assert_eq!(view.index.nodata_f64, Some(255.0));
        assert_eq!(view.index.nodata_i64, Some(255));
        assert_eq!(view.index.nodata_u64, Some(255));
        assert_eq!(view.sparse_fill, Some(0.0));

        // Different nodata on alpha-masked COG leaves sparse_fill as None.
        let alpha_view = store.with_nodata(&cog_alpha, Some(255.0));
        assert_eq!(alpha_view.sparse_fill, None);

        // Invalid RPC returns the same Arc unchanged.
        let mut bad_rpc = valid_rpc();
        bad_rpc.line_scale = 0.0;
        assert!(Arc::ptr_eq(&cog_no_nd, &store.with_rpc(&cog_no_nd, bad_rpc)));

        // Valid RPC attaches and allocates a new id; re-attaching identical RPC reuses the Arc.
        let rpc = valid_rpc();
        let with_rpc = store.with_rpc(&cog_no_nd, rpc.clone());
        assert!(!Arc::ptr_eq(&cog_no_nd, &with_rpc));
        assert_ne!(with_rpc.id, cog_no_nd.id);
        assert!(with_rpc.index.rpc.is_some());
        let same_rpc = store.with_rpc(&with_rpc, rpc);
        assert!(Arc::ptr_eq(&with_rpc, &same_rpc));
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn cog_store_trait_metadata_overrides() {
        let store = cogzilla_io::CogStore::new(1024 * 1024);
        assert!(CogBlockStore::caches_opened_cogs(&store));
        assert_eq!(
            CogBlockStore::max_open_uris(&store),
            cogzilla_io::CogStore::max_open_uris(&store)
        );
        assert_eq!(
            CogBlockStore::remote_cache_ttl(&store),
            cogzilla_io::CogStore::remote_cache_ttl(&store)
        );
    }
}
