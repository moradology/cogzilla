//! Shared [`TilerContext`] and [`CatalogCaches`] execution state for all tiler readers.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_codec::DecodedTile;
use cogzilla_io::{
    CoarseBlockSample, IoError, OpenedCog, RawBlockCache, SingleflightBlockCache, SyncMap,
};
use cogzilla_kernel::ResampleMode;
use cogzilla_proj::CrsModel;

use crate::block_store::CogBlockStore;
use crate::cog::block_in_place_if_multithread;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::cog::{default_cpu_render_permits, run_cpu_render_with_semaphore};
use crate::engine_stats::EngineStats;
use crate::error::TilerError;

/// Shared catalog & STAC metadata caches held on [`TilerContext<S>`] (#856).
#[cfg(any(feature = "stac", feature = "mosaic"))]
pub struct CatalogCaches {
    #[cfg(feature = "stac")]
    pub stac_cache: crate::stac::BoundedStacCache,
    #[cfg(feature = "mosaic")]
    pub mosaicjson_cache: SyncMap<String, Arc<cogzilla_catalog::MosaicJsonCatalog>>,
    #[cfg(all(feature = "mosaic", feature = "native-io", not(target_arch = "wasm32")))]
    pub geoparquet_cache: SyncMap<String, Arc<cogzilla_catalog::GeoparquetCatalog>>,
}

#[cfg(any(feature = "stac", feature = "mosaic"))]
impl std::fmt::Debug for CatalogCaches {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("CatalogCaches");
        #[cfg(feature = "stac")]
        s.field("stac_len", &self.stac_cache.len());
        #[cfg(feature = "mosaic")]
        s.field("mosaicjson_len", &self.mosaicjson_cache.len());
        #[cfg(all(feature = "mosaic", feature = "native-io", not(target_arch = "wasm32")))]
        s.field("geoparquet_len", &self.geoparquet_cache.len());
        s.finish_non_exhaustive()
    }
}

#[cfg(any(feature = "stac", feature = "mosaic"))]
impl Default for CatalogCaches {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(any(feature = "stac", feature = "mosaic"))]
impl CatalogCaches {
    pub fn new() -> Self {
        Self {
            #[cfg(feature = "stac")]
            stac_cache: crate::stac::BoundedStacCache::default(),
            #[cfg(feature = "mosaic")]
            mosaicjson_cache: SyncMap::new(),
            #[cfg(all(feature = "mosaic", feature = "native-io", not(target_arch = "wasm32")))]
            geoparquet_cache: SyncMap::new(),
        }
    }

    /// Clear all cached STAC items (along with their freshness validators) and catalog entries.
    pub fn clear(&self) {
        #[cfg(feature = "stac")]
        self.stac_cache.clear();
        #[cfg(feature = "mosaic")]
        self.mosaicjson_cache.clear();
        #[cfg(all(feature = "mosaic", feature = "native-io", not(target_arch = "wasm32")))]
        self.geoparquet_cache.clear();
    }
}

/// Shared execution context for `cogzilla-tiler` readers (`CogReader<S>`, `MultiCogReader<S>`,
/// `ZarrReader<S>`, `StacReader<S>`, and `MosaicReader<S, C>`).
pub struct TilerContext<S: CogBlockStore> {
    pub store: S,
    pub block_cache: Arc<SingleflightBlockCache>,
    pub raw_block_cache: Arc<RawBlockCache>,
    cog_cache: SyncMap<String, Arc<OpenedCog>>,
    crs_cache: SyncMap<u64, Arc<CrsModel>>,
    next_cog_id: AtomicU64,
    pub auto_rescale_cache: Arc<crate::auto_rescale::AutoRescaleCache>,
    #[cfg(feature = "zarr")]
    pub zarr_caches: Arc<crate::zarr::ZarrCaches>,
    #[cfg(feature = "pmtiles")]
    pub pmtiles: Arc<crate::pmtiles::PmTilesState>,
    pub stats: Arc<EngineStats>,
    pub gpu: Option<Arc<crate::gpu::GpuBackend>>,
    #[cfg(any(feature = "stac", feature = "mosaic"))]
    pub catalog_caches: Arc<CatalogCaches>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    cpu_render_sem: Arc<tokio::sync::Semaphore>,
}

impl<S: CogBlockStore> std::fmt::Debug for TilerContext<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TilerContext")
            .field("opened_cogs", &self.cog_cache.len())
            .field("cached_crs", &self.crs_cache.len())
            .field("has_gpu", &self.gpu.is_some())
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl TilerContext<cogzilla_io::CogStore> {
    /// Construct a `TilerContext<CogStore>` sharing `store`'s decoded-block and raw-block caches.
    pub fn from_cog_store(store: cogzilla_io::CogStore) -> Self {
        let block_cache = Arc::clone(&store.cache);
        let raw_block_cache = Arc::clone(&store.raw_cache);
        Self::with_caches(store, block_cache, raw_block_cache)
    }
}

impl<S: CogBlockStore> TilerContext<S> {
    /// Create a new `TilerContext<S>` with a fresh decoded-block cache of `cache_max_bytes`
    /// and a 32 MiB raw-block cache.
    pub fn new(store: S, cache_max_bytes: usize) -> Self {
        let block_cache = Arc::new(SingleflightBlockCache::new(cache_max_bytes));
        let raw_block_cache = Arc::new(RawBlockCache::new(32 * 1024 * 1024));
        Self::with_caches(store, block_cache, raw_block_cache)
    }

    /// Create a `TilerContext<S>` reusing caller-supplied block caches.
    pub fn with_caches(
        store: S,
        block_cache: Arc<SingleflightBlockCache>,
        raw_block_cache: Arc<RawBlockCache>,
    ) -> Self {
        let gpu = crate::gpu::GpuBackend::try_init(256 * 1024 * 1024);
        Self {
            store,
            block_cache,
            raw_block_cache,
            cog_cache: SyncMap::new(),
            crs_cache: SyncMap::new(),
            next_cog_id: AtomicU64::new(1),
            auto_rescale_cache: Arc::new(crate::auto_rescale::AutoRescaleCache::new()),
            #[cfg(feature = "zarr")]
            #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
            zarr_caches: Arc::new(crate::zarr::ZarrCaches::new()),
            #[cfg(feature = "pmtiles")]
            pmtiles: Arc::new(crate::pmtiles::PmTilesState::new()),
            stats: Arc::new(EngineStats::default()),
            gpu,
            #[cfg(any(feature = "stac", feature = "mosaic"))]
            catalog_caches: Arc::new(CatalogCaches::new()),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            cpu_render_sem: Arc::new(tokio::sync::Semaphore::new(default_cpu_render_permits())),
        }
    }

    /// Configure the maximum number of concurrent heavy CPU tile renders for this context.
    /// Clamped to at least 1 permit.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub fn with_cpu_render_permits(mut self, permits: usize) -> Self {
        self.cpu_render_sem = Arc::new(tokio::sync::Semaphore::new(permits.max(1)));
        self
    }

    /// Access this context's CPU tile render concurrency semaphore.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub fn cpu_render_semaphore(&self) -> &Arc<tokio::sync::Semaphore> {
        &self.cpu_render_sem
    }

    /// Run a synchronous CPU tile render, gating concurrent renders to this context's
    /// `cpu_render_semaphore` on native multi-threaded Tokio runtimes and running inline on
    /// `wasm32` / `!native-io`.
    #[inline]
    pub async fn run_cpu_render<R>(
        &self,
        n: usize,
        resample: ResampleMode,
        f: impl FnOnce() -> R,
    ) -> R {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            run_cpu_render_with_semaphore(&self.cpu_render_sem, n, resample, f).await
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            let _ = (n, resample);
            f()
        }
    }

    /// Open a COG from `uri` via [`CogBlockStore`], hitting `CogStore::open_uri` directly
    /// when the store manages its own freshness-aware open cache, and caching parsed
    /// [`OpenedCog`] metadata in `cog_cache` for generic stores (`MemoryByteStore`,
    /// `FetchByteStore`).
    pub async fn open_cog(&self, uri: &str) -> Result<Arc<OpenedCog>, TilerError> {
        if self.store.caches_opened_cogs() {
            let id = self.next_cog_id.fetch_add(1, Ordering::Relaxed);
            return Ok(self.store.open_cog(uri, id).await?);
        }
        if let Some(hit) = self.cog_cache.get_cloned(uri) {
            return Ok(hit);
        }
        let id = self.next_cog_id.fetch_add(1, Ordering::Relaxed);
        let opened = self.store.open_cog(uri, id).await?;
        if self.cog_cache.len() >= 4096 {
            self.cog_cache.clear();
        }
        self.cog_cache.insert(uri.to_string(), Arc::clone(&opened));
        Ok(opened)
    }

    /// Clear the cached [`OpenedCog`] handle map (e.g. after underlying files are replaced
    /// or `POST /admin/clear-cache` bumps the store's invalidation epoch).
    pub fn clear_cog_cache(&self) {
        self.cog_cache.clear();
    }

    /// Open a [`crate::cog_reader::CogReader`] handle for `uri`.
    pub async fn open_cog_reader(
        self: &Arc<Self>,
        uri: &str,
    ) -> Result<crate::cog_reader::CogReader<S>, TilerError> {
        let cog = self.open_cog(uri).await?;
        Ok(crate::cog_reader::CogReader {
            ctx: Arc::clone(self),
            cog,
        })
    }

    /// Synchronously satisfy cached/mmap COG blocks when supported by `S` (zero async overhead
    /// on `CogStore` local mmap / warm cache hits).
    pub fn try_get_blocks_sync(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<Option<Vec<Option<Arc<DecodedTile>>>>, IoError> {
        self.store
            .try_get_blocks_sync(&self.block_cache, cog, ifd_idx, tile_indices)
    }

    /// Fetch and decode internal COG blocks (with internal mask / alpha applied).
    pub async fn get_blocks(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<Vec<Option<Arc<DecodedTile>>>, IoError> {
        self.store
            .get_blocks(&self.block_cache, &self.raw_block_cache, cog, ifd_idx, tile_indices)
            .await
    }

    /// Fetch and decode internal COG blocks without applying internal mask IFDs.
    pub async fn get_blocks_unmasked(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<Vec<Option<Arc<DecodedTile>>>, IoError> {
        self.store
            .get_blocks_unmasked(
                &self.block_cache,
                &self.raw_block_cache,
                cog,
                ifd_idx,
                tile_indices,
            )
            .await
    }

    /// Fetch raw compressed bytes of a single internal COG block (used by zero-decode passthrough).
    pub async fn get_raw_block(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_idx: u32,
        offset: u64,
        byte_len: u32,
    ) -> Result<Bytes, IoError> {
        self.store
            .get_raw_block(&self.raw_block_cache, cog, ifd_idx, tile_idx, offset, byte_len)
            .await
    }

    /// Sample coarse overview blocks for fast quantile/auto-rescale estimation (#730).
    pub async fn sample_coarse_blocks(
        &self,
        cog: &OpenedCog,
        bands_1based: &[u16],
        max_tiles: usize,
        apply_mask: bool,
    ) -> Result<CoarseBlockSample, IoError> {
        self.store
            .sample_coarse_blocks(
                &self.block_cache,
                &self.raw_block_cache,
                cog,
                bands_1based,
                max_tiles,
                apply_mask,
            )
            .await
    }

    /// Run a heavy synchronous CPU computation, offloading via `block_in_place` on native
    /// multi-threaded Tokio runtimes and running inline on `wasm32`.
    pub async fn run_heavy_cpu<R>(&self, f: impl FnOnce() -> R) -> R {
        block_in_place_if_multithread(true, f)
    }

    /// Returns the active GPU backend when the `gpu` feature is enabled and hardware initialized,
    /// or `None` on CPU-only builds / hosts without a usable GPU.
    #[inline]
    pub fn accelerated(&self) -> Option<&crate::gpu::GpuBackend> {
        self.gpu.as_deref()
    }

    /// Force `PolicyOverride::Always` on this context's GPU backend when exclusively owned.
    pub fn force_gpu_always(&mut self) {
        if let Some(gpu_arc) = self.gpu.as_mut()
            && let Some(gpu) = Arc::get_mut(gpu_arc)
        {
            gpu.set_policy_always();
        }
    }

    /// Synchronously clear all GPU VRAM slab caches.
    pub fn clear_gpu_caches(&self) {
        if let Some(gpu) = &self.gpu {
            gpu.slab_cache.clear();
            gpu.multi_slab_cache.clear();
        }
    }

    /// Build or fetch a shared `Arc<CrsModel>` for `cog` without deep-cloning `CrsModel` on hit (#955).
    pub fn get_or_build_crs_arc(&self, cog: &OpenedCog) -> Result<Arc<CrsModel>, TilerError> {
        if !cog.index.is_georeferenced {
            let msg = if cog.index.has_rpc {
                "dataset has no supported georeferencing (invalid or singular RPC coefficients and missing GeoTransform/GCPs); geographic operations require a valid georeferenced raster"
            } else {
                "dataset has no georeferencing (missing GeoTransform/GCPs; no valid RPCs); geographic operations require a valid georeferenced raster"
            };
            return Err(TilerError::BadRequest(msg.into()));
        }
        if let Some(c) = self.crs_cache.get_cloned(&cog.id) {
            return Ok(c);
        }
        let crs = Arc::new(if !cog.index.has_geo_transform && cog.index.rpc.is_some() {
            CrsModel::Geographic
        } else {
            CrsModel::from_geo_keys(&cog.index.geo_keys)?
        });
        if self.crs_cache.len() >= 8192 {
            self.crs_cache.clear();
        }
        self.crs_cache.insert(cog.id, Arc::clone(&crs));
        Ok(crs)
    }

    pub fn get_or_build_crs(&self, cog: &OpenedCog) -> Result<CrsModel, TilerError> {
        Ok((*self.get_or_build_crs_arc(cog)?).clone())
    }

    /// Compute and cache non-RPC WGS84 `[min_lon, min_lat, max_lon, max_lat]` bounds on `cog` (#955).
    #[inline]
    pub fn cached_wgs84_bounds(&self, cog: &OpenedCog) -> Result<[f64; 4], TilerError> {
        let crs = self.get_or_build_crs_arc(cog)?;
        let full = cog.index.full_res();
        Ok(cog.cached_wgs84_bounds(|| {
            crs.wgs84_bounds(
                &full.pixel_to_crs,
                full.gcp_poly.as_deref(),
                full.width,
                full.height,
            )
        }))
    }
}

#[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
mod runtime_tests {
    #[cfg(feature = "pmtiles")]
    use std::sync::atomic::Ordering;

    use super::*;
    use cogzilla_io::MemoryByteStore;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn run_heavy_cpu_inside_local_set_does_not_panic() {
        let ctx = TilerContext::new(MemoryByteStore::new(), 1024 * 1024);
        let local = tokio::task::LocalSet::new();
        let out = local
            .run_until(async {
                let direct = ctx.run_heavy_cpu(|| 42u32).await;
                let spawned = tokio::task::spawn_local(async move {
                    ctx.run_heavy_cpu(|| 100u32).await
                })
                .await
                .expect("spawn_local task must not panic");
                direct + spawned
            })
            .await;
        assert_eq!(out, 142);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn block_in_place_propagates_closure_panic() {
        let res = std::panic::catch_unwind(|| {
            block_in_place_if_multithread(true, || -> u32 {
                panic!("inner closure panic");
            })
        });
        assert!(res.is_err(), "panic inside closure must still propagate");
    }

    #[tokio::test]
    async fn distinct_tiler_contexts_isolate_cpu_semaphore_and_pmtiles_state() {
        let ctx_a = TilerContext::new(MemoryByteStore::new(), 1024 * 1024)
            .with_cpu_render_permits(1);
        let ctx_b = TilerContext::new(MemoryByteStore::new(), 1024 * 1024)
            .with_cpu_render_permits(3);

        assert_eq!(ctx_a.cpu_render_semaphore().available_permits(), 1);
        assert_eq!(ctx_b.cpu_render_semaphore().available_permits(), 3);
        assert!(!Arc::ptr_eq(
            ctx_a.cpu_render_semaphore(),
            ctx_b.cpu_render_semaphore()
        ));

        // Exhausting ctx_a's permit must not block ctx_b's heavy render.
        let _held = ctx_a
            .cpu_render_semaphore()
            .acquire()
            .await
            .expect("acquire ctx_a permit");
        assert_eq!(ctx_a.cpu_render_semaphore().available_permits(), 0);
        let val = ctx_b.run_cpu_render(512, ResampleMode::Cubic, || 77u32).await;
        assert_eq!(val, 77);
        assert_eq!(ctx_b.cpu_render_semaphore().available_permits(), 3);

        // PMTiles state is also independent per TilerContext.
        #[cfg(feature = "pmtiles")]
        {
            assert!(!Arc::ptr_eq(&ctx_a.pmtiles, &ctx_b.pmtiles));
            ctx_a
                .pmtiles
                .metrics
                .tiles_fetched
                .fetch_add(5, Ordering::Relaxed);
            assert_eq!(
                ctx_a.pmtiles.metrics.tiles_fetched.load(Ordering::Relaxed),
                5
            );
            assert_eq!(
                ctx_b.pmtiles.metrics.tiles_fetched.load(Ordering::Relaxed),
                0
            );
        }
    }
}
