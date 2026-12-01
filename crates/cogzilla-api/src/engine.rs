//! Server-side `TileEngine` wrapping `Arc<cogzilla_tiler::TilerContext<CogStore>>`,
//! the HTTP `TileCache`, and server-scoped scene/catalog registries.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cogzilla_tiler::deps::io::{CogStore, OpenedCog};
use cogzilla_tiler::deps::proj::CrsModel;
use cogzilla_tiler::TilerContext;
use dashmap::DashMap;

pub use cogzilla_tiler::cog::{
    BandRequest, EngineStats, TileRequest, block_in_place_if_multithread, draws_one_grey_band,
    format_float_tile, needs_source_unscale, resample_fetch_margin,
};
pub use cogzilla_tiler::{asset_fetch_error, tolerate_asset_failure};

use cogzilla_tiler::deps::catalog::catalog::{MosaicJsonCatalog, SceneCatalog};
use crate::tile_cache::TileCache;

/// The most scenes of a mosaic that are read at once.
pub const MOSAIC_SCENES_AHEAD: usize = cogzilla_tiler::MOSAIC_SCENES_AHEAD;

pub(crate) use cogzilla_tiler::multi_cog::cogs_share_base_grid;

/// Unified server error type (alias of [`cogzilla_tiler::TilerError`]).
pub type EngineError = cogzilla_tiler::TilerError;

/// Shared startup configuration for `cogzilla-server` and `cogzilla-lambda`.
#[derive(Debug, Clone)]
pub struct EngineBootConfig {
    pub cache_mb: usize,
    pub tile_cache_mb: usize,
    pub disk_cache_mb: u64,
    pub disk_cache_dir: Option<std::path::PathBuf>,
}

/// Server engine wrapping [`TilerContext<CogStore>`] + HTTP `TileCache`.
pub struct TileEngine {
    pub tiler: Arc<TilerContext<CogStore>>,
    pub store: Arc<CogStore>,
    scenes: DashMap<String, Vec<Arc<OpenedCog>>, ahash::RandomState>,
    catalogs: DashMap<String, Arc<dyn SceneCatalog>, ahash::RandomState>,
    pub stac_cache: DashMap<String, Arc<crate::stac::StacItem>, ahash::RandomState>,
    pub mosaicjson_cache: DashMap<String, Arc<MosaicJsonCatalog>, ahash::RandomState>,
    pub geoparquet_cache:
        DashMap<String, Arc<cogzilla_tiler::deps::catalog::geoparquet::GeoparquetCatalog>, ahash::RandomState>,
    pub tile_cache: Arc<TileCache>,
    pub auto_rescale_cache: Arc<cogzilla_tiler::AutoRescaleCache>,
    tile_cache_epoch: AtomicU64,
    pub stats: Arc<EngineStats>,
    #[cfg(feature = "pgstac")]
    pgstac: std::sync::OnceLock<Arc<cogzilla_pgstac::PgStac>>,
    pub aimd: crate::aimd::AimdLimiter,
    pub gpu: Option<Arc<cogzilla_tiler::gpu::GpuBackend>>,
}

impl std::fmt::Debug for TileEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TileEngine")
            .field("scenes", &self.scenes.len())
            .field("catalogs", &self.catalogs.len())
            .field("tile_cache", &self.tile_cache)
            .field("aimd", &self.aimd)
            .field("gpu_enabled", &self.gpu.is_some())
            .finish_non_exhaustive()
    }
}

impl TileEngine {
    pub fn new(cache_max_bytes: usize) -> Self {
        Self::with_store(Arc::new(CogStore::new(cache_max_bytes)))
    }

    pub fn with_store(store: Arc<CogStore>) -> Self {
        Self::with_store_and_tile_cache(store, 0)
    }

    pub fn with_store_and_tile_cache(store: Arc<CogStore>, tile_cache_max_bytes: usize) -> Self {
        let tiler = Arc::new(TilerContext::from_cog_store((*store).clone()));
        let gpu = tiler.gpu.clone();
        let has_gpu = gpu.is_some();
        let auto_rescale_cache = Arc::clone(&tiler.auto_rescale_cache);
        let stats = Arc::clone(&tiler.stats);

        Self {
            tiler,
            store,
            scenes: DashMap::with_hasher(ahash::RandomState::new()),
            catalogs: DashMap::with_hasher(ahash::RandomState::new()),
            stac_cache: DashMap::with_hasher(ahash::RandomState::new()),
            mosaicjson_cache: DashMap::with_hasher(ahash::RandomState::new()),
            geoparquet_cache: DashMap::with_hasher(ahash::RandomState::new()),
            tile_cache: Arc::new(TileCache::new(tile_cache_max_bytes)),
            auto_rescale_cache,
            tile_cache_epoch: AtomicU64::new(0),
            stats,
            #[cfg(feature = "pgstac")]
            pgstac: std::sync::OnceLock::new(),
            aimd: crate::aimd::AimdLimiter::from_env(has_gpu),
            gpu,
        }
    }

    /// Returns the active GPU backend when the `gpu` feature is enabled and hardware initialized,
    /// or `None` on CPU-only builds / hosts without a usable GPU.
    #[inline]
    pub fn accelerated(&self) -> Option<&cogzilla_tiler::gpu::GpuBackend> {
        self.gpu.as_deref()
    }

    /// Force `PolicyOverride::Always` on this engine's GPU backend when exclusively owned.
    pub fn force_gpu_always(&mut self) {
        self.gpu = None;
        if let Some(tiler) = Arc::get_mut(&mut self.tiler) {
            tiler.force_gpu_always();
            self.gpu = tiler.gpu.clone();
        }
    }

    /// Build a `TileEngine` from `EngineBootConfig`, opening the optional tier-2
    /// compressed-block disk cache if `disk_cache_mb > 0`.
    pub fn boot(cfg: EngineBootConfig) -> Arc<Self> {
        let mut store = CogStore::new(cfg.cache_mb.saturating_mul(1024 * 1024));
        if cfg.disk_cache_mb > 0 {
            let dir = cfg
                .disk_cache_dir
                .unwrap_or_else(|| std::env::temp_dir().join("cogzilla-disk-cache"));
            match cogzilla_tiler::deps::io::DiskBlockCache::open(
                &dir,
                cfg.disk_cache_mb.saturating_mul(1024 * 1024),
            ) {
                Ok(dc) => {
                    tracing::info!(
                        dir = %dir.display(),
                        disk_cache_mb = cfg.disk_cache_mb,
                        "enabled tier-2 compressed-block disk cache"
                    );
                    store = store.with_disk_cache(dc);
                }
                Err(e) => {
                    tracing::warn!(
                        dir = %dir.display(),
                        error = %e,
                        "failed to open disk cache directory; continuing with tier 2 disabled"
                    );
                }
            }
        }
        Arc::new(Self::with_store_and_tile_cache(
            Arc::new(store),
            cfg.tile_cache_mb.saturating_mul(1024 * 1024),
        ))
    }

    /// Attach the pgSTAC database behind the `/searches` routes. The first call wins.
    #[cfg(feature = "pgstac")]
    pub fn set_pgstac(&self, pgstac: Arc<cogzilla_pgstac::PgStac>) -> bool {
        self.pgstac.set(pgstac).is_ok()
    }

    /// The pgSTAC database, when one is configured.
    #[cfg(feature = "pgstac")]
    pub fn pgstac(&self) -> Option<&Arc<cogzilla_pgstac::PgStac>> {
        self.pgstac.get()
    }

    /// Attach the pgSTAC database named by `DATABASE_URL` or the `PG*` variables, if any.
    pub fn attach_pgstac_from_env(&self) -> Result<bool, String> {
        #[cfg(feature = "pgstac")]
        {
            let Some(config) =
                cogzilla_pgstac::PgStacConfig::from_env().map_err(|e| e.to_string())?
            else {
                return Ok(false);
            };
            let pgstac = cogzilla_pgstac::PgStac::new(config).map_err(|e| e.to_string())?;
            Ok(self.set_pgstac(Arc::new(pgstac)))
        }
        #[cfg(not(feature = "pgstac"))]
        {
            Ok(false)
        }
    }

    /// Replace the engine's AIMD concurrency limiter.
    pub fn with_aimd(mut self, aimd: crate::aimd::AimdLimiter) -> Self {
        self.aimd = aimd;
        self
    }

    /// Flush the rendered tile cache if any underlying source was invalidated or replaced.
    #[inline(always)]
    pub fn sync_tile_cache_epoch(&self) {
        let cur = self.store.invalidation_epoch.load(Ordering::Acquire);
        let seen = self.tile_cache_epoch.load(Ordering::Relaxed);
        if cur != seen && self.tile_cache_epoch.swap(cur, Ordering::AcqRel) != cur {
            self.tile_cache.clear();
            self.auto_rescale_cache.clear();
            self.tiler.clear_cog_cache();
            self.clear_gpu_caches();
        }
    }

    /// Synchronously clear all GPU VRAM slab caches.
    pub fn clear_gpu_caches(&self) {
        self.tiler.clear_gpu_caches();
    }

    /// Register a pluggable spatial catalog (`SceneCatalog`) for `/mosaic/{name}/tiles`.
    pub fn register_catalog(&self, name: impl Into<String>, catalog: Arc<dyn SceneCatalog>) {
        self.catalogs.insert(name.into(), catalog);
    }

    pub fn get_catalog(&self, name: &str) -> Option<Arc<dyn SceneCatalog>> {
        self.catalogs.get(name).map(|v| v.clone())
    }

    pub fn catalog_count(&self) -> usize {
        self.catalogs.len()
    }

    /// Pre-register a multi-COG satellite scene.
    pub fn register_local_scene<P: AsRef<Path>>(
        &self,
        name: impl Into<String>,
        paths: &[P],
    ) -> Result<Vec<Arc<OpenedCog>>, EngineError> {
        let name_str = name.into();
        let mut cogs = Vec::with_capacity(paths.len());
        for (i, p) in paths.iter().enumerate() {
            let key = format!("{name_str}__band{i}");
            let cog = self.store.register_local(key, p)?;
            let _ = self.get_or_build_crs(&cog)?;
            cogs.push(cog);
        }
        self.scenes.insert(name_str, cogs.clone());
        Ok(cogs)
    }

    pub fn get_scene(&self, name: &str) -> Option<Vec<Arc<OpenedCog>>> {
        self.scenes.get(name).map(|v| v.clone())
    }

    pub fn get_or_build_crs(&self, cog: &OpenedCog) -> Result<CrsModel, EngineError> {
        self.tiler.get_or_build_crs(cog)
    }
}
