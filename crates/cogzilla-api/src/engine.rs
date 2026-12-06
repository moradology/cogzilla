//! Server-side `TileEngine` wrapping `Arc<cogzilla_tiler::TilerContext<CogStore>>`,
//! the HTTP `TileCache`, and server-scoped scene/catalog registries.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime};

use cogzilla_tiler::deps::io::env_parse::env_truthy;
use cogzilla_tiler::deps::io::{ByteBudget, CogStore, EvictTarget, OpenedCog};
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


/// Unified server error type (alias of [`cogzilla_tiler::TilerError`]).
pub type EngineError = cogzilla_tiler::TilerError;

/// Shared startup configuration for `cogzilla-server` and `cogzilla-lambda`.
#[derive(Debug, Clone)]
pub struct EngineBootConfig {
    pub cache_mb: usize,
    pub tile_cache_mb: usize,
    pub disk_cache_mb: u64,
    pub disk_cache_dir: Option<std::path::PathBuf>,
    /// Optional explicit transient working-memory budget in MiB (`Some(0)` = unlimited,
    /// `None` = auto-sized at boot from container/host RAM) (#1746).
    pub max_working_mem_mb: Option<usize>,
    /// Whether to honor `X-Forwarded-Host`, `X-Forwarded-Proto`, and `X-Forwarded-Prefix`
    /// when building absolute URLs (default `false`).
    pub trust_proxy_headers: bool,
    /// Optional fixed public base URL overriding request `Host` / `X-Forwarded-*` headers.
    pub public_url: Option<String>,
    /// Whether to disable all HTML UI pages (`/`, `/docs`, `*/map.html`, `*/viewer`, etc.),
    /// returning `404 Not Found` while keeping JSON/API/raster routes active (default `false`).
    pub disable_html_ui: bool,
}

/// Default byte budget for the per-engine MosaicJSON document cache (32 MiB).
pub const DEFAULT_MOSAICJSON_CACHE_BYTES: u64 = 32 * 1024 * 1024;

/// Maximum number of registered named mosaic catalogs per [`TileEngine`].
pub const DEFAULT_MAX_REGISTERED_MOSAIC_CATALOGS: usize = 256;

/// Default cumulative byte budget for dynamically registered mosaic catalogs (64 MiB).
pub const DEFAULT_MAX_REGISTERED_MOSAIC_BYTES: u64 = 64 * 1024 * 1024;

/// Default maximum request body size for `POST /searches/register` (1 MiB, well under the
/// global 16 MiB POST request cap).
pub const DEFAULT_MAX_SEARCH_REGISTER_BYTES: usize = 1024 * 1024;

const ALLOW_OVERWRITE_STARTUP_MOSAICS_ENV: &str = "COGZILLA_ALLOW_OVERWRITE_STARTUP_MOSAICS";
const MAX_REGISTERED_MOSAIC_BYTES_ENV: &str = "COGZILLA_MAX_REGISTERED_MOSAIC_BYTES";
const ALLOW_PUBLIC_SEARCH_REGISTER_ENV: &str = "COGZILLA_ALLOW_PUBLIC_SEARCH_REGISTER";
const MAX_SEARCH_REGISTER_BYTES_ENV: &str = "COGZILLA_MAX_SEARCH_REGISTER_BYTES";

fn env_u64_positive(var: &str, default: u64) -> u64 {
    std::env::var(var)
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(default)
}

/// Errors returned when mutating dynamically registered mosaic catalogs via HTTP.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegisterCatalogError {
    /// Target catalog was registered at startup (`--mosaic` / `COGZILLA_MOSAIC`) and is protected.
    StartupProtected,
    /// Dynamic mosaic catalog count ceiling was reached.
    MaxCatalogsReached { limit: usize },
    /// Aggregate memory budget for dynamically registered mosaic catalogs would be exceeded.
    MemoryBudgetExceeded {
        requested_bytes: u64,
        current_bytes: u64,
        max_bytes: u64,
    },
}

struct DocCacheEntry<V> {
    value: V,
    bytes: u64,
    last_used: AtomicU64,
}

/// Byte-budgeted concurrent LRU document cache backed by [`ByteBudget`] (#1022).
///
/// Replaces clear-everything-at-N `DashMap`s: hot hits update recency lock-free via
/// [`ByteBudget::touch_hit`], and inserts past `max_bytes` evict only cold entries.
pub struct BoundedDocCache<V> {
    entries: DashMap<String, DocCacheEntry<V>, ahash::RandomState>,
    budget: ByteBudget,
}

impl<V> std::fmt::Debug for BoundedDocCache<V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BoundedDocCache")
            .field("entries", &self.entries.len())
            .field("current_bytes", &self.budget.current_bytes())
            .field("max_bytes", &self.budget.max_bytes())
            .finish()
    }
}

impl<V> BoundedDocCache<V> {
    pub fn new(max_bytes: u64) -> Self {
        Self {
            entries: DashMap::with_hasher(ahash::RandomState::new()),
            budget: ByteBudget::new(max_bytes),
        }
    }

    #[inline]
    pub fn get(&self, key: &str) -> Option<V>
    where
        V: Clone,
    {
        self.entries.get(key).map(|r| {
            self.budget.touch_hit(&r.value().last_used);
            r.value().value.clone()
        })
    }

    pub fn insert(&self, key: String, value: V, bytes: u64) {
        let bytes = bytes.max(1);
        if bytes > self.budget.max_bytes() {
            self.remove(&key);
            return;
        }
        let mut now = self.budget.add(bytes);
        let stamp = self.budget.touch();
        if let Some(old) = self.entries.insert(
            key,
            DocCacheEntry {
                value,
                bytes,
                last_used: AtomicU64::new(stamp),
            },
        ) {
            now = self.budget.sub(old.bytes);
        }
        if now > self.budget.max_bytes() {
            self.budget.evict_to_budget(self);
        }
    }

    pub fn remove(&self, key: &str) -> Option<V> {
        self.entries.remove(key).map(|(_, entry)| {
            self.budget.sub(entry.bytes);
            entry.value
        })
    }

    pub fn clear(&self) {
        let mut removed = 0u64;
        self.entries.retain(|_, entry| {
            removed = removed.saturating_add(entry.bytes);
            false
        });
        if removed > 0 {
            self.budget.sub(removed);
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn current_bytes(&self) -> u64 {
        self.budget.current_bytes_acquire()
    }

    #[inline]
    pub fn max_bytes(&self) -> u64 {
        self.budget.max_bytes()
    }
}

impl<V> EvictTarget for BoundedDocCache<V> {
    type Key = String;

    fn candidates(&self) -> Vec<(u64, String)> {
        self.entries
            .iter()
            .map(|r| (r.value().last_used.load(Ordering::Relaxed), r.key().clone()))
            .collect()
    }

    fn remove_if_cold(&self, key: &String, expected_stamp: u64) -> Option<u64> {
        self.entries
            .remove_if(key, |_, v| v.last_used.load(Ordering::Relaxed) == expected_stamp)
            .map(|(_, v)| v.bytes)
    }

    fn remove_now(&self, key: &String) -> Option<u64> {
        self.entries.remove(key).map(|(_, v)| v.bytes)
    }
}

/// Local file stamp for in-place MosaicJSON and startup catalog revalidation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalFileStamp {
    pub modified: Option<SystemTime>,
    pub len: u64,
    #[cfg(unix)]
    pub ino: u64,
}

/// Stat a local filesystem path or `file://` URI, returning `None` for remote URIs or missing files.
pub(crate) fn local_file_stamp(uri: &str) -> Option<LocalFileStamp> {
    if cogzilla_tiler::deps::io::is_remote_uri(uri) {
        return None;
    }
    let path = match cogzilla_tiler::deps::io::strip_file_uri_prefix(uri) {
        Ok(Some(p)) => p,
        Ok(None) => uri,
        Err(_) => return None,
    };
    let meta = std::fs::metadata(path).ok()?;
    #[cfg(unix)]
    let ino = std::os::unix::fs::MetadataExt::ino(&meta);
    Some(LocalFileStamp {
        modified: meta.modified().ok(),
        len: meta.len(),
        #[cfg(unix)]
        ino,
    })
}

const MAX_NAMED_JSON_CATALOG_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone)]
enum JsonCatalogValidator {
    Local(LocalFileStamp),
    Remote {
        fetched_at: Instant,
        validator: Option<cogzilla_tiler::deps::io::RemoteValidator>,
    },
}

struct JsonCatalogCacheEntry {
    catalog: Arc<dyn SceneCatalog>,
    validator: JsonCatalogValidator,
    cache_epoch: u64,
}

#[derive(Clone)]
enum NamedCatalogSource {
    Geoparquet {
        url: String,
        opts: cogzilla_tiler::deps::catalog::geoparquet::GeoparquetOptions,
    },
    Json {
        uri: String,
        cached: Arc<tokio::sync::RwLock<JsonCatalogCacheEntry>>,
    },
}

fn parse_json_catalog_bytes(
    bytes: &[u8],
    uri: &str,
) -> Result<Arc<dyn SceneCatalog>, cogzilla_tiler::deps::catalog::CatalogError> {
    let decoded_buf: Vec<u8>;
    let json_bytes: &[u8] = if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        decoded_buf =
            cogzilla_tiler::deps::codec::decompress_gzip_limited(bytes, MAX_NAMED_JSON_CATALOG_BYTES)?;
        &decoded_buf
    } else {
        bytes
    };
    let raw = std::str::from_utf8(json_bytes).map_err(|e| {
        cogzilla_tiler::deps::catalog::CatalogError::InvalidJson(format!(
            "catalog {uri} is not valid UTF-8: {e}"
        ))
    })?;
    cogzilla_tiler::deps::catalog::load_catalog_json_str_for_uri(raw, uri)
}

fn catalog_err_to_engine(err: cogzilla_tiler::deps::catalog::CatalogError) -> EngineError {
    match err {
        cogzilla_tiler::deps::catalog::CatalogError::Io(io) => EngineError::Io(io),
        cogzilla_tiler::deps::catalog::CatalogError::NotFound(m) => EngineError::NotFound(m),
        other => EngineError::BadRequest(other.to_string()),
    }
}

/// Freshness validator stored alongside a cached [`MosaicJsonCatalog`].
#[derive(Debug, Clone, Copy)]
pub enum MosaicJsonValidator {
    Local(LocalFileStamp),
    Remote { fetched_at: Instant },
}

/// Unified MosaicJSON cache entry holding the parsed catalog, freshness validator, and content hash
/// in a single per-engine [`BoundedDocCache`] (eliminating the separate static validator map).
#[derive(Debug, Clone)]
pub struct MosaicJsonCacheEntry {
    pub catalog: Arc<MosaicJsonCatalog>,
    pub validator: MosaicJsonValidator,
    pub content_hash: u64,
}

/// Unified registry entry for a named spatial catalog, keeping its live handle, backing source,
/// startup protection flag, dynamic byte accounting, and monotonic registration generation in one
/// map entry so updates and async refreshes cannot drift across separate maps (#1631).
struct CatalogEntry {
    catalog: Arc<dyn SceneCatalog>,
    source: Option<NamedCatalogSource>,
    output_dtype: Option<cogzilla_tiler::deps::raster::SampleType>,
    is_startup: bool,
    dynamic_bytes: Option<u64>,
    generation: u64,
}

/// Classified HTTP response outcome label for `cogzilla_http_handler_duration_seconds`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum HttpOutcome {
    Ok2xx = 0,
    Redirect3xx = 1,
    ClientError4xx = 2,
    ServerError5xx = 3,
    AimdRejected = 4,
}

impl HttpOutcome {
    pub(crate) const ALL: [Self; 5] = [
        Self::Ok2xx,
        Self::Redirect3xx,
        Self::ClientError4xx,
        Self::ServerError5xx,
        Self::AimdRejected,
    ];

    #[inline]
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Ok2xx => "2xx",
            Self::Redirect3xx => "3xx",
            Self::ClientError4xx => "4xx",
            Self::ServerError5xx => "5xx",
            Self::AimdRejected => "aimd_rejected",
        }
    }

    #[inline]
    pub(crate) fn from_status(status: hyper::StatusCode) -> Self {
        if status.is_success() {
            Self::Ok2xx
        } else if status.is_redirection() {
            Self::Redirect3xx
        } else if status.is_client_error() {
            Self::ClientError4xx
        } else {
            Self::ServerError5xx
        }
    }
}

/// Denial reason for optional working-memory reservations (response compression).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum OptionalDenialReason {
    Busy = 0,
    TooLarge = 1,
}

impl OptionalDenialReason {
    pub(crate) const ALL: [Self; 2] = [Self::Busy, Self::TooLarge];

    #[inline]
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Busy => "busy",
            Self::TooLarge => "too_large",
        }
    }
}

/// Lock-free HTTP handler, probe, and optional-compression telemetry owned by [`TileEngine`].
pub(crate) struct HttpTelemetry {
    handler: [[cogzilla_tiler::deps::raster::telemetry::AtomicHistogram<20>; 5]; 3],
    probe: cogzilla_tiler::deps::raster::telemetry::AtomicHistogram<20>,
    compression_denials: [AtomicU64; 2],
}

impl HttpTelemetry {
    fn new() -> Self {
        Self {
            handler: std::array::from_fn(|_| {
                std::array::from_fn(|_| {
                    cogzilla_tiler::deps::raster::telemetry::AtomicHistogram::new()
                })
            }),
            probe: cogzilla_tiler::deps::raster::telemetry::AtomicHistogram::new(),
            compression_denials: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    #[inline]
    pub(crate) fn observe_handler(
        &self,
        class: crate::aimd::WorkloadClass,
        outcome: HttpOutcome,
        duration: std::time::Duration,
    ) {
        self.handler[class.index()][outcome.index()].observe(
            &crate::aimd::HTTP_DURATION_US_BOUNDS,
            cogzilla_tiler::deps::raster::telemetry::duration_to_us(duration),
        );
    }

    #[inline]
    pub(crate) fn observe_probe(&self, duration: std::time::Duration) {
        self.probe.observe(
            &crate::aimd::HTTP_DURATION_US_BOUNDS,
            cogzilla_tiler::deps::raster::telemetry::duration_to_us(duration),
        );
    }

    #[inline]
    pub(crate) fn record_compression_denial(&self, reason: OptionalDenialReason) {
        self.compression_denials[reason.index()].fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn snapshot(&self) -> HttpTelemetrySnapshot {
        HttpTelemetrySnapshot {
            handler: std::array::from_fn(|c| {
                std::array::from_fn(|o| self.handler[c][o].snapshot())
            }),
            probe: self.probe.snapshot(),
            compression_denials: std::array::from_fn(|i| {
                self.compression_denials[i].load(Ordering::Relaxed)
            }),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct HttpTelemetrySnapshot {
    pub(crate) handler: [[cogzilla_tiler::deps::raster::telemetry::HistogramSnapshot<20>; 5]; 3],
    pub(crate) probe: cogzilla_tiler::deps::raster::telemetry::HistogramSnapshot<20>,
    pub(crate) compression_denials: [u64; 2],
}

/// Server engine wrapping [`TilerContext<CogStore>`] + HTTP `TileCache`.
pub struct TileEngine {
    pub tiler: Arc<TilerContext<CogStore>>,
    pub store: Arc<CogStore>,
    scenes: DashMap<String, Vec<Arc<OpenedCog>>, ahash::RandomState>,
    catalogs: DashMap<String, CatalogEntry, ahash::RandomState>,
    catalog_generation: AtomicU64,
    json_catalog_cache_epoch: AtomicU64,
    dynamic_catalog_total_bytes: AtomicU64,
    max_registered_mosaic_bytes: u64,
    catalog_registry_lock: std::sync::Mutex<()>,
    allow_overwrite_startup_mosaics: bool,
    allow_public_search_register: bool,
    max_search_register_bytes: usize,
    admin_token: Option<String>,
    pub stac_cache: cogzilla_tiler::stac::BoundedStacCache,
    pub mosaicjson_cache: Arc<BoundedDocCache<MosaicJsonCacheEntry>>,
    pub geoparquet_cache: cogzilla_tiler::BoundedGeoparquetCache,
    pub tile_cache: Arc<TileCache>,
    pub auto_rescale_cache: Arc<cogzilla_tiler::AutoRescaleCache>,
    tile_cache_epoch: AtomicU64,
    tile_cache_sync_lock: std::sync::Mutex<()>,
    pub stats: Arc<EngineStats>,
    #[cfg(feature = "pgstac")]
    pgstac: std::sync::OnceLock<Arc<cogzilla_pgstac::PgStac>>,
    pub aimd: crate::aimd::AimdLimiter,
    pub(crate) http_telemetry: HttpTelemetry,
    /// Shares the tiler's GPU slot: empty until background init finishes.
    pub gpu: cogzilla_tiler::GpuSlot,
    trust_proxy_headers: bool,
    public_url: Option<String>,
    disable_html_ui: bool,
}

impl Drop for TileEngine {
    fn drop(&mut self) {
        crate::http::zarr::unregister_engine_zarr_caches(&self.store, &self.tiler.zarr_caches);
    }
}

impl std::fmt::Debug for TileEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let startup_mosaics = self.catalogs.iter().filter(|e| e.is_startup).count();
        f.debug_struct("TileEngine")
            .field("scenes", &self.scenes.len())
            .field("catalogs", &self.catalogs.len())
            .field("startup_mosaics", &startup_mosaics)
            .field("registered_mosaic_bytes", &self.registered_mosaic_bytes())
            .field("max_registered_mosaic_bytes", &self.max_registered_mosaic_bytes)
            .field("allow_overwrite_startup_mosaics", &self.allow_overwrite_startup_mosaics)
            .field("allow_public_search_register", &self.allow_public_search_register)
            .field("max_search_register_bytes", &self.max_search_register_bytes)
            .field("admin_token", &self.admin_token.as_ref().map(|_| "<redacted>"))
            .field("tile_cache", &self.tile_cache)
            .field("aimd", &self.aimd)
            .field("gpu_enabled", &self.gpu.is_some())
            .field("trust_proxy_headers", &self.trust_proxy_headers)
            .field("public_url", &self.public_url)
            .field("disable_html_ui", &self.disable_html_ui)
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
        // Size admission for the GPU while its init is still running in the background. Pending
        // is read first: once it reads false, the slot's value is final.
        let has_gpu = gpu.is_pending() || gpu.is_some();
        let auto_rescale_cache = Arc::clone(&tiler.auto_rescale_cache);
        let stats = Arc::clone(&tiler.stats);
        let mosaicjson_cache = Arc::new(BoundedDocCache::new(DEFAULT_MOSAICJSON_CACHE_BYTES));
        crate::http::zarr::register_engine_zarr_caches(&store, &tiler.zarr_caches);

        Self {
            tiler,
            store,
            scenes: DashMap::with_hasher(ahash::RandomState::new()),
            catalogs: DashMap::with_hasher(ahash::RandomState::new()),
            catalog_generation: AtomicU64::new(0),
            json_catalog_cache_epoch: AtomicU64::new(0),
            dynamic_catalog_total_bytes: AtomicU64::new(0),
            max_registered_mosaic_bytes: env_u64_positive(
                MAX_REGISTERED_MOSAIC_BYTES_ENV,
                DEFAULT_MAX_REGISTERED_MOSAIC_BYTES,
            ),
            catalog_registry_lock: std::sync::Mutex::new(()),
            allow_overwrite_startup_mosaics: env_truthy(ALLOW_OVERWRITE_STARTUP_MOSAICS_ENV),
            allow_public_search_register: env_truthy(ALLOW_PUBLIC_SEARCH_REGISTER_ENV),
            max_search_register_bytes: usize::try_from(env_u64_positive(
                MAX_SEARCH_REGISTER_BYTES_ENV,
                DEFAULT_MAX_SEARCH_REGISTER_BYTES as u64,
            ))
            .unwrap_or(DEFAULT_MAX_SEARCH_REGISTER_BYTES),
            admin_token: None,
            stac_cache: cogzilla_tiler::stac::BoundedStacCache::default(),
            mosaicjson_cache,
            geoparquet_cache: cogzilla_tiler::BoundedGeoparquetCache::default(),
            tile_cache: Arc::new(TileCache::new(tile_cache_max_bytes)),
            auto_rescale_cache,
            tile_cache_epoch: AtomicU64::new(0),
            tile_cache_sync_lock: std::sync::Mutex::new(()),
            stats,
            #[cfg(feature = "pgstac")]
            pgstac: std::sync::OnceLock::new(),
            aimd: crate::aimd::AimdLimiter::from_env(has_gpu),
            http_telemetry: HttpTelemetry::new(),
            gpu,
            trust_proxy_headers: false,
            public_url: None,
            disable_html_ui: false,
        }
    }

    /// Configure an explicit admin token on this engine (overrides `COGZILLA_ADMIN_TOKEN`).
    pub fn with_admin_token(mut self, token: Option<String>) -> Self {
        self.admin_token = token.and_then(|t| {
            let trimmed = t.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        });
        self
    }

    /// Configure whether HTTP `POST /mosaic/register` and `DELETE /mosaic/{name}` may modify
    /// startup-registered (`--mosaic` / `COGZILLA_MOSAIC`) catalogs (default `false`).
    pub fn with_allow_overwrite_startup_mosaics(mut self, allow: bool) -> Self {
        self.allow_overwrite_startup_mosaics = allow;
        self
    }

    /// Configure the maximum aggregate byte budget for dynamically registered mosaic catalogs.
    pub fn with_max_registered_mosaic_bytes(mut self, max_bytes: u64) -> Self {
        self.max_registered_mosaic_bytes = max_bytes.max(1);
        self
    }

    /// Configure whether `POST /searches/register` bypasses `COGZILLA_ADMIN_TOKEN` enforcement
    /// (default `false`; mirrors `COGZILLA_ALLOW_PUBLIC_SEARCH_REGISTER`).
    pub fn with_allow_public_search_register(mut self, allow: bool) -> Self {
        self.allow_public_search_register = allow;
        self
    }

    /// Configure the maximum request body size in bytes for `POST /searches/register`
    /// (default [`DEFAULT_MAX_SEARCH_REGISTER_BYTES`], 1 MiB).
    pub fn with_max_search_register_bytes(mut self, max_bytes: usize) -> Self {
        self.max_search_register_bytes = max_bytes.max(1);
        self
    }

    /// Effective admin token protecting mutating control-plane routes (`POST /admin/clear-cache`,
    /// `POST /mosaic/register`, `DELETE /mosaic/{name}`, and `POST /searches/register` unless
    /// `COGZILLA_ALLOW_PUBLIC_SEARCH_REGISTER=true`), checking this engine's explicit override
    /// first and falling back to [`crate::config::Config::global()`].
    #[inline]
    pub fn admin_token(&self) -> Option<&str> {
        self.admin_token
            .as_deref()
            .or_else(|| crate::config::Config::global().admin_token.as_deref())
    }

    /// Whether HTTP requests may overwrite or delete startup-registered mosaic catalogs.
    #[inline]
    pub fn allow_overwrite_startup_mosaics(&self) -> bool {
        self.allow_overwrite_startup_mosaics
    }

    /// Whether `POST /searches/register` is allowed without the admin token even when
    /// `COGZILLA_ADMIN_TOKEN` is configured.
    #[inline]
    pub fn allow_public_search_register(&self) -> bool {
        self.allow_public_search_register
    }

    /// Maximum request body size in bytes accepted by `POST /searches/register`.
    #[inline]
    pub fn max_search_register_bytes(&self) -> usize {
        self.max_search_register_bytes
    }

    /// Whether `name` was registered as a protected startup mosaic catalog.
    #[inline]
    pub fn is_startup_mosaic(&self, name: &str) -> bool {
        self.catalogs.get(name).is_some_and(|e| e.is_startup)
    }

    /// Approximate cumulative memory bytes currently held by dynamically registered mosaic catalogs.
    #[inline]
    pub fn registered_mosaic_bytes(&self) -> u64 {
        self.dynamic_catalog_total_bytes.load(Ordering::Acquire)
    }

    /// Maximum cumulative memory bytes permitted for dynamically registered mosaic catalogs.
    #[inline]
    pub fn max_registered_mosaic_bytes(&self) -> u64 {
        self.max_registered_mosaic_bytes
    }

    /// Configure whether this engine honors `X-Forwarded-Host`, `X-Forwarded-Proto`, and
    /// `X-Forwarded-Prefix` headers (default `false`).
    pub fn with_trust_proxy_headers(mut self, trust: bool) -> Self {
        self.trust_proxy_headers = trust;
        self
    }

    /// Configure a fixed public base URL (e.g. `https://tiles.example.com` or
    /// `https://tiles.example.com/prefix`), overriding request `Host` and `X-Forwarded-*` headers.
    pub fn with_public_url(mut self, public_url: Option<String>) -> Self {
        self.public_url = public_url.and_then(|u| crate::config::normalize_public_url(&u).ok());
        self
    }

    /// Whether `X-Forwarded-Host`, `X-Forwarded-Proto`, and `X-Forwarded-Prefix` are honored.
    #[inline]
    pub fn trust_proxy_headers(&self) -> bool {
        self.trust_proxy_headers
    }

    /// Configured fixed public base URL, if any.
    #[inline]
    pub fn public_url(&self) -> Option<&str> {
        self.public_url.as_deref()
    }

    /// Configure whether HTML UI pages (`/`, `/docs`, `*/map.html`, `*/viewer`, etc.)
    /// are disabled (default `false`).
    pub fn with_disable_html_ui(mut self, disable: bool) -> Self {
        self.disable_html_ui = disable;
        self
    }

    /// Whether HTML UI pages are disabled (`404 Not Found`).
    #[inline]
    pub fn disable_html_ui(&self) -> bool {
        self.disable_html_ui
    }

    /// Returns the active GPU backend when the `gpu` feature is enabled and hardware initialized,
    /// or `None` on CPU-only builds / hosts without a usable GPU.
    #[inline]
    pub fn accelerated(&self) -> Option<&cogzilla_tiler::gpu::GpuBackend> {
        self.gpu.as_deref()
    }

    /// Force `PolicyOverride::Always` on this engine's GPU backend when exclusively owned.
    pub fn force_gpu_always(&mut self) {
        self.gpu = cogzilla_tiler::GpuSlot::none();
        if let Some(tiler) = Arc::get_mut(&mut self.tiler) {
            tiler.force_gpu_always();
            self.gpu = tiler.gpu.clone();
        }
    }

    /// Build a `TileEngine` from `EngineBootConfig`, opening the optional tier-2
    /// compressed-block disk cache if `disk_cache_mb > 0`.
    pub fn boot(cfg: EngineBootConfig) -> Arc<Self> {
        let working_mem_bytes = crate::config::resolve_working_mem_bytes(
            cfg.max_working_mem_mb,
            cfg.cache_mb,
            cfg.tile_cache_mb,
        );
        let working_mem = Arc::new(cogzilla_tiler::deps::raster::WorkingMemoryBudget::new(
            working_mem_bytes,
        ));
        if working_mem.is_unlimited() {
            tracing::info!("transient working-memory budget disabled (unlimited)");
        } else {
            tracing::info!(
                working_mem_mb = working_mem_bytes / (1024 * 1024),
                "configured transient working-memory budget"
            );
        }
        let mut store = CogStore::new(cfg.cache_mb.saturating_mul(1024 * 1024))
            .with_working_mem(working_mem);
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
        Arc::new(
            Self::with_store_and_tile_cache(
                Arc::new(store),
                cfg.tile_cache_mb.saturating_mul(1024 * 1024),
            )
            .with_trust_proxy_headers(cfg.trust_proxy_headers)
            .with_public_url(cfg.public_url)
            .with_disable_html_ui(cfg.disable_html_ui),
        )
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
    pub fn attach_pgstac_from_env(&self) -> Result<bool, crate::BootError> {
        #[cfg(feature = "pgstac")]
        {
            let Some(config) = cogzilla_pgstac::PgStacConfig::from_env()? else {
                return Ok(false);
            };
            let pgstac = cogzilla_pgstac::PgStac::new(config)?;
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

    /// Flush stale downstream cache entries if any underlying source was invalidated or replaced.
    /// Single-URI invalidations evict only that URI's tiles, rescale sketches, COG handles, and
    /// GPU slabs (#1224); store-wide clears fall back to a full flush.
    #[inline(always)]
    pub fn sync_tile_cache_epoch(&self) {
        let cur = self.store.invalidation_epoch.load(Ordering::Acquire);
        let seen = self.tile_cache_epoch.load(Ordering::Acquire);
        if cur == seen {
            return;
        }
        let _guard = self
            .tile_cache_sync_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let seen = self.tile_cache_epoch.load(Ordering::Acquire);
        match self.store.drain_invalidations_since(seen) {
            cogzilla_tiler::deps::io::InvalidationDelta::None => {}
            cogzilla_tiler::deps::io::InvalidationDelta::FullFlush { new_epoch } => {
                self.tile_cache.clear();
                self.auto_rescale_cache.clear();
                self.tiler.clear_cog_cache();
                self.clear_gpu_caches();
                self.tile_cache_epoch.store(new_epoch, Ordering::Release);
            }
            cogzilla_tiler::deps::io::InvalidationDelta::Scoped { new_epoch, sources } => {
                let uri_refs: Vec<&str> = sources.iter().map(|s| s.uri.as_str()).collect();
                self.tile_cache.evict_uris(&uri_refs);
                self.auto_rescale_cache.evict_uris(&uri_refs);
                let source_ids: Vec<u64> = sources.iter().map(|s| s.source_id).filter(|id| *id != 0).collect();
                self.auto_rescale_cache.evict_sources(&source_ids);
                for src in &sources {
                    self.tiler.evict_cog_uri(&src.uri, src.dataset_id);
                }
                self.tile_cache_epoch.store(new_epoch, Ordering::Release);
            }
        }
    }

    /// Synchronously clear all GPU VRAM slab caches.
    pub fn clear_gpu_caches(&self) {
        self.tiler.clear_gpu_caches();
    }

    /// Clear every evictable cache owned by this [`TileEngine`] and its underlying
    /// [`TilerContext`] (block caches, rendered tile cache, auto-rescale cache, COG handle cache,
    /// GPU VRAM slabs, STAC/MosaicJSON/GeoParquet document caches, Zarr caches, PMTiles caches,
    /// and pgSTAC TTL caches when enabled).
    pub fn clear_caches(&self) {
        self.store.clear_open_uris();
        self.store.cache.clear();
        self.store.raw_cache.clear();
        self.tile_cache.clear();
        self.auto_rescale_cache.clear();
        self.tiler.clear_cog_cache();
        self.clear_gpu_caches();
        self.stac_cache.clear();
        self.mosaicjson_cache.clear();
        self.geoparquet_cache.clear();
        self.json_catalog_cache_epoch.fetch_add(1, Ordering::AcqRel);
        self.tiler.catalog_caches.clear();
        cogzilla_tiler::clear_zarr_caches(&self.tiler);
        cogzilla_tiler::pmtiles::clear_pmtiles_cache(&self.tiler.pmtiles);
        #[cfg(feature = "pgstac")]
        if let Some(pg) = self.pgstac() {
            pg.clear_caches();
        }
    }

    /// Register a startup/static spatial catalog (`SceneCatalog`) for `/mosaic/{name}/tiles`.
    ///
    /// Catalogs registered through this method (including `--mosaic` / `COGZILLA_MOSAIC` at boot)
    /// are protected from HTTP overwrite/deletion unless `allow_overwrite_startup_mosaics` is enabled.
    pub fn register_catalog(&self, name: impl Into<String>, catalog: Arc<dyn SceneCatalog>) {
        self.register_startup_catalog_inner(name.into(), catalog, None);
    }

    /// Open a GeoParquet spatial catalog (single file, partitioned directory, or Iceberg manifest),
    /// seed [`Self::geoparquet_cache`] with its freshness validator, and register it as a protected
    /// startup catalog whose backing source is revalidated on subsequent `/mosaic/{name}/*` requests.
    pub async fn open_and_register_startup_geoparquet_catalog(
        &self,
        name: impl Into<String>,
        url: String,
        opts: cogzilla_tiler::deps::catalog::geoparquet::GeoparquetOptions,
    ) -> Result<Arc<dyn SceneCatalog>, cogzilla_tiler::deps::catalog::CatalogError> {
        let cat = cogzilla_tiler::mosaic::catalog_ops::open_and_cache_geoparquet_catalog(
            &self.geoparquet_cache,
            &self.store,
            &url,
            opts.clone(),
        )
        .await? as Arc<dyn SceneCatalog>;
        self.register_startup_catalog_inner(
            name.into(),
            Arc::clone(&cat),
            Some(NamedCatalogSource::Geoparquet { url, opts }),
        );
        Ok(cat)
    }

    /// Load a JSON / STAC / MosaicJSON catalog from a local path or remote URI and register it as
    /// a protected startup catalog whose backing source is revalidated on subsequent
    /// `/mosaic/{name}/*` requests (local `stat` check immediately; remote TTL + conditional
    /// `If-None-Match` / `If-Modified-Since`).
    pub async fn register_startup_json_catalog(
        &self,
        name: impl Into<String>,
        uri: String,
    ) -> Result<Arc<dyn SceneCatalog>, cogzilla_tiler::deps::catalog::CatalogError> {
        let pre_stamp = local_file_stamp(&uri);
        let cache_epoch = self.json_catalog_cache_epoch.load(Ordering::Acquire);
        let fetched = self
            .store
            .fetch_uri_bytes_conditional(&uri, MAX_NAMED_JSON_CATALOG_BYTES, None)
            .await?;
        let (bytes, remote_validator) = match fetched {
            cogzilla_tiler::deps::io::ConditionalBytes::Modified { bytes, validator } => {
                (bytes, validator)
            }
            cogzilla_tiler::deps::io::ConditionalBytes::NotModified => {
                unreachable!("unconditional fetch cannot return 304 Not Modified")
            }
        };
        let cat = parse_json_catalog_bytes(&bytes, &uri)?;
        let validator = match pre_stamp {
            Some(stamp) => JsonCatalogValidator::Local(stamp),
            None => JsonCatalogValidator::Remote {
                fetched_at: Instant::now(),
                validator: remote_validator,
            },
        };
        let entry = JsonCatalogCacheEntry {
            catalog: Arc::clone(&cat),
            validator,
            cache_epoch,
        };
        self.register_startup_catalog_inner(
            name.into(),
            Arc::clone(&cat),
            Some(NamedCatalogSource::Json {
                uri,
                cached: Arc::new(tokio::sync::RwLock::new(entry)),
            }),
        );
        Ok(cat)
    }

    fn next_catalog_generation(&self) -> u64 {
        self.catalog_generation.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn register_startup_catalog_inner(
        &self,
        name: String,
        catalog: Arc<dyn SceneCatalog>,
        source: Option<NamedCatalogSource>,
    ) {
        let displaced = {
            let _guard = self
                .catalog_registry_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let generation = self.next_catalog_generation();
            let prev = self.catalogs.insert(
                name,
                CatalogEntry {
                    catalog,
                    source,
                    output_dtype: None,
                    is_startup: true,
                    dynamic_bytes: None,
                    generation,
                },
            );
            if let Some(old_bytes) = prev.as_ref().and_then(|e| e.dynamic_bytes) {
                self.dynamic_catalog_total_bytes
                    .fetch_sub(old_bytes, Ordering::AcqRel);
            }
            prev
        };
        drop(displaced);
    }

    /// Dynamically register or replace a spatial catalog via HTTP `POST /mosaic/register`.
    ///
    /// Enforces startup-catalog protection, the catalog count cap, and the aggregate byte budget.
    /// Returns `Ok(true)` if an existing catalog with `name` was replaced, or `Ok(false)` if `name`
    /// is newly registered.
    pub fn register_dynamic_catalog(
        &self,
        name: String,
        catalog: Arc<dyn SceneCatalog>,
        approx_bytes: u64,
    ) -> Result<bool, RegisterCatalogError> {
        self.register_dynamic_catalog_with_dtype(name, catalog, approx_bytes, None, None)
    }

    /// Dynamically register or replace a GeoParquet spatial catalog via HTTP `POST /mosaic/register`,
    /// retaining its source URL and options so subsequent requests revalidate through
    /// [`Self::geoparquet_cache`].
    pub fn register_dynamic_geoparquet_catalog(
        &self,
        name: String,
        url: String,
        opts: cogzilla_tiler::deps::catalog::geoparquet::GeoparquetOptions,
        catalog: Arc<dyn SceneCatalog>,
        approx_bytes: u64,
    ) -> Result<bool, RegisterCatalogError> {
        self.register_dynamic_catalog_with_dtype(name, catalog, approx_bytes, Some((url, opts)), None)
    }

    pub(crate) fn register_dynamic_catalog_with_dtype(
        &self,
        name: String,
        catalog: Arc<dyn SceneCatalog>,
        approx_bytes: u64,
        geoparquet_source: Option<(
            String,
            cogzilla_tiler::deps::catalog::geoparquet::GeoparquetOptions,
        )>,
        output_dtype: Option<cogzilla_tiler::deps::raster::SampleType>,
    ) -> Result<bool, RegisterCatalogError> {
        let displaced = {
            let _guard = self
                .catalog_registry_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let existing = self.catalogs.get(&name).map(|e| (e.is_startup, e.dynamic_bytes));
            if existing.is_some_and(|(is_startup, _)| is_startup)
                && !self.allow_overwrite_startup_mosaics
            {
                return Err(RegisterCatalogError::StartupProtected);
            }
            if existing.is_none() && self.catalogs.len() >= DEFAULT_MAX_REGISTERED_MOSAIC_CATALOGS {
                return Err(RegisterCatalogError::MaxCatalogsReached {
                    limit: DEFAULT_MAX_REGISTERED_MOSAIC_CATALOGS,
                });
            }
            let requested_bytes = approx_bytes.max(1);
            let old_bytes = existing.and_then(|(_, b)| b).unwrap_or(0);
            let current_bytes = self.dynamic_catalog_total_bytes.load(Ordering::Acquire);
            let Some(next_bytes) = current_bytes
                .saturating_sub(old_bytes)
                .checked_add(requested_bytes)
            else {
                return Err(RegisterCatalogError::MemoryBudgetExceeded {
                    requested_bytes,
                    current_bytes,
                    max_bytes: self.max_registered_mosaic_bytes,
                });
            };
            if next_bytes > self.max_registered_mosaic_bytes {
                return Err(RegisterCatalogError::MemoryBudgetExceeded {
                    requested_bytes,
                    current_bytes,
                    max_bytes: self.max_registered_mosaic_bytes,
                });
            }
            let is_startup = existing.is_some_and(|(s, _)| s);
            let source = geoparquet_source
                .map(|(url, opts)| NamedCatalogSource::Geoparquet { url, opts });
            let generation = self.next_catalog_generation();
            let prev = self.catalogs.insert(
                name,
                CatalogEntry {
                    catalog,
                    source,
                    output_dtype,
                    is_startup,
                    dynamic_bytes: Some(requested_bytes),
                    generation,
                },
            );
            self.dynamic_catalog_total_bytes
                .store(next_bytes, Ordering::Release);
            prev
        };
        let replaced = displaced.is_some();
        drop(displaced);
        Ok(replaced)
    }

    /// Remove a dynamically registered spatial catalog via HTTP `DELETE /mosaic/{name}`.
    ///
    /// Returns `Ok(true)` if the catalog was removed, `Ok(false)` if no catalog with `name`
    /// existed, or `Err(RegisterCatalogError::StartupProtected)` if `name` is a protected startup
    /// catalog.
    pub fn unregister_dynamic_catalog(&self, name: &str) -> Result<bool, RegisterCatalogError> {
        let removed = {
            let _guard = self
                .catalog_registry_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if self.catalogs.get(name).is_some_and(|e| e.is_startup)
                && !self.allow_overwrite_startup_mosaics
            {
                return Err(RegisterCatalogError::StartupProtected);
            }
            let Some((_, removed)) = self.catalogs.remove(name) else {
                return Ok(false);
            };
            if let Some(old_bytes) = removed.dynamic_bytes {
                self.dynamic_catalog_total_bytes
                    .fetch_sub(old_bytes, Ordering::AcqRel);
            }
            removed
        };
        drop(removed);
        Ok(true)
    }

    pub fn get_catalog(&self, name: &str) -> Option<Arc<dyn SceneCatalog>> {
        self.catalogs.get(name).map(|v| Arc::clone(&v.catalog))
    }

    /// Resolve a registered catalog by name, revalidating source-backed GeoParquet and JSON
    /// catalogs (including `--mosaic` / `COGZILLA_MOSAIC` startup catalogs and dynamically
    /// registered `geoparquet_url` catalogs) so file replacements, partition updates, remote TTL
    /// expiry, and `POST /admin/clear-cache` take effect cleanly.
    pub async fn resolve_catalog(
        &self,
        name: &str,
    ) -> Result<Option<Arc<dyn SceneCatalog>>, EngineError> {
        Ok(self.resolve_catalog_with_dtype(name).await?.map(|(catalog, _)| catalog))
    }

    pub(crate) async fn resolve_catalog_with_dtype(
        &self,
        name: &str,
    ) -> Result<Option<(Arc<dyn SceneCatalog>, Option<cogzilla_tiler::deps::raster::SampleType>)>, EngineError> {
        let entry = self
            .catalogs
            .get(name)
            .map(|e| (Arc::clone(&e.catalog), e.source.clone(), e.generation, e.output_dtype));
        let Some((catalog, source, generation, output_dtype)) = entry else {
            return Ok(None);
        };
        let catalog = match source {
            Some(NamedCatalogSource::Geoparquet { url, opts }) => {
                let cat = cogzilla_tiler::mosaic::catalog_ops::resolve_geoparquet_catalog_cached(
                    &self.geoparquet_cache,
                    &self.store,
                    &url,
                    opts,
                )
                .await?;
                let cat = cat as Arc<dyn SceneCatalog>;
                if !Arc::ptr_eq(&catalog, &cat) {
                    self.publish_refreshed_catalog(name, generation, &cat);
                }
                cat
            }
            Some(NamedCatalogSource::Json { uri, cached }) => {
                self.resolve_json_catalog_cached(name, &uri, &cached, generation).await?
            }
            None => catalog,
        };
        Ok(Some((catalog, output_dtype)))
    }

    async fn resolve_json_catalog_cached(
        &self,
        name: &str,
        uri: &str,
        cached: &Arc<tokio::sync::RwLock<JsonCatalogCacheEntry>>,
        expected_generation: u64,
    ) -> Result<Arc<dyn SceneCatalog>, EngineError> {
        let is_entry_fresh = |entry: &JsonCatalogCacheEntry, cur_epoch: u64| -> bool {
            if entry.cache_epoch != cur_epoch {
                return false;
            }
            match &entry.validator {
                JsonCatalogValidator::Local(prev) => {
                    local_file_stamp(uri).is_some_and(|cur| cur == *prev)
                }
                JsonCatalogValidator::Remote { fetched_at, .. } => {
                    let ttl = self.store.remote_cache_ttl();
                    !ttl.is_zero() && fetched_at.elapsed() < ttl
                }
            }
        };

        let cur_epoch = self.json_catalog_cache_epoch.load(Ordering::Acquire);
        {
            let guard = cached.read().await;
            if is_entry_fresh(&guard, cur_epoch) {
                return Ok(Arc::clone(&guard.catalog));
            }
        }

        let mut guard = cached.write().await;
        let cur_epoch = self.json_catalog_cache_epoch.load(Ordering::Acquire);
        if is_entry_fresh(&guard, cur_epoch) {
            return Ok(Arc::clone(&guard.catalog));
        }

        let pre_stamp = local_file_stamp(uri);
        let prev_remote_validator = if pre_stamp.is_none() && guard.cache_epoch == cur_epoch {
            match &guard.validator {
                JsonCatalogValidator::Remote { validator, .. } => validator.as_ref(),
                JsonCatalogValidator::Local(_) => None,
            }
        } else {
            None
        };

        match self
            .store
            .fetch_uri_bytes_conditional(uri, MAX_NAMED_JSON_CATALOG_BYTES, prev_remote_validator)
            .await?
        {
            cogzilla_tiler::deps::io::ConditionalBytes::NotModified => {
                let existing_validator = match &guard.validator {
                    JsonCatalogValidator::Remote { validator, .. } => validator.clone(),
                    JsonCatalogValidator::Local(_) => None,
                };
                guard.validator = JsonCatalogValidator::Remote {
                    fetched_at: Instant::now(),
                    validator: existing_validator,
                };
                guard.cache_epoch = cur_epoch;
                Ok(Arc::clone(&guard.catalog))
            }
            cogzilla_tiler::deps::io::ConditionalBytes::Modified { bytes, validator } => {
                let new_cat = parse_json_catalog_bytes(&bytes, uri).map_err(catalog_err_to_engine)?;
                guard.validator = match pre_stamp {
                    Some(stamp) => JsonCatalogValidator::Local(stamp),
                    None => JsonCatalogValidator::Remote {
                        fetched_at: Instant::now(),
                        validator,
                    },
                };
                guard.cache_epoch = cur_epoch;
                guard.catalog = Arc::clone(&new_cat);
                self.publish_refreshed_catalog(name, expected_generation, &new_cat);
                Ok(new_cat)
            }
        }
    }

    fn publish_refreshed_catalog(
        &self,
        name: &str,
        expected_generation: u64,
        catalog: &Arc<dyn SceneCatalog>,
    ) {
        // Commit the refreshed catalog only if this exact registration generation still
        // owns `name` so a concurrent delete/replace cannot be resurrected or overwritten (#1631).
        let displaced = {
            let _reg = self
                .catalog_registry_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(mut entry) = self.catalogs.get_mut(name)
                && entry.generation == expected_generation
            {
                Some(std::mem::replace(&mut entry.catalog, Arc::clone(catalog)))
            } else {
                None
            }
        };
        drop(displaced);
    }

    /// Look up this engine's cached MosaicJSON content hash for `uri` without scanning other
    /// engines' caches (#1631).
    #[cfg(test)]
    pub(crate) fn mosaicjson_source_hash(&self, uri: &str) -> Option<u64> {
        self.mosaicjson_cache.get(uri).map(|e| e.content_hash)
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
        for p in paths {
            let cog = self.store.open_local_cog_for_path(p.as_ref())?;
            let _ = self.get_or_build_crs(&cog)?;
            cogs.push(cog);
        }
        // Hold the scene entry across publication so freshness checks see one registration.
        let mut scene = self.scenes.entry(name_str).or_default();
        for (i, cog) in cogs.iter().enumerate() {
            self.store.register_opened_local(format!("{}__band{i}", scene.key()), cog);
        }
        *scene = cogs.clone();
        Ok(cogs)
    }

    pub fn get_scene(&self, name: &str) -> Option<Vec<Arc<OpenedCog>>> {
        self.scenes.get(name).map(|v| v.clone())
    }

    /// Look up a registered multi-COG scene and validate each band's local `stat(len, mtime, inode)`
    /// freshness. If any band changed on disk, reopens it, rebuilds its CRS model, and updates the
    /// scene entry in place so stale or mixed blocks are never served.
    pub fn get_scene_fresh(&self, name: &str) -> Result<Option<Vec<Arc<OpenedCog>>>, EngineError> {
        let Some(existing) = self.scenes.get(name).map(|v| v.clone()) else {
            return Ok(None);
        };
        let mut updated = Vec::with_capacity(existing.len());
        let mut changed = false;
        for (i, prev) in existing.iter().enumerate() {
            let key = format!("{name}__band{i}");
            let fresh = match self.store.get_registered_fresh(&key)? {
                Some(cog) => cog,
                None => return Ok(None),
            };
            if fresh.id != prev.id {
                let _ = self.get_or_build_crs(&fresh)?;
                changed = true;
            }
            updated.push(fresh);
        }
        if changed && let Some(mut cur) = self.scenes.get_mut(name)
            && cur.len() == existing.len()
            && cur.iter().zip(&existing).all(|(a, b)| a.id == b.id)
        {
            *cur = updated.clone();
        }
        Ok(Some(updated))
    }

    pub fn get_or_build_crs(&self, cog: &OpenedCog) -> Result<CrsModel, EngineError> {
        self.tiler.get_or_build_crs(cog)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_stac_item() -> Arc<crate::stac::StacItem> {
        let val = serde_json::json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": "test-item",
            "geometry": null,
            "properties": {},
            "assets": {}
        });
        Arc::new(crate::stac::stac_item_from_json(&val, "https://example.com/item.json"))
    }

    fn dummy_mosaicjson() -> Arc<MosaicJsonCatalog> {
        Arc::new(
            MosaicJsonCatalog::from_json_str(
                r#"{"mosaicjson":"0.0.2","version":"1.0.0","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"bounds":[-180,-85,180,85],"tiles":{"0":["a.tif"]}}"#,
            )
            .expect("valid dummy MosaicJSON"),
        )
    }

    #[test]
    fn bounded_doc_cache_evicts_cold_entries_without_wiping_hot_entries() {
        let cache = BoundedDocCache::<u32>::new(400);

        cache.insert("k1".into(), 1, 100);
        cache.insert("k2".into(), 2, 100);
        cache.insert("k3".into(), 3, 100);
        cache.insert("k4".into(), 4, 100);
        assert_eq!(cache.len(), 4);
        assert_eq!(cache.current_bytes(), 400);

        // Touch k1 so it is hotter than k2/k3/k4 before triggering eviction.
        assert_eq!(cache.get("k1"), Some(1));

        // Inserting k5 exceeds the 400-byte budget and must evict cold entries (not wipe all).
        cache.insert("k5".into(), 5, 100);
        assert!(
            cache.current_bytes() <= cache.max_bytes(),
            "cache exceeded budget: {} > {}",
            cache.current_bytes(),
            cache.max_bytes()
        );
        assert!(cache.len() >= 2, "eviction must not wipe the entire cache");
        assert_eq!(cache.get("k1"), Some(1), "hot entry k1 should survive eviction");
        assert_eq!(cache.get("k5"), Some(5), "newly inserted entry k5 should survive");
        assert_eq!(cache.get("k2"), None, "coldest entry k2 should be evicted");

        // Overwriting an existing key adjusts byte accounting cleanly.
        let bytes_before = cache.current_bytes();
        cache.insert("k1".into(), 11, 150);
        assert_eq!(cache.get("k1"), Some(11));
        assert!(cache.current_bytes() <= cache.max_bytes());
        assert_ne!(bytes_before, 0);

        // Inserting a single entry larger than max_bytes removes stale key and keeps accounting valid.
        cache.insert("k1".into(), 99, 500);
        assert_eq!(cache.get("k1"), None);
        assert!(cache.current_bytes() <= cache.max_bytes());

        // Clear resets length and byte accounting to zero.
        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.current_bytes(), 0);
    }

    #[test]
    fn tile_engine_clear_caches_clears_all_caches_including_zarr_and_resets_accounting() {
        let engine = TileEngine::with_store_and_tile_cache(
            Arc::new(CogStore::new(1024 * 1024)),
            1024 * 1024,
        );

        let item = dummy_stac_item();
        let mj = dummy_mosaicjson();
        let mj_uri = "file:///tmp/test-clear-caches-mosaic.json";

        engine.stac_cache.insert("stac-1".into(), Arc::clone(&item));
        engine
            .tiler
            .catalog_caches
            .stac_cache
            .insert("tiler-stac-1".into(), Arc::clone(&item));
        engine
            .tiler
            .catalog_caches
            .mosaicjson_cache
            .insert("tiler-mj-1".into(), Arc::clone(&mj));
        engine.mosaicjson_cache.insert(
            mj_uri.into(),
            MosaicJsonCacheEntry {
                catalog: Arc::clone(&mj),
                validator: MosaicJsonValidator::Remote {
                    fetched_at: Instant::now(),
                },
                content_hash: 0xdead_beef,
            },
            256,
        );
        engine
            .tiler
            .zarr_caches
            .refs
            .insert("ref-key".into(), "snap-1".into(), true);
        engine
            .tiler
            .zarr_caches
            .remote_chunks
            .put(Arc::from("s3://bucket/chunk0"), bytes::Bytes::from_static(b"0123456789abcdef"));
        engine.tiler.zarr_caches.shard_indexes.put(
            Arc::from("s3://bucket/shard0"),
            bytes::Bytes::from_static(b"shard-index-bytes"),
            1024,
        );

        assert_eq!(engine.stac_cache.len(), 1);
        assert_eq!(engine.mosaicjson_cache.len(), 1);
        assert_eq!(engine.mosaicjson_cache.current_bytes(), 256);
        assert_eq!(engine.mosaicjson_source_hash(mj_uri), Some(0xdead_beef));
        assert_eq!(engine.tiler.catalog_caches.stac_cache.len(), 1);
        assert_eq!(engine.tiler.catalog_caches.mosaicjson_cache.len(), 1);
        assert!(engine.tiler.zarr_caches.stats().remote_chunk_cache_bytes > 0);
        assert!(engine.tiler.zarr_caches.stats().shard_index_cache_bytes > 0);

        engine.clear_caches();

        assert!(engine.stac_cache.is_empty());
        assert!(engine.mosaicjson_cache.is_empty());
        assert_eq!(engine.mosaicjson_cache.current_bytes(), 0);
        assert_eq!(engine.mosaicjson_source_hash(mj_uri), None);
        assert!(engine.geoparquet_cache.is_empty());
        assert!(engine.tiler.catalog_caches.stac_cache.is_empty());
        assert!(engine.tiler.catalog_caches.mosaicjson_cache.is_empty());
        assert!(engine.tiler.catalog_caches.geoparquet_cache.is_empty());
        assert_eq!(engine.tile_cache.current_bytes(), 0);
        let zstats = engine.tiler.zarr_caches.stats();
        assert_eq!(zstats.hierarchy_cache_entries, 0);
        assert_eq!(zstats.remote_chunk_cache_bytes, 0);
        assert_eq!(zstats.shard_index_cache_bytes, 0);
    }

    #[test]
    fn tile_engine_routes_http_zarr_bridge_to_tiler_zarr_caches() {
        let store_a = Arc::new(CogStore::new(1024 * 1024));
        let engine_a = TileEngine::with_store(Arc::clone(&store_a));
        let store_b = Arc::new(CogStore::new(1024 * 1024));
        let engine_b = TileEngine::with_store(Arc::clone(&store_b));

        let resolved_a = crate::http::zarr::zarr_caches_for_store(&store_a);
        let resolved_b = crate::http::zarr::zarr_caches_for_store(&store_b);
        assert!(
            Arc::ptr_eq(&resolved_a, &engine_a.tiler.zarr_caches),
            "HTTP Zarr bridge must share engine.tiler.zarr_caches instead of allocating a duplicate"
        );
        assert!(Arc::ptr_eq(&resolved_b, &engine_b.tiler.zarr_caches));
        assert!(!Arc::ptr_eq(&resolved_a, &resolved_b));

        // Keep the old Arc<ZarrCaches> alive across drop(engine_a) so the allocator cannot reuse
        // its address when zarr_caches_for_store falls back to a fresh unshared ZarrCaches.
        let old_caches = Arc::clone(&engine_a.tiler.zarr_caches);
        drop(resolved_a);
        drop(engine_a);

        // After dropping TileEngine, the weak registry entry is cleaned up.
        let after_drop = crate::http::zarr::zarr_caches_for_store(&store_a);
        assert!(!Arc::ptr_eq(&after_drop, &old_caches));
    }

    #[tokio::test]
    async fn async_catalog_refresh_does_not_resurrect_deleted_or_overwrite_replaced_1631() {
        use std::time::Duration;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::sync::Notify;

        let body_v1 = r#"{"mosaicjson":"0.0.2","version":"1.0.0","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"bounds":[-180,-85,180,85],"tiles":{"0":["https://example.com/v1.tif"]}}"#;
        let body_v2 = r#"{"mosaicjson":"0.0.2","version":"1.0.0","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"bounds":[-180,-85,180,85],"tiles":{"0":["https://example.com/v2.tif"]}}"#;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let uri = format!("http://{addr}/catalog.json");

        let pause_next = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let fetch_started = Arc::new(Notify::new());
        let release_fetch = Arc::new(Notify::new());
        let serve_v2 = Arc::new(std::sync::atomic::AtomicBool::new(false));

        let server = {
            let pause_next = Arc::clone(&pause_next);
            let fetch_started = Arc::clone(&fetch_started);
            let release_fetch = Arc::clone(&release_fetch);
            let serve_v2 = Arc::clone(&serve_v2);
            tokio::spawn(async move {
                loop {
                    let Ok((mut stream, _)) = listener.accept().await else {
                        break;
                    };
                    let mut buf = [0u8; 4096];
                    let _ = stream.read(&mut buf).await;
                    if pause_next.swap(false, Ordering::AcqRel) {
                        fetch_started.notify_one();
                        release_fetch.notified().await;
                    }
                    let body = if serve_v2.load(Ordering::Acquire) {
                        body_v2
                    } else {
                        body_v1
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                    let _ = stream.shutdown().await;
                }
            })
        };

        let engine = Arc::new(
            TileEngine::new(1024 * 1024).with_allow_overwrite_startup_mosaics(true),
        );

        // Case 1: Deleting a catalog while an async refresh is in flight must not resurrect it.
        engine
            .register_startup_json_catalog("live", uri.clone())
            .await
            .unwrap();
        assert!(engine.get_catalog("live").is_some());
        assert!(engine.is_startup_mosaic("live"));

        engine.clear_caches();
        serve_v2.store(true, Ordering::Release);
        pause_next.store(true, Ordering::Release);

        let refresh_task = {
            let eng = Arc::clone(&engine);
            tokio::spawn(async move { eng.resolve_catalog("live").await })
        };
        tokio::time::timeout(Duration::from_secs(10), fetch_started.notified())
            .await
            .expect("refresh fetch did not start within 10s");

        assert!(engine.unregister_dynamic_catalog("live").unwrap());
        assert!(engine.get_catalog("live").is_none());
        assert!(!engine.is_startup_mosaic("live"));

        release_fetch.notify_one();
        let _ = refresh_task.await.unwrap().unwrap();

        assert!(
            engine.get_catalog("live").is_none(),
            "in-flight async refresh must not resurrect a deleted catalog"
        );
        assert!(engine.resolve_catalog("live").await.unwrap().is_none());
        assert_eq!(engine.catalog_count(), 0);

        // Case 2: Replacing a catalog while an async refresh is in flight must not overwrite the
        // newer registration.
        serve_v2.store(false, Ordering::Release);
        engine
            .register_startup_json_catalog("live", uri.clone())
            .await
            .unwrap();
        engine.clear_caches();
        serve_v2.store(true, Ordering::Release);
        pause_next.store(true, Ordering::Release);

        let refresh_task = {
            let eng = Arc::clone(&engine);
            tokio::spawn(async move { eng.resolve_catalog("live").await })
        };
        tokio::time::timeout(Duration::from_secs(10), fetch_started.notified())
            .await
            .expect("replacement refresh fetch did not start within 10s");

        let replacement: Arc<dyn SceneCatalog> = dummy_mosaicjson();
        assert!(
            engine
                .register_dynamic_catalog("live".into(), Arc::clone(&replacement), 128)
                .unwrap()
        );
        assert_eq!(engine.registered_mosaic_bytes(), 128);

        release_fetch.notify_one();
        let _ = refresh_task.await.unwrap().unwrap();

        let current = engine.get_catalog("live").expect("replacement must remain registered");
        assert!(
            Arc::ptr_eq(&current, &replacement),
            "in-flight async refresh must not overwrite a concurrently replaced catalog"
        );
        let resolved = engine
            .resolve_catalog("live")
            .await
            .unwrap()
            .expect("replacement must remain resolvable");
        assert!(Arc::ptr_eq(&resolved, &replacement));
        assert_eq!(engine.registered_mosaic_bytes(), 128);

        server.abort();
    }
}
