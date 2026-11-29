//! `/pmtiles/*` cloud-native Raster & Terrain PMTiles v3 router.
//!
//! Shares `cogzilla-io`'s `CogStore` (SSRF allowlist, cloud auth, AIMD limiter, range fetching,
//! TTL validator freshness), routes zero-decode raw PNG/JPEG/WebP fast paths when no styling or
//! analytics override is requested, and decodes Terrarium / Terrain-RGB or raster tiles through
//! `cogzilla-codec` into `BandSource` + `cogzilla-kernel` / `cogzilla-gpu` (with up-to-3×3
//! neighbor halo for seamless `hillshade` / `slope` / `aspect` / `contours` / resampling).

use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use bytes::Bytes;
use cogzilla_codec::{
    BandData, DecodedBand, DecodedTile, ImageFormatHint, TerrainEncoding, decode_raster_tile,
    decode_terrain_tile,
};
use cogzilla_io::{ByteBudget, CogSource, EvictTarget, IoError, RemoteValidator};
use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormap, ExprProgram, OutputFormat,
    ResampleMode, RgbStyle, SingleBandStyle, apply_continuous_alpha_to_rgba, eval_dem_stencil,
    has_intermediate_alpha, render_bandmath1, render_bandmath2, render_bandmath3,
    render_dem_algorithm, render_expr_vm, render_rgb_bands, render_sar_rgb, render_single_band,
    render_terrain_tile, sample_general, wrap_raw_f32_as_npy_with_mask,
};
use cogzilla_pmtiles::{
    Compression, DirEntry, DirLookup, MAX_DECOMPRESSED_DIR_BYTES, MAX_LEAF_DEPTH,
    MAX_METADATA_BYTES, PmTilesError, PmTilesHeader, PmTilesMetadata, SPECULATIVE_OPEN_BYTES,
    TileType, lookup_entry, parse_directory, terrain_encoding_name, zxy_to_tile_id,
};
use cogzilla_proj::mercator::lonlat_deg_to_mercator;
use cogzilla_proj::{CoordPlan, TileCoord, tile_bounds_3857};
use cogzilla_raster::SampleType;
use dashmap::DashMap;
use futures_util::future::join_all;
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CACHE_CONTROL, CONTENT_TYPE, ETAG, HeaderValue};
use hyper::{Method, Response, StatusCode};
use serde_json::{Value, json};

use crate::engine::{BandRequest, EngineError, TileEngine, run_cpu_render};
use crate::stats::{build_map_html, build_wmts_capabilities, encode_rgba_output};
use super::html::append_vary_accept;
use super::query::{ParsedQuery, PmTilesParams};
use super::{
    GEOTIFF_CONTENT_TYPE, apply_point_filters, apply_tilejson_overrides, attach_tile_geo_headers,
    build_band_request, cache_control_header, etag_matches, geotiff_render_format,
    json_error_resp, parse_ext_format, parse_point_coord, parse_u8_like, parse_u32_like,
    parse_y_scale_ext, percent_decode, plain_resp, reproject_wgs84_bounds, wrap_geotiff_fmt,
};

const MAX_PMTILES_TILE_BYTES: usize = 32 * 1024 * 1024;
const MAX_LEAF_DIR_CACHE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_DECODED_TILE_CACHE_BYTES: u64 = 64 * 1024 * 1024;

// ============================================================================
// Telemetry & Prometheus Metrics
// ============================================================================

struct PmTilesMetrics {
    archives_opened: AtomicU64,
    leaf_dir_fetches: AtomicU64,
    tiles_fetched: AtomicU64,
    passthrough_hits: AtomicU64,
    tile_holes: AtomicU64,
    bytes_decoded: AtomicU64,
}

static PMTILES_METRICS: PmTilesMetrics = PmTilesMetrics {
    archives_opened: AtomicU64::new(0),
    leaf_dir_fetches: AtomicU64::new(0),
    tiles_fetched: AtomicU64::new(0),
    passthrough_hits: AtomicU64::new(0),
    tile_holes: AtomicU64::new(0),
    bytes_decoded: AtomicU64::new(0),
};

pub(crate) fn pmtiles_stats_json() -> Value {
    json!({
        "archives_opened": PMTILES_METRICS.archives_opened.load(Ordering::Relaxed),
        "leaf_dir_fetches": PMTILES_METRICS.leaf_dir_fetches.load(Ordering::Relaxed),
        "tiles_fetched": PMTILES_METRICS.tiles_fetched.load(Ordering::Relaxed),
        "passthrough_hits": PMTILES_METRICS.passthrough_hits.load(Ordering::Relaxed),
        "tile_holes": PMTILES_METRICS.tile_holes.load(Ordering::Relaxed),
        "bytes_decoded": PMTILES_METRICS.bytes_decoded.load(Ordering::Relaxed),
        "archive_cache_entries": pmtiles_archive_cache().len(),
        "leaf_dir_cache_bytes": pmtiles_leaf_dir_cache().current_bytes(),
        "decoded_tile_cache_bytes": pmtiles_decoded_tile_cache().current_bytes(),
    })
}

pub(crate) fn append_pmtiles_metrics(out: &mut String) {
    let _ = writeln!(out, "# HELP cogzilla_pmtiles_archives_opened_total Total PMTiles archives opened.");
    let _ = writeln!(out, "# TYPE cogzilla_pmtiles_archives_opened_total counter");
    let _ = writeln!(
        out,
        "cogzilla_pmtiles_archives_opened_total {}",
        PMTILES_METRICS.archives_opened.load(Ordering::Relaxed)
    );
    let _ = writeln!(out, "# HELP cogzilla_pmtiles_leaf_dir_fetches_total Total PMTiles leaf directory fetches.");
    let _ = writeln!(out, "# TYPE cogzilla_pmtiles_leaf_dir_fetches_total counter");
    let _ = writeln!(
        out,
        "cogzilla_pmtiles_leaf_dir_fetches_total {}",
        PMTILES_METRICS.leaf_dir_fetches.load(Ordering::Relaxed)
    );
    let _ = writeln!(out, "# HELP cogzilla_pmtiles_tiles_fetched_total Total PMTiles tiles fetched.");
    let _ = writeln!(out, "# TYPE cogzilla_pmtiles_tiles_fetched_total counter");
    let _ = writeln!(
        out,
        "cogzilla_pmtiles_tiles_fetched_total {}",
        PMTILES_METRICS.tiles_fetched.load(Ordering::Relaxed)
    );
    let _ = writeln!(out, "# HELP cogzilla_pmtiles_passthrough_hits_total Zero-decode PMTiles pass-through tiles.");
    let _ = writeln!(out, "# TYPE cogzilla_pmtiles_passthrough_hits_total counter");
    let _ = writeln!(
        out,
        "cogzilla_pmtiles_passthrough_hits_total {}",
        PMTILES_METRICS.passthrough_hits.load(Ordering::Relaxed)
    );
    let _ = writeln!(out, "# HELP cogzilla_pmtiles_tile_holes_total Missing sparse interior PMTiles tiles (204).");
    let _ = writeln!(out, "# TYPE cogzilla_pmtiles_tile_holes_total counter");
    let _ = writeln!(
        out,
        "cogzilla_pmtiles_tile_holes_total {}",
        PMTILES_METRICS.tile_holes.load(Ordering::Relaxed)
    );
    let _ = writeln!(out, "# HELP cogzilla_pmtiles_bytes_decoded_total Resident bytes decoded from PMTiles tiles.");
    let _ = writeln!(out, "# TYPE cogzilla_pmtiles_bytes_decoded_total counter");
    let _ = writeln!(
        out,
        "cogzilla_pmtiles_bytes_decoded_total {}",
        PMTILES_METRICS.bytes_decoded.load(Ordering::Relaxed)
    );
    let _ = writeln!(out, "# HELP cogzilla_pmtiles_archive_cache_entries Cached opened PMTiles archives.");
    let _ = writeln!(out, "# TYPE cogzilla_pmtiles_archive_cache_entries gauge");
    let _ = writeln!(
        out,
        "cogzilla_pmtiles_archive_cache_entries {}",
        pmtiles_archive_cache().len()
    );
    let _ = writeln!(out, "# HELP cogzilla_pmtiles_leaf_dir_cache_bytes Resident bytes in the PMTiles leaf directory cache.");
    let _ = writeln!(out, "# TYPE cogzilla_pmtiles_leaf_dir_cache_bytes gauge");
    let _ = writeln!(
        out,
        "cogzilla_pmtiles_leaf_dir_cache_bytes {}",
        pmtiles_leaf_dir_cache().current_bytes()
    );
    let _ = writeln!(out, "# HELP cogzilla_pmtiles_decoded_tile_cache_bytes Resident bytes in the PMTiles decoded tile cache.");
    let _ = writeln!(out, "# TYPE cogzilla_pmtiles_decoded_tile_cache_bytes gauge");
    let _ = writeln!(
        out,
        "cogzilla_pmtiles_decoded_tile_cache_bytes {}",
        pmtiles_decoded_tile_cache().current_bytes()
    );
}

// ============================================================================
// Semantic Error Mapping
// ============================================================================

#[derive(Debug)]
enum PmTilesRouteError {
    NoContent,
    BadRequest(String),
    NotFound(String),
    NotImplemented(String),
    BadGateway(String),
    Io(IoError),
}

impl From<IoError> for PmTilesRouteError {
    fn from(err: IoError) -> Self {
        Self::Io(err)
    }
}

impl From<PmTilesError> for PmTilesRouteError {
    fn from(err: PmTilesError) -> Self {
        match err {
            PmTilesError::UnsupportedCompression(_) => Self::NotImplemented(err.to_string()),
            PmTilesError::Decompress(_) => Self::BadGateway(err.to_string()),
            other => Self::BadRequest(other.to_string()),
        }
    }
}

impl From<cogzilla_codec::CodecError> for PmTilesRouteError {
    fn from(err: cogzilla_codec::CodecError) -> Self {
        Self::BadGateway(err.to_string())
    }
}

impl From<EngineError> for PmTilesRouteError {
    fn from(err: EngineError) -> Self {
        match err {
            EngineError::NoContent => Self::NoContent,
            EngineError::BadRequest(m) => Self::BadRequest(m),
            EngineError::NotFound(m) => Self::NotFound(m),
            EngineError::BadGateway(m) => Self::BadGateway(m),
            EngineError::Io(e) => Self::Io(e),
            EngineError::Shared(inner) => match inner.as_ref() {
                EngineError::NoContent => Self::NoContent,
                EngineError::BadRequest(m) => Self::BadRequest(m.clone()),
                EngineError::NotFound(m) => Self::NotFound(m.clone()),
                EngineError::BadGateway(m) => Self::BadGateway(m.clone()),
                EngineError::Io(e) => Self::Io(IoError::Shared(Arc::new(IoError::Fs(std::io::Error::other(e.to_string()))))),
                other => Self::BadRequest(other.to_string()),
            },
            other => Self::BadRequest(other.to_string()),
        }
    }
}

fn pmtiles_error_to_response(err: &PmTilesRouteError) -> super::Resp {
    match err {
        PmTilesRouteError::NoContent => Response::builder()
            .status(StatusCode::NO_CONTENT)
            .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
            .body(super::RespBody::empty())
            .unwrap(),
        PmTilesRouteError::BadRequest(msg) => json_error_resp(StatusCode::BAD_REQUEST, msg),
        PmTilesRouteError::NotFound(msg) => json_error_resp(StatusCode::NOT_FOUND, msg),
        PmTilesRouteError::NotImplemented(msg) => {
            let mut r = json_error_resp(StatusCode::NOT_IMPLEMENTED, msg);
            append_vary_accept(r.headers_mut());
            r
        }
        PmTilesRouteError::BadGateway(msg) => json_error_resp(StatusCode::BAD_GATEWAY, msg),
        PmTilesRouteError::Io(io_e) => super::error_to_http_response(&EngineError::Io(
            // Forward exact IoError classification (`403`, `404`, `504`, `502`).
            clone_io_error_for_engine(io_e),
        )),
    }
}

fn clone_io_error_for_engine(e: &IoError) -> IoError {
    match e.root() {
        IoError::Forbidden(u) => IoError::Forbidden(u.clone()),
        IoError::HttpStatus { status, url } => IoError::HttpStatus {
            status: *status,
            url: url.clone(),
        },
        IoError::InvalidUri(u) => IoError::InvalidUri(u.clone()),
        IoError::RangeNotSupported { url } => IoError::RangeNotSupported { url: url.clone() },
        IoError::SourceChanged { url } => IoError::SourceChanged { url: url.clone() },
        IoError::ResponseTooLarge { limit, actual } => IoError::ResponseTooLarge {
            limit: *limit,
            actual: *actual,
        },
        IoError::Fs(fs_e) if fs_e.kind() == std::io::ErrorKind::NotFound => {
            IoError::Fs(std::io::Error::new(std::io::ErrorKind::NotFound, fs_e.to_string()))
        }
        other => IoError::Fs(std::io::Error::other(other.to_string())),
    }
}

// ============================================================================
// Caches: Opened Archive Cache, Leaf Directory LRU, Decoded Tile LRU
// ============================================================================

#[cfg(unix)]
fn file_inode(meta: &std::fs::Metadata) -> u64 {
    use std::os::unix::fs::MetadataExt;
    meta.ino()
}

#[cfg(not(unix))]
fn file_inode(_meta: &std::fs::Metadata) -> u64 {
    0
}

enum PmTilesFreshness {
    Local {
        path: PathBuf,
        len: u64,
        mtime: Option<std::time::SystemTime>,
        inode: u64,
    },
    Remote {
        validator: RemoteValidator,
        opened_at: Instant,
        last_checked_ms: AtomicU64,
        revalidate_lock: tokio::sync::Mutex<()>,
    },
    Cloud,
}

struct OpenedPmTiles {
    url: String,
    source: CogSource,
    header: PmTilesHeader,
    root_dir: Vec<DirEntry>,
    metadata: tokio::sync::OnceCell<Arc<PmTilesMetadata>>,
    validator: String,
    remote_validator: Option<RemoteValidator>,
    freshness: PmTilesFreshness,
    last_used: AtomicU64,
}

impl OpenedPmTiles {
    async fn fetch_range(&self, start: u64, end: u64) -> Result<Bytes, IoError> {
        Ok(self
            .source
            .fetch_range_with_meta(start, end, self.remote_validator.as_ref())
            .await?
            .bytes)
    }

    async fn metadata(&self) -> Result<Arc<PmTilesMetadata>, PmTilesRouteError> {
        let meta = self
            .metadata
            .get_or_try_init(|| async {
                let len = self.header.json_metadata_bytes;
                if len == 0 {
                    return Ok(Arc::new(PmTilesMetadata::default()));
                }
                if len > MAX_METADATA_BYTES as u64 {
                    return Err(PmTilesRouteError::BadRequest(format!(
                        "PMTiles metadata size {} exceeds {MAX_METADATA_BYTES} byte limit",
                        len
                    )));
                }
                let start = self.header.json_metadata_offset;
                let end = start.saturating_add(len);
                let raw = self.fetch_range(start, end).await?;
                if (raw.len() as u64) < len {
                    return Err(PmTilesRouteError::BadGateway(format!(
                        "PMTiles metadata truncated: expected {len} bytes, got {}",
                        raw.len()
                    )));
                }
                let parsed = PmTilesMetadata::from_compressed(
                    &raw[..len as usize],
                    self.header.internal_compression,
                )?;
                Ok(Arc::new(parsed))
            })
            .await?;
        Ok(Arc::clone(meta))
    }
}

struct PmTilesArchiveCache {
    map: DashMap<String, Arc<OpenedPmTiles>, ahash::RandomState>,
    inflight: DashMap<String, Arc<tokio::sync::Mutex<()>>, ahash::RandomState>,
    budget: ByteBudget,
}

impl PmTilesArchiveCache {
    fn new() -> Self {
        Self {
            map: DashMap::with_hasher(ahash::RandomState::new()),
            inflight: DashMap::with_hasher(ahash::RandomState::new()),
            budget: ByteBudget::new(1024),
        }
    }

    fn len(&self) -> usize {
        self.map.len()
    }

    fn clear(&self) {
        self.map.clear();
        self.inflight.clear();
    }

    fn acquire_lock(&self, url: &str) -> Arc<tokio::sync::Mutex<()>> {
        self.inflight
            .entry(url.to_string())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone()
    }

    fn release_lock(&self, url: &str, lock: &Arc<tokio::sync::Mutex<()>>) {
        self.inflight
            .remove_if(url, |_, v| Arc::ptr_eq(v, lock) && Arc::strong_count(v) <= 2);
    }

    fn touch(&self, entry: &OpenedPmTiles) {
        entry.last_used.store(self.budget.touch(), Ordering::Relaxed);
    }

    fn insert_and_evict(&self, key: String, entry: Arc<OpenedPmTiles>, max_entries: usize) {
        self.map.insert(key, entry);
        let limit = max_entries.max(1) as u64;
        if (self.map.len() as u64) > limit {
            self.budget.evict_to_limit(self, limit);
        }
    }
}

impl EvictTarget for PmTilesArchiveCache {
    type Key = String;

    fn current_usage(&self) -> Option<u64> {
        Some(self.map.len() as u64)
    }

    fn candidates(&self) -> Vec<(u64, Self::Key)> {
        self.map
            .iter()
            .map(|e| (e.value().last_used.load(Ordering::Relaxed), e.key().clone()))
            .collect()
    }

    fn remove_if_cold(&self, key: &Self::Key, expected_stamp: u64) -> Option<u64> {
        self.map
            .remove_if(key, |_, v| v.last_used.load(Ordering::Relaxed) == expected_stamp)
            .map(|_| 1)
    }

    fn remove_now(&self, key: &Self::Key) -> Option<u64> {
        self.map.remove(key).map(|_| 1)
    }
}

fn pmtiles_archive_cache() -> &'static PmTilesArchiveCache {
    static CACHE: OnceLock<PmTilesArchiveCache> = OnceLock::new();
    CACHE.get_or_init(PmTilesArchiveCache::new)
}

struct LeafDirEntry {
    entries: Arc<Vec<DirEntry>>,
    bytes: usize,
    last_used: AtomicU64,
}

struct PmTilesLeafDirCache {
    map: DashMap<Arc<str>, LeafDirEntry, ahash::RandomState>,
    inflight: DashMap<Arc<str>, Arc<tokio::sync::Mutex<()>>, ahash::RandomState>,
    budget: ByteBudget,
}

impl PmTilesLeafDirCache {
    fn new(max_bytes: u64) -> Self {
        Self {
            map: DashMap::with_hasher(ahash::RandomState::new()),
            inflight: DashMap::with_hasher(ahash::RandomState::new()),
            budget: ByteBudget::new(max_bytes),
        }
    }

    fn current_bytes(&self) -> u64 {
        self.budget.current_bytes_acquire()
    }

    fn get(&self, key: &str) -> Option<Arc<Vec<DirEntry>>> {
        let entry = self.map.get(key)?;
        self.budget.touch_hit(&entry.last_used);
        Some(Arc::clone(&entry.entries))
    }

    fn put(&self, key: Arc<str>, entries: Arc<Vec<DirEntry>>) {
        let bytes = entries.len() * std::mem::size_of::<DirEntry>() + key.len() + 64;
        if (bytes as u64) > self.budget.max_bytes() {
            return;
        }
        let mut now = self.budget.add(bytes as u64);
        let stamp = self.budget.touch();
        if let Some(old) = self.map.insert(
            key,
            LeafDirEntry {
                entries,
                bytes,
                last_used: AtomicU64::new(stamp),
            },
        ) {
            now = self.budget.sub(old.bytes as u64);
        }
        if now > self.budget.max_bytes() {
            self.budget.evict_to_budget(self);
        }
    }

    async fn get_or_fetch<F, Fut>(
        &self,
        key: &str,
        fetch: F,
    ) -> Result<Arc<Vec<DirEntry>>, PmTilesRouteError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Arc<Vec<DirEntry>>, PmTilesRouteError>>,
    {
        if let Some(hit) = self.get(key) {
            return Ok(hit);
        }
        let key_arc: Arc<str> = Arc::from(key);
        let lock = self
            .inflight
            .entry(key_arc.clone())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone();
        let _guard = lock.lock().await;
        if let Some(hit) = self.get(key) {
            drop(_guard);
            self.inflight
                .remove_if(&key_arc, |_, v| Arc::ptr_eq(v, &lock) && Arc::strong_count(v) <= 2);
            return Ok(hit);
        }
        let res = fetch().await;
        if let Ok(ref entries) = res {
            self.put(key_arc.clone(), Arc::clone(entries));
        }
        drop(_guard);
        self.inflight
            .remove_if(&key_arc, |_, v| Arc::ptr_eq(v, &lock) && Arc::strong_count(v) <= 2);
        res
    }

    fn clear(&self) {
        let mut removed = 0u64;
        self.map.retain(|_, entry| {
            removed = removed.saturating_add(entry.bytes as u64);
            false
        });
        if removed > 0 {
            self.budget.sub(removed);
        }
        self.inflight.clear();
    }
}

impl EvictTarget for PmTilesLeafDirCache {
    type Key = Arc<str>;

    fn candidates(&self) -> Vec<(u64, Arc<str>)> {
        self.map
            .iter()
            .map(|e| (e.value().last_used.load(Ordering::Relaxed), e.key().clone()))
            .collect()
    }

    fn remove_if_cold(&self, key: &Arc<str>, expected_stamp: u64) -> Option<u64> {
        self.map
            .remove_if(key, |_, v| v.last_used.load(Ordering::Relaxed) == expected_stamp)
            .map(|(_, v)| v.bytes as u64)
    }

    fn remove_now(&self, key: &Arc<str>) -> Option<u64> {
        self.map.remove(key).map(|(_, v)| v.bytes as u64)
    }
}

fn pmtiles_leaf_dir_cache() -> &'static PmTilesLeafDirCache {
    static CACHE: OnceLock<PmTilesLeafDirCache> = OnceLock::new();
    CACHE.get_or_init(|| PmTilesLeafDirCache::new(MAX_LEAF_DIR_CACHE_BYTES))
}

#[derive(Clone)]
enum CachedDecodedTile {
    Elevation(Arc<DecodedBand>),
    Raster(Arc<DecodedTile>),
}

impl CachedDecodedTile {
    fn byte_len(&self) -> usize {
        match self {
            Self::Elevation(b) => b.data.byte_len(),
            Self::Raster(t) => t.bands.iter().map(|b| b.data.byte_len()).sum(),
        }
    }
}

struct DecodedTileEntry {
    tile: Option<CachedDecodedTile>,
    bytes: usize,
    last_used: AtomicU64,
}

struct PmTilesDecodedTileCache {
    map: DashMap<Arc<str>, DecodedTileEntry, ahash::RandomState>,
    inflight: DashMap<Arc<str>, Arc<tokio::sync::Mutex<()>>, ahash::RandomState>,
    budget: ByteBudget,
}

impl PmTilesDecodedTileCache {
    fn new(max_bytes: u64) -> Self {
        Self {
            map: DashMap::with_hasher(ahash::RandomState::new()),
            inflight: DashMap::with_hasher(ahash::RandomState::new()),
            budget: ByteBudget::new(max_bytes),
        }
    }

    fn current_bytes(&self) -> u64 {
        self.budget.current_bytes_acquire()
    }

    fn get(&self, key: &str) -> Option<Option<CachedDecodedTile>> {
        let entry = self.map.get(key)?;
        self.budget.touch_hit(&entry.last_used);
        Some(entry.tile.clone())
    }

    fn put(&self, key: Arc<str>, tile: Option<CachedDecodedTile>) {
        let bytes = tile.as_ref().map_or(0, CachedDecodedTile::byte_len) + key.len() + 64;
        if (bytes as u64) > self.budget.max_bytes() {
            return;
        }
        let mut now = self.budget.add(bytes as u64);
        let stamp = self.budget.touch();
        if let Some(old) = self.map.insert(
            key,
            DecodedTileEntry {
                tile,
                bytes,
                last_used: AtomicU64::new(stamp),
            },
        ) {
            now = self.budget.sub(old.bytes as u64);
        }
        if now > self.budget.max_bytes() {
            self.budget.evict_to_budget(self);
        }
    }

    async fn get_or_decode<F, Fut>(
        &self,
        key: &str,
        decode: F,
    ) -> Result<Option<CachedDecodedTile>, PmTilesRouteError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Option<CachedDecodedTile>, PmTilesRouteError>>,
    {
        if let Some(hit) = self.get(key) {
            return Ok(hit);
        }
        let key_arc: Arc<str> = Arc::from(key);
        let lock = self
            .inflight
            .entry(key_arc.clone())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone();
        let _guard = lock.lock().await;
        if let Some(hit) = self.get(key) {
            drop(_guard);
            self.inflight
                .remove_if(&key_arc, |_, v| Arc::ptr_eq(v, &lock) && Arc::strong_count(v) <= 2);
            return Ok(hit);
        }
        let res = decode().await;
        if let Ok(ref val) = res {
            self.put(key_arc.clone(), val.clone());
        }
        drop(_guard);
        self.inflight
            .remove_if(&key_arc, |_, v| Arc::ptr_eq(v, &lock) && Arc::strong_count(v) <= 2);
        res
    }

    fn clear(&self) {
        let mut removed = 0u64;
        self.map.retain(|_, entry| {
            removed = removed.saturating_add(entry.bytes as u64);
            false
        });
        if removed > 0 {
            self.budget.sub(removed);
        }
        self.inflight.clear();
    }
}

impl EvictTarget for PmTilesDecodedTileCache {
    type Key = Arc<str>;

    fn candidates(&self) -> Vec<(u64, Arc<str>)> {
        self.map
            .iter()
            .map(|e| (e.value().last_used.load(Ordering::Relaxed), e.key().clone()))
            .collect()
    }

    fn remove_if_cold(&self, key: &Arc<str>, expected_stamp: u64) -> Option<u64> {
        self.map
            .remove_if(key, |_, v| v.last_used.load(Ordering::Relaxed) == expected_stamp)
            .map(|(_, v)| v.bytes as u64)
    }

    fn remove_now(&self, key: &Arc<str>) -> Option<u64> {
        self.map.remove(key).map(|(_, v)| v.bytes as u64)
    }
}

fn pmtiles_decoded_tile_cache() -> &'static PmTilesDecodedTileCache {
    static CACHE: OnceLock<PmTilesDecodedTileCache> = OnceLock::new();
    CACHE.get_or_init(|| PmTilesDecodedTileCache::new(MAX_DECODED_TILE_CACHE_BYTES))
}

/// Flush all cached PMTiles archives, leaf directories, and decoded tiles (`POST /admin/clear-cache`).
pub(crate) fn clear_pmtiles_cache() {
    pmtiles_archive_cache().clear();
    pmtiles_leaf_dir_cache().clear();
    pmtiles_decoded_tile_cache().clear();
}

// ============================================================================
// Archive Open, Revalidation, Directory Lookup & Payload Fetch
// ============================================================================

fn ensure_supported_archive_header(header: &PmTilesHeader) -> Result<(), PmTilesRouteError> {
    if header.tile_type == TileType::Mvt {
        return Err(PmTilesRouteError::NotImplemented(
            "PMTiles archive contains MVT vector tiles; only raster and terrain PMTiles (PNG, JPEG, WebP) are supported".into(),
        ));
    }
    if matches!(header.tile_type, TileType::Unknown | TileType::Other(_)) {
        return Err(PmTilesRouteError::NotImplemented(format!(
            "unsupported PMTiles tile_type {:?}",
            header.tile_type
        )));
    }
    if matches!(header.internal_compression, Compression::Unknown | Compression::Other(_)) {
        return Err(PmTilesRouteError::NotImplemented(format!(
            "unsupported PMTiles internal_compression {:?}",
            header.internal_compression
        )));
    }
    if matches!(header.tile_compression, Compression::Unknown | Compression::Other(_)) {
        return Err(PmTilesRouteError::NotImplemented(format!(
            "unsupported PMTiles tile_compression {:?}",
            header.tile_compression
        )));
    }
    Ok(())
}

async fn is_cached_archive_fresh(
    io: &cogzilla_io::CogStore,
    entry: &OpenedPmTiles,
) -> Result<bool, PmTilesRouteError> {
    match &entry.freshness {
        PmTilesFreshness::Local {
            path,
            len,
            mtime,
            inode,
        } => {
            let meta = match std::fs::metadata(path) {
                Ok(m) => m,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    pmtiles_archive_cache().map.remove(&entry.url);
                    return Err(PmTilesRouteError::NotFound(entry.url.clone()));
                }
                Err(e) => return Err(PmTilesRouteError::Io(IoError::Fs(e))),
            };
            let unchanged = meta.len() == *len
                && meta.modified().ok() == *mtime
                && file_inode(&meta) == *inode;
            if !unchanged {
                pmtiles_archive_cache().map.remove(&entry.url);
            }
            Ok(unchanged)
        }
        PmTilesFreshness::Remote {
            validator,
            opened_at,
            last_checked_ms,
            revalidate_lock,
        } => {
            let ttl = io.remote_cache_ttl();
            let elapsed_ms = opened_at.elapsed().as_millis() as u64;
            if ttl > Duration::ZERO
                && elapsed_ms.saturating_sub(last_checked_ms.load(Ordering::Relaxed))
                    < (ttl.as_millis() as u64)
            {
                return Ok(true);
            }
            let _guard = revalidate_lock.lock().await;
            let elapsed_ms = opened_at.elapsed().as_millis() as u64;
            if ttl > Duration::ZERO
                && elapsed_ms.saturating_sub(last_checked_ms.load(Ordering::Relaxed))
                    < (ttl.as_millis() as u64)
            {
                return Ok(true);
            }
            if validator.etag.is_none() && validator.last_modified.is_none() {
                pmtiles_archive_cache().map.remove(&entry.url);
                return Ok(false);
            }
            match entry.source.revalidate_remote(validator).await {
                Ok(true) => {
                    last_checked_ms.store(opened_at.elapsed().as_millis() as u64, Ordering::Relaxed);
                    Ok(true)
                }
                Ok(false) => {
                    pmtiles_archive_cache().map.remove(&entry.url);
                    Ok(false)
                }
                Err(e) => {
                    pmtiles_archive_cache().map.remove(&entry.url);
                    Err(PmTilesRouteError::Io(e))
                }
            }
        }
        PmTilesFreshness::Cloud => Ok(true),
    }
}

async fn open_pmtiles(
    io: &cogzilla_io::CogStore,
    raw_url: &str,
) -> Result<Arc<OpenedPmTiles>, PmTilesRouteError> {
    let url = raw_url.trim();
    if url.is_empty() {
        return Err(PmTilesRouteError::BadRequest(
            "missing required query parameter 'url'".into(),
        ));
    }
    let cache = pmtiles_archive_cache();
    if let Some(existing) = cache.map.get(url).map(|e| Arc::clone(e.value()))
        && is_cached_archive_fresh(io, &existing).await?
    {
        cache.touch(&existing);
        ensure_supported_archive_header(&existing.header)?;
        return Ok(existing);
    }

    let lock = cache.acquire_lock(url);
    let _guard = lock.lock().await;
    if let Some(existing) = cache.map.get(url).map(|e| Arc::clone(e.value()))
        && is_cached_archive_fresh(io, &existing).await?
    {
        cache.touch(&existing);
        drop(_guard);
        cache.release_lock(url, &lock);
        ensure_supported_archive_header(&existing.header)?;
        return Ok(existing);
    }

        let opened_res: Result<Arc<OpenedPmTiles>, PmTilesRouteError> = async {
            let source = io.open_source(url)?;
            match &source {
                CogSource::LocalMmap { mmap } => {
                    let local_path = cogzilla_io::resolve_local_or_reject_scheme(url)?;
                    let meta = std::fs::metadata(local_path).map_err(IoError::Fs)?;
                    let header = PmTilesHeader::parse(mmap)?;
                    ensure_supported_archive_header(&header)?;
                    let root_end = header
                        .root_dir_offset
                        .checked_add(header.root_dir_bytes)
                        .and_then(|e| usize::try_from(e).ok())
                        .filter(|&e| e <= mmap.len())
                        .ok_or_else(|| {
                            PmTilesRouteError::BadRequest(
                                "PMTiles root directory extends past end of local file".into(),
                            )
                        })?;
                    let root_dir = parse_directory(
                        &mmap[header.root_dir_offset as usize..root_end],
                        header.internal_compression,
                    )?;
                    let cell = tokio::sync::OnceCell::new();
                    if header.json_metadata_bytes == 0 {
                        let _ = cell.set(Arc::new(PmTilesMetadata::default()));
                    } else if let Some(meta_end) = header
                        .json_metadata_offset
                        .checked_add(header.json_metadata_bytes)
                        .and_then(|e| usize::try_from(e).ok())
                        .filter(|&e| e <= mmap.len())
                    {
                        let md = PmTilesMetadata::from_compressed(
                            &mmap[header.json_metadata_offset as usize..meta_end],
                            header.internal_compression,
                        )?;
                        let _ = cell.set(Arc::new(md));
                    }
                    let mtime_ns = meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                        .map(|d| d.as_nanos())
                        .unwrap_or(0);
                    let validator = format!("fs:{}:{mtime_ns}:{}", meta.len(), file_inode(&meta));
                    let freshness = PmTilesFreshness::Local {
                        path: PathBuf::from(local_path),
                        len: meta.len(),
                        mtime: meta.modified().ok(),
                        inode: file_inode(&meta),
                    };
                    Ok(Arc::new(OpenedPmTiles {
                        url: url.to_string(),
                        source,
                        header,
                        root_dir,
                        metadata: cell,
                        validator,
                        remote_validator: None,
                        freshness,
                        last_used: AtomicU64::new(cache.budget.touch()),
                    }))
                }
                CogSource::RemoteHttp { .. }
                | CogSource::RemoteS3 { .. }
                | CogSource::RemoteGcs { .. }
                | CogSource::RemoteAzure { .. } => {
                    // Speculative 16 KiB single-GET archive open.
                    let first = source
                        .fetch_range_with_meta(0, SPECULATIVE_OPEN_BYTES, None)
                        .await?;
                    let rv = RemoteValidator {
                        etag: first.etag.clone(),
                        last_modified: first.last_modified.clone(),
                    };
                    let header = PmTilesHeader::parse(&first.bytes)?;
                    ensure_supported_archive_header(&header)?;
                    let root_end = header
                        .root_dir_offset
                        .checked_add(header.root_dir_bytes)
                        .ok_or_else(|| {
                            PmTilesRouteError::BadRequest("PMTiles root directory span overflow".into())
                        })?;
                    let root_bytes = if root_end <= first.bytes.len() as u64 {
                        first.bytes.slice(header.root_dir_offset as usize..root_end as usize)
                    } else {
                        if header.root_dir_bytes > MAX_DECOMPRESSED_DIR_BYTES as u64 {
                            return Err(PmTilesRouteError::BadRequest(
                                "PMTiles root directory exceeds maximum size limit".into(),
                            ));
                        }
                        let fetched = source
                            .fetch_range_with_meta(header.root_dir_offset, root_end, Some(&rv))
                            .await?
                            .bytes;
                        if (fetched.len() as u64) < header.root_dir_bytes {
                            return Err(PmTilesRouteError::BadGateway(
                                "PMTiles root directory read truncated".into(),
                            ));
                        }
                        fetched
                    };
                    let root_dir =
                        parse_directory(&root_bytes, header.internal_compression)?;

                    let cell = tokio::sync::OnceCell::new();
                    if header.json_metadata_bytes == 0 {
                        let _ = cell.set(Arc::new(PmTilesMetadata::default()));
                    } else if let Some(meta_end) = header
                        .json_metadata_offset
                        .checked_add(header.json_metadata_bytes)
                        .filter(|&e| e <= first.bytes.len() as u64)
                    {
                        let md = PmTilesMetadata::from_compressed(
                            &first.bytes[header.json_metadata_offset as usize..meta_end as usize],
                            header.internal_compression,
                        )?;
                        let _ = cell.set(Arc::new(md));
                    }

                    let open_gen = PMTILES_METRICS.archives_opened.load(Ordering::Relaxed) + 1;
                    let validator = if rv.etag.is_some() || rv.last_modified.is_some() {
                        format!(
                            "http:{}:{}:{}",
                            rv.etag.as_deref().unwrap_or(""),
                            rv.last_modified.as_deref().unwrap_or(""),
                            first.total_size.unwrap_or(0)
                        )
                    } else {
                        format!("remote:gen:{open_gen}")
                    };
                    let is_http = matches!(source, CogSource::RemoteHttp { .. });
                    let remote_validator = (rv.etag.is_some() || rv.last_modified.is_some()).then_some(rv.clone());
                    let freshness = if is_http {
                        PmTilesFreshness::Remote {
                            validator: rv,
                            opened_at: Instant::now(),
                            last_checked_ms: AtomicU64::new(0),
                            revalidate_lock: tokio::sync::Mutex::new(()),
                        }
                    } else {
                        PmTilesFreshness::Cloud
                    };
                    Ok(Arc::new(OpenedPmTiles {
                        url: url.to_string(),
                        source,
                        header,
                        root_dir,
                        metadata: cell,
                        validator,
                        remote_validator,
                        freshness,
                        last_used: AtomicU64::new(cache.budget.touch()),
                    }))
                }
            }
        }
        .await;

    match opened_res {
        Ok(arc) => {
            PMTILES_METRICS.archives_opened.fetch_add(1, Ordering::Relaxed);
            cache.insert_and_evict(url.to_string(), Arc::clone(&arc), io.max_open_uris());
            drop(_guard);
            cache.release_lock(url, &lock);
            Ok(arc)
        }
        Err(e) => {
            drop(_guard);
            cache.release_lock(url, &lock);
            Err(e)
        }
    }
}

async fn lookup_tile_byte_range(
    archive: &OpenedPmTiles,
    z: u8,
    x: u32,
    y: u32,
) -> Result<Option<(u64, u64)>, PmTilesRouteError> {
    let tid = zxy_to_tile_id(z, x, y)?;
    let mut cur_dir: Option<Arc<Vec<DirEntry>>> = None;
    for _depth in 0..MAX_LEAF_DEPTH {
        let entries: &[DirEntry] = match cur_dir {
            Some(ref arc) => arc.as_slice(),
            None => &archive.root_dir,
        };
        match lookup_entry(entries, tid) {
            DirLookup::Tile { offset, length } => {
                let abs_off = archive.header.tile_data_offset.checked_add(offset).ok_or_else(|| {
                    PmTilesRouteError::BadRequest("PMTiles tile offset overflow".into())
                })?;
                if length > MAX_PMTILES_TILE_BYTES as u64 {
                    return Err(PmTilesRouteError::BadRequest(format!(
                        "PMTiles tile length {length} exceeds {MAX_PMTILES_TILE_BYTES} byte limit"
                    )));
                }
                return Ok(Some((abs_off, length)));
            }
            DirLookup::Missing => return Ok(None),
            DirLookup::Leaf { offset, length } => {
                if length > MAX_DECOMPRESSED_DIR_BYTES as u64 {
                    return Err(PmTilesRouteError::BadRequest(format!(
                        "PMTiles leaf directory length {length} exceeds limit"
                    )));
                }
                let cache_key = format!("{}#{}@{offset}:{length}", archive.url, archive.validator);
                let leaf = pmtiles_leaf_dir_cache()
                    .get_or_fetch(&cache_key, || async {
                        let start = archive.header.leaf_dirs_offset.checked_add(offset).ok_or_else(|| {
                            PmTilesRouteError::BadRequest("PMTiles leaf directory offset overflow".into())
                        })?;
                        let end = start.checked_add(length).ok_or_else(|| {
                            PmTilesRouteError::BadRequest("PMTiles leaf directory end overflow".into())
                        })?;
                        let raw = archive.fetch_range(start, end).await?;
                        if (raw.len() as u64) < length {
                            return Err(PmTilesRouteError::BadGateway(format!(
                                "PMTiles leaf directory truncated: expected {length} bytes, got {}",
                                raw.len()
                            )));
                        }
                        PMTILES_METRICS.leaf_dir_fetches.fetch_add(1, Ordering::Relaxed);
                        let parsed = parse_directory(
                            &raw[..length as usize],
                            archive.header.internal_compression,
                        )?;
                        Ok(Arc::new(parsed))
                    })
                    .await?;
                cur_dir = Some(leaf);
            }
        }
    }
    Err(PmTilesRouteError::BadRequest(
        "PMTiles leaf directory depth exceeded maximum allowed nesting".into(),
    ))
}

async fn fetch_raw_tile_payload(
    archive: &OpenedPmTiles,
    abs_offset: u64,
    length: u64,
) -> Result<Bytes, PmTilesRouteError> {
    let end = abs_offset.checked_add(length).ok_or_else(|| {
        PmTilesRouteError::BadRequest("PMTiles tile byte range overflow".into())
    })?;
    let raw = archive.fetch_range(abs_offset, end).await?;
    if (raw.len() as u64) < length {
        return Err(PmTilesRouteError::BadGateway(format!(
            "PMTiles tile payload truncated: expected {length} bytes, got {}",
            raw.len()
        )));
    }
    PMTILES_METRICS.tiles_fetched.fetch_add(1, Ordering::Relaxed);
    Ok(raw.slice(..length as usize))
}

async fn fetch_uncompressed_tile_payload(
    archive: &OpenedPmTiles,
    abs_offset: u64,
    length: u64,
) -> Result<Bytes, PmTilesRouteError> {
    let raw = fetch_raw_tile_payload(archive, abs_offset, length).await?;
    if archive.header.tile_compression == Compression::None {
        return Ok(raw);
    }
    let dec = cogzilla_pmtiles::decompress_pmtiles_bytes(
        &raw,
        archive.header.tile_compression,
        MAX_PMTILES_TILE_BYTES,
    )?;
    Ok(Bytes::from(dec))
}

fn tile_type_image_hint(tile_type: TileType) -> Result<ImageFormatHint, PmTilesRouteError> {
    match tile_type {
        TileType::Png => Ok(ImageFormatHint::Png),
        TileType::Jpeg => Ok(ImageFormatHint::Jpeg),
        TileType::Webp => Ok(ImageFormatHint::Webp),
        TileType::Avif => Err(PmTilesRouteError::NotImplemented(
            "AVIF image decoding is not implemented; only PNG, JPEG, and WebP PMTiles support decoding and dynamic rendering".into(),
        )),
        other => Err(PmTilesRouteError::NotImplemented(format!(
            "unsupported PMTiles tile_type {other:?}"
        ))),
    }
}

async fn fetch_and_decode_elevation(
    archive: &OpenedPmTiles,
    z: u8,
    x: u32,
    y: u32,
    encoding: TerrainEncoding,
) -> Result<Option<Arc<DecodedBand>>, PmTilesRouteError> {
    if !archive.header.tile_within_bounds(z, x, y) {
        return Ok(None);
    }
    let hint = tile_type_image_hint(archive.header.tile_type)?;
    let enc_lbl = terrain_encoding_name(encoding);
    let cache_key = format!("elev:{enc_lbl}:{}#{}:{z}/{x}/{y}", archive.url, archive.validator);
    let cached = pmtiles_decoded_tile_cache()
        .get_or_decode(&cache_key, || async {
            let Some((off, len)) = lookup_tile_byte_range(archive, z, x, y).await? else {
                return Ok(None);
            };
            let bytes = fetch_uncompressed_tile_payload(archive, off, len).await?;
            let (_, _, band) = decode_terrain_tile(&bytes, hint, encoding)?;
            PMTILES_METRICS
                .bytes_decoded
                .fetch_add(band.data.byte_len() as u64, Ordering::Relaxed);
            Ok(Some(CachedDecodedTile::Elevation(Arc::new(band))))
        })
        .await?;
    Ok(cached.and_then(|c| match c {
        CachedDecodedTile::Elevation(b) => Some(b),
        CachedDecodedTile::Raster(_) => None,
    }))
}

async fn fetch_and_decode_raster(
    archive: &OpenedPmTiles,
    z: u8,
    x: u32,
    y: u32,
    apply_alpha_mask: bool,
) -> Result<Option<Arc<DecodedTile>>, PmTilesRouteError> {
    if !archive.header.tile_within_bounds(z, x, y) {
        return Ok(None);
    }
    let hint = tile_type_image_hint(archive.header.tile_type)?;
    let mask_tag = u8::from(apply_alpha_mask);
    let cache_key = format!("rast:{mask_tag}:{}#{}:{z}/{x}/{y}", archive.url, archive.validator);
    let cached = pmtiles_decoded_tile_cache()
        .get_or_decode(&cache_key, || async {
            let Some((off, len)) = lookup_tile_byte_range(archive, z, x, y).await? else {
                return Ok(None);
            };
            let bytes = fetch_uncompressed_tile_payload(archive, off, len).await?;
            let tile = decode_raster_tile(&bytes, hint, apply_alpha_mask)?;
            let byte_len: usize = tile.bands.iter().map(|b| b.data.byte_len()).sum();
            PMTILES_METRICS
                .bytes_decoded
                .fetch_add(byte_len as u64, Ordering::Relaxed);
            Ok(Some(CachedDecodedTile::Raster(Arc::new(tile))))
        })
        .await?;
    Ok(cached.and_then(|c| match c {
        CachedDecodedTile::Raster(t) => Some(t),
        CachedDecodedTile::Elevation(_) => None,
    }))
}

// ============================================================================
// HTTP Dispatcher
// ============================================================================

pub(super) async fn handle<B>(
    ctx: super::RequestCtx<'_>,
    method: Method,
    sub: &[&str],
    pq: ParsedQuery,
    pp: PmTilesParams,
    _req: hyper::Request<B>,
) -> super::Resp
where
    B: hyper::body::Body,
{
    let super::RequestCtx {
        engine,
        path,
        raw_query,
        host,
        forwarded_prefix: _,
        if_none_match,
        accept,
    } = ctx;
    if method != Method::GET {
        return super::method_not_allowed_resp("GET, HEAD");
    }
    if let Some(ref err_msg) = pp.encoding_error {
        return pmtiles_error_to_response(&PmTilesRouteError::BadRequest(err_msg.clone()));
    }
    let url = pq.urls.last().map(String::as_str).unwrap_or("");
    let res = match sub {
        ["info"] => handle_info(&engine.store, url, &pq, &pp, false).await,
        ["info.geojson"] => handle_info(&engine.store, url, &pq, &pp, true).await,
        ["bounds"] => handle_bounds(&engine.store, url, &pq).await,
        ["tilejson.json"] => handle_tilejson(&engine.store, url, "WebMercatorQuad", host, raw_query, &pq).await,
        [tms, "tilejson.json"] => handle_tilejson(&engine.store, url, tms, host, raw_query, &pq).await,
        ["layer.json"] => handle_layer_json(&engine.store, url, "WebMercatorQuad", host, raw_query, &pq).await,
        [tms, "layer.json"] => handle_layer_json(&engine.store, url, tms, host, raw_query, &pq).await,
        ["WMTSCapabilities.xml"] => {
            handle_wmts(&engine.store, url, "WebMercatorQuad", host, raw_query, &pq).await
        }
        [tms, "WMTSCapabilities.xml"] => handle_wmts(&engine.store, url, tms, host, raw_query, &pq).await,
        ["map.html"] => handle_map_html(&engine.store, url, "WebMercatorQuad", host, raw_query).await,
        [tms, "map.html"] => handle_map_html(&engine.store, url, tms, host, raw_query).await,
        ["tiles", zs, xs, ys] => {
            handle_tile(engine, url, path, "WebMercatorQuad", zs, xs, ys, &pq, &pp, accept, raw_query, if_none_match).await
        }
        ["tiles", tms, zs, xs, ys] => {
            handle_tile(engine, url, path, tms, zs, xs, ys, &pq, &pp, accept, raw_query, if_none_match).await
        }
        ["point", coords] => handle_point(&engine.store, url, &percent_decode(coords), &pq, &pp).await,
        _ => Err(PmTilesRouteError::NotFound(format!("unknown PMTiles route {path}"))),
    };
    match res {
        Ok(resp) => {
            if resp.status() == StatusCode::NOT_MODIFIED {
                engine.stats.http_304_not_modified.fetch_add(1, Ordering::Relaxed);
            }
            resp
        }
        Err(e) => pmtiles_error_to_response(&e),
    }
}

fn json_ok(val: &Value, content_type: &'static str) -> super::Resp {
    let body = serde_json::to_vec(val).unwrap_or_default();
    let mut resp = plain_resp(StatusCode::OK, Bytes::from(body), content_type);
    append_vary_accept(resp.headers_mut());
    resp
}

fn require_pmtiles_tms(tms_id: &str) -> Result<(), PmTilesRouteError> {
    if crate::tms::lookup_tms(tms_id).is_none() {
        return Err(PmTilesRouteError::BadRequest(format!(
            "tile matrix set '{tms_id}' is not supported (see /tileMatrixSets)"
        )));
    }
    if tms_id != "WebMercatorQuad" {
        return Err(PmTilesRouteError::BadRequest(format!(
            "PMTiles archives only support WebMercatorQuad, got '{tms_id}'"
        )));
    }
    Ok(())
}

async fn open_with_retry_once(
    io: &cogzilla_io::CogStore,
    url: &str,
) -> Result<Arc<OpenedPmTiles>, PmTilesRouteError> {
    open_pmtiles(io, url).await
}

fn is_source_changed(err: &PmTilesRouteError) -> bool {
    matches!(err, PmTilesRouteError::Io(e) if matches!(e.root(), IoError::SourceChanged { .. }))
}

async fn handle_info(
    io: &cogzilla_io::CogStore,
    url: &str,
    pq: &ParsedQuery,
    pp: &PmTilesParams,
    as_geojson: bool,
) -> Result<super::Resp, PmTilesRouteError> {
    let archive = open_with_retry_once(io, url).await?;
    let meta = archive.metadata().await?;
    let wgs84 = meta.bounds.unwrap_or_else(|| archive.header.wgs84_bounds());
    let (bounds, crs_uri) = if let Some((ref dst, dst_epsg)) = pq.bounds_crs {
        (
            reproject_wgs84_bounds(wgs84, dst)?,
            format!("http://www.opengis.net/def/crs/EPSG/0/{dst_epsg}"),
        )
    } else {
        (
            wgs84,
            "http://www.opengis.net/def/crs/EPSG/0/3857".to_string(),
        )
    };
    let terrain_enc = pp.terrain_encoding.or(meta.terrain_encoding);
    let mut info = json!({
        "bounds": bounds,
        "wgs84_bounds": wgs84,
        "center": meta.center.unwrap_or_else(|| archive.header.center()),
        "minzoom": archive.header.min_zoom,
        "maxzoom": archive.header.max_zoom,
        "tile_type": archive.header.tile_type.as_str(),
        "tile_compression": archive.header.tile_compression.as_str(),
        "internal_compression": archive.header.internal_compression.as_str(),
        "terrain_encoding": terrain_enc.map(terrain_encoding_name),
        "clustered": archive.header.clustered,
        "addressed_tiles_count": archive.header.addressed_tiles_count,
        "tile_entries_count": archive.header.tile_entries_count,
        "tile_contents_count": archive.header.tile_contents_count,
        "crs": crs_uri,
        "driver": "PMTiles",
        "metadata": meta.raw,
    });
    if let Some(ref name) = meta.name {
        info["name"] = json!(name);
    }
    if let Some(ref desc) = meta.description {
        info["description"] = json!(desc);
    }
    if let Some(ref attr) = meta.attribution {
        info["attribution"] = json!(attr);
    }
    if as_geojson {
        let [w, s, e, n] = wgs84;
        let gj = json!({
            "type": "Feature",
            "bbox": wgs84,
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]],
            },
            "properties": info,
        });
        Ok(json_ok(&gj, "application/geo+json"))
    } else {
        Ok(json_ok(&info, "application/json"))
    }
}

async fn handle_bounds(
    io: &cogzilla_io::CogStore,
    url: &str,
    pq: &ParsedQuery,
) -> Result<super::Resp, PmTilesRouteError> {
    let archive = open_with_retry_once(io, url).await?;
    let meta = archive.metadata().await?;
    let wgs84 = meta.bounds.unwrap_or_else(|| archive.header.wgs84_bounds());
    let bounds = if let Some((ref dst, _)) = pq.bounds_crs {
        reproject_wgs84_bounds(wgs84, dst)?
    } else {
        wgs84
    };
    Ok(json_ok(&json!({ "bounds": bounds }), "application/json"))
}

async fn handle_tilejson(
    io: &cogzilla_io::CogStore,
    url: &str,
    tms_id: &str,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
) -> Result<super::Resp, PmTilesRouteError> {
    require_pmtiles_tms(tms_id)?;
    let archive = open_with_retry_once(io, url).await?;
    let meta = archive.metadata().await?;
    let bounds = meta.bounds.unwrap_or_else(|| archive.header.wgs84_bounds());
    let center = meta.center.unwrap_or_else(|| archive.header.center());
    let mut tj = json!({
        "tilejson": "3.0.0",
        "name": meta.name.as_deref().unwrap_or(url),
        "version": "1.0.0",
        "scheme": "xyz",
        "tiles": [],
        "minzoom": archive.header.min_zoom,
        "maxzoom": archive.header.max_zoom,
        "bounds": bounds,
        "center": center,
    });
    if let Some(ref desc) = meta.description {
        tj["description"] = json!(desc);
    }
    if let Some(ref attr) = meta.attribution {
        tj["attribution"] = json!(attr);
    }
    apply_tilejson_overrides(&mut tj, pq, host, "pmtiles", tms_id, raw_query);
    Ok(json_ok(&tj, "application/json"))
}

async fn handle_layer_json(
    io: &cogzilla_io::CogStore,
    url: &str,
    tms_id: &str,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
) -> Result<super::Resp, PmTilesRouteError> {
    require_pmtiles_tms(tms_id)?;
    super::terrain::validate_terrain_params(pq).map_err(PmTilesRouteError::from)?;
    let tms_def = crate::tms::lookup_tms(tms_id).ok_or_else(|| {
        PmTilesRouteError::NotFound(format!("unknown TileMatrixSet '{tms_id}'"))
    })?;
    let archive = open_with_retry_once(io, url).await?;
    let meta = archive.metadata().await?;
    let bounds = meta.bounds.unwrap_or_else(|| archive.header.wgs84_bounds());
    let (minzoom, maxzoom) = super::resolve_zoom_range(
        archive.header.min_zoom,
        archive.header.max_zoom,
        pq.minzoom,
        pq.maxzoom,
    );
    let scheme = pq
        .terrain_scheme
        .unwrap_or(crate::stats::quantized_mesh::TerrainScheme::Tms);
    let filtered = crate::stats::quantized_mesh::filter_layer_json_query(raw_query, |k| {
        super::query_key(k).into_owned()
    });
    let doc = crate::stats::quantized_mesh::build_layer_json(
        host,
        "pmtiles",
        meta.name.as_deref().unwrap_or(url),
        tms_def,
        bounds,
        minzoom,
        maxzoom,
        scheme,
        minzoom,
        &filtered,
    );
    Ok(json_ok(&doc, "application/json"))
}

async fn handle_map_html(
    io: &cogzilla_io::CogStore,
    url: &str,
    tms_id: &str,
    host: &str,
    raw_query: &str,
) -> Result<super::Resp, PmTilesRouteError> {
    require_pmtiles_tms(tms_id)?;
    let _archive = open_with_retry_once(io, url).await?;
    let origin = if host.starts_with("http://") || host.starts_with("https://") {
        host.to_string()
    } else {
        format!("http://{host}")
    };
    let qs = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    let tj_url = format!("{origin}/pmtiles/{tms_id}/tilejson.json{qs}");
    let html = build_map_html(&tj_url);
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8"))
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
        .body(super::RespBody::Full(Full::new(Bytes::from(html))))
        .unwrap())
}

async fn handle_wmts(
    io: &cogzilla_io::CogStore,
    url: &str,
    tms_id: &str,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
) -> Result<super::Resp, PmTilesRouteError> {
    require_pmtiles_tms(tms_id)?;
    let archive = open_with_retry_once(io, url).await?;
    let meta = archive.metadata().await?;
    let bounds = meta.bounds.unwrap_or_else(|| archive.header.wgs84_bounds());
    let def_min = archive.header.min_zoom;
    let def_max = archive.header.max_zoom;
    let (minzoom, maxzoom) = match (pq.minzoom, pq.maxzoom) {
        (Some(mn), Some(mx)) => (mn, mx.max(mn)),
        (Some(mn), None) => (mn, def_max.max(mn)),
        (None, Some(mx)) => (def_min.min(mx), mx),
        (None, None) => (def_min, def_max),
    };
    let default_fmt = archive.header.tile_type.default_ext().unwrap_or("png");
    let tile_format = pq
        .tile_format
        .as_deref()
        .or(pq.format_param.as_deref())
        .unwrap_or(default_fmt);
    let tile_scale = pq.tile_scale.unwrap_or(1).clamp(1, 4);
    let tile_query = super::filter_tile_template_query(raw_query);
    let title = meta.name.as_deref().unwrap_or(url);
    let xml = build_wmts_capabilities(
        host,
        "pmtiles",
        tms_id,
        title,
        bounds,
        minzoom,
        maxzoom,
        tile_format,
        tile_scale,
        &tile_query,
        raw_query,
        pq.use_epsg,
    );
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, HeaderValue::from_static("application/xml"))
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
        .body(super::RespBody::Full(Full::new(Bytes::from(xml))))
        .unwrap())
}

// ============================================================================
// Point Elevation Query: GET /pmtiles/point/{lon},{lat}
// ============================================================================

async fn handle_point(
    io: &cogzilla_io::CogStore,
    url: &str,
    coords: &str,
    pq: &ParsedQuery,
    pp: &PmTilesParams,
) -> Result<super::Resp, PmTilesRouteError> {
    let Some((px, py)) = parse_point_coord(coords) else {
        return Err(PmTilesRouteError::BadRequest(format!(
            "invalid point coordinate '{coords}', expected {{lon}},{{lat}}"
        )));
    };
    let (lon, lat) = if let Some(ref src_crs) = pq.coord_crs {
        src_crs.to_lonlat_deg(px, py)
    } else {
        (px, py)
    };
    let Some(norm_lon) = cogzilla_proj::normalize_geographic_lon(lon) else {
        return Err(PmTilesRouteError::NotFound(format!(
            "point ({px}, {py}) is outside WebMercator bounds"
        )));
    };
    if !lat.is_finite() || lat.abs() > 85.051_128_78 {
        return Err(PmTilesRouteError::NotFound(format!(
            "point ({px}, {py}) is outside WebMercator bounds"
        )));
    }

    let archive = open_with_retry_once(io, url).await?;
    let meta = archive.metadata().await?;
    let encoding = pp.terrain_encoding.or(meta.terrain_encoding).ok_or_else(|| {
        PmTilesRouteError::BadRequest(
            "PMTiles archive has no terrain encoding (metadata 'encoding' or ?terrain_encoding=terrarium|terrainrgb required for /pmtiles/point)".into(),
        )
    })?;
    if !archive.header.point_within_bounds(norm_lon, lat) {
        return Err(PmTilesRouteError::NotFound(format!(
            "point ({px}, {py}) is outside PMTiles archive bounds"
        )));
    }

    let z = match pp.z {
        Some(zv) => {
            if zv < archive.header.min_zoom || zv > archive.header.max_zoom {
                return Err(PmTilesRouteError::NotFound(format!(
                    "zoom z={zv} outside PMTiles zoom range {}..={}",
                    archive.header.min_zoom, archive.header.max_zoom
                )));
            }
            zv
        }
        None => archive.header.max_zoom,
    };
    let n = (1u64 << (z as u32)) as f64;
    let (mx, my) = lonlat_deg_to_mercator(norm_lon, lat);
    let fx = ((mx + cogzilla_proj::ORIGIN_SHIFT) / (2.0 * cogzilla_proj::ORIGIN_SHIFT)) * n;
    let fy = ((cogzilla_proj::ORIGIN_SHIFT - my) / (2.0 * cogzilla_proj::ORIGIN_SHIFT)) * n;
    let tx = (fx.floor() as i64).clamp(0, (n as i64) - 1) as u32;
    let ty = (fy.floor() as i64).clamp(0, (n as i64) - 1) as u32;

    let band = match fetch_and_decode_elevation(&archive, z, tx, ty, encoding).await {
        Ok(b) => b,
        Err(e) if is_source_changed(&e) => {
            pmtiles_archive_cache().map.remove(url.trim());
            let fresh = open_with_retry_once(io, url).await?;
            fetch_and_decode_elevation(&fresh, z, tx, ty, encoding).await?
        }
        Err(e) => return Err(e),
    };
    let Some(band) = band else {
        return Err(PmTilesRouteError::NoContent);
    };

    let tw = band.width.max(1) as usize;
    let th = band.height.max(1) as usize;
    let lx = ((fx - tx as f64) * (tw as f64)).floor() as usize;
    let ly = ((fy - ty as f64) * (th as f64)).floor() as usize;
    let lx = lx.min(tw - 1);
    let ly = ly.min(th - 1);
    let idx = ly * tw + lx;
    let mut elev = band.data.get_f32(idx);
    if let Some(nd) = pq.nodata
        && !nd.is_nan()
        && elev == nd
    {
        elev = f32::NAN;
    }

    let val_json = if elev.is_finite() {
        json!(elev)
    } else {
        Value::Null
    };
    let mut pt = json!({
        "coordinates": [px, py],
        "values": [val_json],
        "band_names": ["b1"],
        "band_descriptions": ["elevation_m"],
        "zoom": z,
    });
    apply_point_filters(&mut pt, pq.expr_raw.as_deref(), &pq.bidx)?;
    Ok(json_ok(&pt, "application/json"))
}

// ============================================================================
// Tile Serving: Zero-Decode Pass-Through + 3×3 Neighbor Kernel/GPU Rendering
// ============================================================================

fn ext_matches_tile_type(ext: &str, tile_type: TileType) -> bool {
    match tile_type {
        TileType::Png => matches!(ext, "png" | "pngraw"),
        TileType::Jpeg => matches!(ext, "jpg" | "jpeg"),
        TileType::Webp => ext == "webp",
        TileType::Avif => ext == "avif",
        _ => false,
    }
}

fn can_zero_decode_passthrough(
    archive: &OpenedPmTiles,
    scale_opt: Option<u32>,
    ext_opt: Option<&str>,
    pq: &ParsedQuery,
    pp: &PmTilesParams,
) -> bool {
    if scale_opt.is_some_and(|s| s != 1) {
        return false;
    }
    let has_explicit_ts = pq
        .keys
        .iter()
        .any(|k| matches!(k.as_str(), "tile_size" | "tilesize" | "size" | "scale"));
    if has_explicit_ts || pq.buffer > 0.0 {
        return false;
    }
    if pq.algorithm.is_some()
        || pq.expr_raw.is_some()
        || !pq.rescale.is_empty()
        || pq.colormap_explicit
        || pq.custom_colormap_json.is_some()
        || pq.color_formula.is_some()
        || pq.nodata.is_some()
        || pq.unscale
        || !pq.bidx.is_empty()
        || !pq.return_mask
        || pp.terrain_encoding.is_some()
        || pq.resample != ResampleMode::Nearest
        || pq.reproject != ResampleMode::Nearest
    {
        return false;
    }
    let req_ext = ext_opt.or(pq.format_param.as_deref());
    match req_ext {
        None => archive.header.tile_type.content_type().is_some(),
        Some(ext) => ext_matches_tile_type(&ext.to_ascii_lowercase(), archive.header.tile_type),
    }
}

fn build_pmtiles_coord_plan<const N: usize>(
    tile_px: u32,
    tile_size: u32,
    buffer: f32,
    ox: u32,
    oy: u32,
    grid_w: u32,
    grid_h: u32,
) -> CoordPlan<N> {
    let mut u = Box::new([0.0f32; N]);
    let mut v = Box::new([0.0f32; N]);
    let step = (tile_px as f64) / (tile_size.max(1) as f64);
    let buf = buffer as f64;
    let ox_f = ox as f64;
    let oy_f = oy as f64;
    for i in 0..N {
        let off = (i as f64 - buf + 0.5) * step - 0.5;
        u[i] = (ox_f + off) as f32;
        v[i] = (oy_f + off) as f32;
    }
    let ifd_w = (grid_w * tile_px) as i32;
    let ifd_h = (grid_h * tile_px) as i32;
    let min_u = u[0].min(u[N - 1]);
    let max_u = u[0].max(u[N - 1]);
    let min_v = v[0].min(v[N - 1]);
    let max_v = v[0].max(v[N - 1]);
    let src_min_col = (min_u.floor() as i32).max(0);
    let src_max_col = (max_u.ceil() as i32).min(ifd_w - 1);
    let src_min_row = (min_v.floor() as i32).max(0);
    let src_max_row = (max_v.ceil() as i32).min(ifd_h - 1);
    let all_in_bounds = min_u >= 0.0
        && max_u <= (ifd_w as f32 - 1.0)
        && min_v >= 0.0
        && max_v <= (ifd_h as f32 - 1.0);
    CoordPlan::Separable1D {
        u,
        v,
        src_min_col,
        src_max_col,
        src_min_row,
        src_max_row,
        all_in_bounds,
    }
}

fn apply_expr_to_band(band: &DecodedBand, prog: &ExprProgram) -> DecodedBand {
    let n = band.data.len();
    let mut slab = cogzilla_codec::AlignedF32Slab::new_uninit(n);
    let dst = slab.as_mut_slice();
    let mut any_valid = false;
    let mut any_nodata = false;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for i in 0..n {
        let v = band.data.get_f32(i);
        let out = if v.is_finite() {
            prog.eval(&[v])
        } else {
            f32::NAN
        };
        dst[i] = out;
        if out.is_finite() {
            any_valid = true;
            if out < min {
                min = out;
            }
            if out > max {
                max = out;
            }
        } else {
            any_nodata = true;
        }
    }
    DecodedBand {
        width: band.width,
        height: band.height,
        data: BandData::F32(slab),
        stats: if !any_valid {
            cogzilla_codec::BlockStats::ALL_NODATA
        } else {
            cogzilla_codec::BlockStats {
                all_nodata: false,
                no_nodata: !any_nodata,
                min,
                max,
            }
        },
    }
}

#[allow(clippy::too_many_arguments)]
async fn handle_tile(
    engine: &Arc<TileEngine>,
    url: &str,
    path: &str,
    tms_id: &str,
    zs: &str,
    xs: &str,
    ys: &str,
    pq: &ParsedQuery,
    pp: &PmTilesParams,
    accept: Option<&str>,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<super::Resp, PmTilesRouteError> {
    require_pmtiles_tms(tms_id)?;
    let (Some(z), Some(x), Some((y, scale_opt, ext_opt))) =
        (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys))
    else {
        return Err(PmTilesRouteError::BadRequest(format!(
            "invalid tile coordinate z={zs} x={xs} y={ys}"
        )));
    };
    if super::terrain::is_terrain_tile_request(ext_opt, pq.format_param.as_deref()) {
        let (mesh_params, scheme) =
            super::terrain::terrain_tile_params(pq, z, accept).map_err(PmTilesRouteError::from)?;
        let tms_def = crate::tms::lookup_tms(tms_id).ok_or_else(|| {
            PmTilesRouteError::NotFound(format!("unknown TileMatrixSet '{tms_id}'"))
        })?;
        let y_ogc =
            crate::stats::quantized_mesh::resolve_terrain_tile_y(tms_def, z, y, scheme).ok_or_else(
                || {
                    PmTilesRouteError::NotFound(format!(
                        "tile {tms_id}/{z}/{x}/{y} out of range for scheme={}",
                        scheme.as_str()
                    ))
                },
            )?;
        let archive = open_with_retry_once(&engine.store, url).await?;
        if !archive.header.tile_within_bounds(z, x, y_ogc) {
            return Err(PmTilesRouteError::NotFound(format!(
                "tile {z}/{x}/{y} is outside PMTiles archive zoom range ({}..={}) or bounds",
                archive.header.min_zoom, archive.header.max_zoom
            )));
        }
        let _ = tile_type_image_hint(archive.header.tile_type)?;
        let terrain_encoding = match pp.terrain_encoding {
            Some(enc) => Some(enc),
            None => archive.metadata().await?.terrain_encoding,
        };
        let Some(encoding) = terrain_encoding else {
            return Err(PmTilesRouteError::BadRequest(
                "terrain mesh (.terrain) requires terrain PMTiles encoding ('terrarium' or 'terrainrgb' in archive metadata or ?terrain_encoding=)".into(),
            ));
        };
        let cache_key = super::terrain::terrain_cache_key(
            path,
            raw_query,
            mesh_params.include_oct_normals,
            Some(&archive.validator),
        );
        let rendered = engine
            .tile_cache
            .get_or_render(cache_key, || async {
                render_pmtiles_terrain_mesh(
                    &archive,
                    z,
                    x,
                    y_ogc,
                    pq,
                    encoding,
                    mesh_params,
                )
                .await
                .map_err(to_engine_err)
            })
            .await;
        return match rendered {
            Ok(cached) => {
                engine.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
                let etag_hdr = crate::tile_cache::compute_tile_etag(
                    Some(&archive.validator),
                    &cached.bytes,
                );
                Ok(cached_resp_with_etag(
                    cached.bytes,
                    cached.content_type,
                    etag_hdr,
                    if_none_match,
                ))
            }
            Err(EngineError::NoContent) => Err(PmTilesRouteError::NoContent),
            Err(e) => Err(PmTilesRouteError::from(e)),
        };
    }
    if let Some(sc) = scale_opt
        && !(1..=4).contains(&sc)
    {
        return Err(PmTilesRouteError::BadRequest(format!(
            "invalid tile scale @{sc}x (expected 1..=4)"
        )));
    }
    if !pq.buffer.is_finite() || pq.buffer < 0.0 || pq.buffer > 256.0 {
        return Err(PmTilesRouteError::BadRequest(format!(
            "buffer {} out of allowed range 0..=256",
            pq.buffer
        )));
    }

    let archive = open_with_retry_once(&engine.store, url).await?;
    if !archive.header.tile_within_bounds(z, x, y) {
        return Err(PmTilesRouteError::NotFound(format!(
            "tile {z}/{x}/{y} is outside PMTiles archive zoom range ({}..={}) or bounds",
            archive.header.min_zoom, archive.header.max_zoom
        )));
    }

    let cache_key = format!("{path}?{raw_query}#{}", archive.validator);

    // 1. Zero-decode pass-through fast path
    if can_zero_decode_passthrough(&archive, scale_opt, ext_opt, pq, pp) {
        let ct = archive.header.tile_type.content_type().ok_or_else(|| {
            PmTilesRouteError::NotImplemented("unsupported PMTiles tile_type".into())
        })?;
        let rendered = engine
            .tile_cache
            .get_or_render(cache_key, || async {
                let range = match lookup_tile_byte_range(&archive, z, x, y).await {
                    Ok(r) => r,
                    Err(e) if is_source_changed(&e) => {
                        pmtiles_archive_cache().map.remove(url.trim());
                        let fresh = open_with_retry_once(&engine.store, url).await.map_err(|re| {
                            EngineError::BadGateway(pmtiles_err_msg(&re))
                        })?;
                        lookup_tile_byte_range(&fresh, z, x, y)
                            .await
                            .map_err(|re| EngineError::BadGateway(pmtiles_err_msg(&re)))?
                    }
                    Err(e) => return Err(to_engine_err(e)),
                };
                let Some((off, len)) = range else {
                    PMTILES_METRICS.tile_holes.fetch_add(1, Ordering::Relaxed);
                    return Err(EngineError::NoContent);
                };
                let bytes = match fetch_uncompressed_tile_payload(&archive, off, len).await {
                    Ok(b) => b,
                    Err(e) if is_source_changed(&e) => {
                        pmtiles_archive_cache().map.remove(url.trim());
                        let fresh = open_with_retry_once(&engine.store, url).await.map_err(|re| {
                            EngineError::BadGateway(pmtiles_err_msg(&re))
                        })?;
                        let Some((f_off, f_len)) = lookup_tile_byte_range(&fresh, z, x, y)
                            .await
                            .map_err(|re| EngineError::BadGateway(pmtiles_err_msg(&re)))?
                        else {
                            PMTILES_METRICS.tile_holes.fetch_add(1, Ordering::Relaxed);
                            return Err(EngineError::NoContent);
                        };
                        fetch_uncompressed_tile_payload(&fresh, f_off, f_len)
                            .await
                            .map_err(to_engine_err)?
                    }
                    Err(e) => return Err(to_engine_err(e)),
                };
                PMTILES_METRICS.passthrough_hits.fetch_add(1, Ordering::Relaxed);
                engine.stats.passthrough_hits.fetch_add(1, Ordering::Relaxed);
                Ok((bytes, ct))
            })
            .await;
        match rendered {
            Ok(cached) => {
                engine.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
                let etag_hdr = crate::tile_cache::compute_tile_etag(Some(&archive.validator), &cached.bytes);
                let mut resp = cached_resp_with_etag(cached.bytes, cached.content_type, etag_hdr, if_none_match);
                attach_tile_geo_headers(&mut resp, tms_id, z, x, y, scale_opt, pq);
                return Ok(resp);
            }
            Err(EngineError::NoContent) => return Err(PmTilesRouteError::NoContent),
            Err(e) => return Err(PmTilesRouteError::from(e)),
        }
    }

    // 2. Decode -> BandSource -> cogzilla-kernel / cogzilla-gpu rendering path
    // Reject AVIF decode upfront (only pass-through is supported for AVIF).
    let _ = tile_type_image_hint(archive.header.tile_type)?;

    let terrain_encoding = match pp.terrain_encoding {
        Some(enc) => Some(enc),
        None => archive.metadata().await?.terrain_encoding,
    };

    if let Some(ref alg_name) = pq.algorithm
        && let Some(def) = crate::algorithms::lookup_algorithm(alg_name)
        && def.kind == crate::algorithms::AlgorithmKind::Dem
        && terrain_encoding.is_none()
    {
        return Err(PmTilesRouteError::BadRequest(format!(
            "algorithm '{alg_name}' requires terrain PMTiles encoding ('terrarium' or 'terrainrgb' in archive metadata or ?terrain_encoding=)"
        )));
    }

    let req_ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
    let (base_fmt, content_type) = parse_ext_format(req_ext, pq.webp_quality, pq.jpeg_quality)?;
    let use_terrain_decode = terrain_encoding.is_some()
        && (pq.algorithm.is_some()
            || !pq.rescale.is_empty()
            || pq.colormap_explicit
            || pq.custom_colormap_json.is_some()
            || pq.expr_raw.is_some()
            || matches!(base_fmt, OutputFormat::RawF32 | OutputFormat::Npy)
            || content_type == GEOTIFF_CONTENT_TYPE);

    let has_explicit_ts = pq
        .keys
        .iter()
        .any(|k| matches!(k.as_str(), "tile_size" | "tilesize" | "size" | "scale"));
    let max_ts = crate::config::Config::global().max_tilesize;
    let color_formula = pq.parse_color_formula()?;
    let custom_cmap = pq
        .custom_colormap_json
        .as_deref()
        .map(|j| CustomColormap::from_json_str_with_type(j, !pq.rescale.is_empty(), pq.colormap_type_linear))
        .transpose()
        .map_err(PmTilesRouteError::BadRequest)?;

    let mut active_archive = archive;
    let mut rendered = engine
        .tile_cache
        .get_or_render(cache_key, || async {
            render_pmtiles_decoded(
                engine,
                &active_archive,
                z,
                x,
                y,
                scale_opt,
                has_explicit_ts,
                max_ts,
                pq,
                terrain_encoding,
                use_terrain_decode,
                base_fmt,
                content_type,
                color_formula.as_ref(),
                custom_cmap.as_ref(),
            )
            .await
            .map_err(to_engine_err)
        })
        .await;

    if let Err(EngineError::Io(ref io_e)) = rendered
        && matches!(io_e.root(), IoError::SourceChanged { .. })
    {
        pmtiles_archive_cache().map.remove(url.trim());
        active_archive = open_with_retry_once(&engine.store, url).await?;
        let fresh_key = format!("{path}?{raw_query}#{}", active_archive.validator);
        rendered = engine
            .tile_cache
            .get_or_render(fresh_key, || async {
                render_pmtiles_decoded(
                    engine,
                    &active_archive,
                    z,
                    x,
                    y,
                    scale_opt,
                    has_explicit_ts,
                    max_ts,
                    pq,
                    terrain_encoding,
                    use_terrain_decode,
                    base_fmt,
                    content_type,
                    color_formula.as_ref(),
                    custom_cmap.as_ref(),
                )
                .await
                .map_err(to_engine_err)
            })
            .await;
    }

    match rendered {
        Ok(cached) => {
            engine.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
            let etag_hdr = crate::tile_cache::compute_tile_etag(
                Some(&active_archive.validator),
                &cached.bytes,
            );
            let mut resp = cached_resp_with_etag(cached.bytes, cached.content_type, etag_hdr, if_none_match);
            attach_tile_geo_headers(&mut resp, tms_id, z, x, y, scale_opt, pq);
            Ok(resp)
        }
        Err(EngineError::NoContent) => Err(PmTilesRouteError::NoContent),
        Err(e) => Err(PmTilesRouteError::from(e)),
    }
}

fn pmtiles_err_msg(err: &PmTilesRouteError) -> String {
    match err {
        PmTilesRouteError::NoContent => "no content".into(),
        PmTilesRouteError::BadRequest(m)
        | PmTilesRouteError::NotFound(m)
        | PmTilesRouteError::NotImplemented(m)
        | PmTilesRouteError::BadGateway(m) => m.clone(),
        PmTilesRouteError::Io(e) => e.to_string(),
    }
}

fn to_engine_err(err: PmTilesRouteError) -> EngineError {
    match err {
        PmTilesRouteError::NoContent => EngineError::NoContent,
        PmTilesRouteError::BadRequest(m) | PmTilesRouteError::NotImplemented(m) => {
            EngineError::BadRequest(m)
        }
        PmTilesRouteError::NotFound(m) => EngineError::NotFound(m),
        PmTilesRouteError::BadGateway(m) => EngineError::BadGateway(m),
        PmTilesRouteError::Io(e) => EngineError::Io(clone_io_error_for_engine(&e)),
    }
}

fn cached_resp_with_etag(
    bytes: Bytes,
    content_type: &'static str,
    etag_hv: HeaderValue,
    if_none_match: Option<&str>,
) -> super::Resp {
    let etag_str = etag_hv.to_str().unwrap_or("");
    let cc = cache_control_header().clone();
    if let Some(inm) = if_none_match
        && etag_matches(inm, etag_str)
    {
        let mut resp = Response::builder()
            .status(StatusCode::NOT_MODIFIED)
            .header(ETAG, etag_hv)
            .header(CACHE_CONTROL, cc)
            .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
            .body(super::RespBody::empty())
            .unwrap();
        if content_type == cogzilla_raster::QUANTIZED_MESH_CONTENT_TYPE {
            append_vary_accept(resp.headers_mut());
        }
        return resp;
    }
    let mut resp = Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, HeaderValue::from_static(content_type))
        .header(ETAG, etag_hv)
        .header(CACHE_CONTROL, cc)
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
        .body(super::RespBody::Full(Full::new(bytes)))
        .unwrap();
    if content_type == cogzilla_raster::QUANTIZED_MESH_CONTENT_TYPE {
        append_vary_accept(resp.headers_mut());
    }
    resp
}

#[inline]
fn sample_band_source_corner(
    src: &cogzilla_kernel::BandSource<'_>,
    u: f64,
    v: f64,
    nearest: bool,
) -> f64 {
    if nearest {
        let px = (u + 0.5).floor() as i32;
        let py = (v + 0.5).floor() as i32;
        let val = src.sample_checked(px, py);
        return if val.is_finite() { val as f64 } else { f64::NAN };
    }
    let x0 = u.floor() as i32;
    let y0 = v.floor() as i32;
    let fx = u - (x0 as f64);
    let fy = v - (y0 as f64);
    let samples = [
        (src.sample_checked(x0, y0), (1.0 - fx) * (1.0 - fy)),
        (src.sample_checked(x0 + 1, y0), fx * (1.0 - fy)),
        (src.sample_checked(x0, y0 + 1), (1.0 - fx) * fy),
        (src.sample_checked(x0 + 1, y0 + 1), fx * fy),
    ];
    let mut w_sum = 0.0f64;
    let mut v_sum = 0.0f64;
    for (val, w) in samples {
        if val.is_finite() && w > 0.0 {
            w_sum += w;
            v_sum += w * (val as f64);
        }
    }
    if w_sum > 0.0 {
        v_sum / w_sum
    } else {
        f64::NAN
    }
}

async fn render_pmtiles_terrain_mesh(
    archive: &Arc<OpenedPmTiles>,
    z: u8,
    x: u32,
    y_ogc: u32,
    pq: &ParsedQuery,
    encoding: TerrainEncoding,
    mesh_params: cogzilla_raster::MeshTileParams,
) -> Result<(Bytes, &'static str), PmTilesRouteError> {
    let n_tiles = 1u32 << (z as u32);
    let Some(center_band) = fetch_and_decode_elevation(archive, z, x, y_ogc, encoding).await? else {
        PMTILES_METRICS.tile_holes.fetch_add(1, Ordering::Relaxed);
        return Err(PmTilesRouteError::NoContent);
    };
    let tile_px = center_band.width.max(1);
    if center_band.height != tile_px {
        return Err(PmTilesRouteError::BadRequest(format!(
            "PMTiles tile dimensions {}x{} are not square",
            center_band.width, center_band.height
        )));
    }

    let tx0 = x.saturating_sub(1);
    let tx1 = (x + 1).min(n_tiles - 1);
    let ty0 = y_ogc.saturating_sub(1);
    let ty1 = (y_ogc + 1).min(n_tiles - 1);
    let grid_w = tx1 - tx0 + 1;
    let grid_h = ty1 - ty0 + 1;
    let gx_center = x - tx0;
    let gy_center = y_ogc - ty0;

    let mut grid_bands: Vec<Option<Arc<DecodedBand>>> = vec![None; (grid_w * grid_h) as usize];
    let mut futs = Vec::new();
    for ny in ty0..=ty1 {
        for nx in tx0..=tx1 {
            let slot = ((ny - ty0) * grid_w + (nx - tx0)) as usize;
            if nx == x && ny == y_ogc {
                grid_bands[slot] = Some(Arc::clone(&center_band));
            } else {
                let arch = Arc::clone(archive);
                futs.push(async move {
                    let res = fetch_and_decode_elevation(&arch, z, nx, ny, encoding).await;
                    (slot, res)
                });
            }
        }
    }
    for (slot, res) in join_all(futs).await {
        if let Some(b) = res?
            && b.width == tile_px
            && b.height == tile_px
        {
            grid_bands[slot] = Some(b);
        }
    }

    let mut pq_scalar = pq.clone();
    pq_scalar.algorithm = None;
    let bands = build_band_request(&pq_scalar, 1, SampleType::Float32)?;
    let transformed_bands: Option<Vec<Option<DecodedBand>>> = match &bands {
        BandRequest::Dem { math: Some(prog), .. }
        | BandRequest::Terrain { math: Some(prog), .. }
        | BandRequest::CustomExpr { prog, .. } => Some(
            grid_bands
                .iter()
                .map(|opt| opt.as_ref().map(|b| apply_expr_to_band(b, prog)))
                .collect(),
        ),
        _ => None,
    };
    let block_refs: Vec<Option<&DecodedBand>> = if let Some(ref tb) = transformed_bands {
        tb.iter().map(|opt| opt.as_ref()).collect()
    } else {
        grid_bands.iter().map(|opt| opt.as_deref()).collect()
    };
    let mut src = cogzilla_kernel::BandSource::new(
        grid_w * tile_px,
        grid_h * tile_px,
        tile_px,
        tile_px,
        0,
        0,
        grid_w,
        grid_h,
        &block_refs,
    );
    if let Some(nd) = pq.nodata {
        src = src.with_nodata_override(Some(nd));
    }

    let gs = cogzilla_raster::DEFAULT_MESH_GRID_SIZE;
    let n_cells = (gs - 1) as f64;
    let step = (tile_px as f64) / n_cells;
    let ox_f = (gx_center * tile_px) as f64;
    let oy_f = (gy_center * tile_px) as f64;
    let nearest = pq.resample == ResampleMode::Nearest
        && pq
            .keys
            .iter()
            .any(|k| matches!(k.as_str(), "resample" | "resampling"));
    let mut values = Vec::with_capacity(gs * gs);
    for row in 0..gs {
        let vy = oy_f + (row as f64) * step - 0.5;
        for col in 0..gs {
            let ux = ox_f + (col as f64) * step - 0.5;
            values.push(sample_band_source_corner(&src, ux, vy, nearest));
        }
    }

    let tb = tile_bounds_3857(TileCoord { z, x, y: y_ogc });
    let Some(bytes) = crate::stats::quantized_mesh::build_quantized_mesh_257(
        &values,
        [tb.0, tb.1, tb.2, tb.3],
        &cogzilla_proj::CrsModel::Epsg3857,
        mesh_params,
    )
    .map_err(PmTilesRouteError::from)?
    else {
        return Err(PmTilesRouteError::NoContent);
    };
    Ok((Bytes::from(bytes), cogzilla_raster::QUANTIZED_MESH_CONTENT_TYPE))
}

#[allow(clippy::too_many_arguments)]
async fn render_pmtiles_decoded(
    engine: &Arc<TileEngine>,
    archive: &Arc<OpenedPmTiles>,
    z: u8,
    x: u32,
    y: u32,
    scale_opt: Option<u32>,
    has_explicit_ts: bool,
    max_ts: u32,
    pq: &ParsedQuery,
    terrain_encoding: Option<TerrainEncoding>,
    use_terrain_decode: bool,
    base_fmt: OutputFormat,
    content_type: &'static str,
    color_formula: Option<&ColorFormula>,
    custom_cmap: Option<&CustomColormap>,
) -> Result<(Bytes, &'static str), PmTilesRouteError> {
    let n_tiles = 1u32 << (z as u32);
    let needs_dem_halo = pq.algorithm.as_deref().is_some_and(|a| {
        crate::algorithms::lookup_algorithm(a).is_some_and(|d| d.dem_margin.is_some())
    });
    let needs_neighbors = needs_dem_halo || pq.resample != ResampleMode::Nearest || pq.buffer > 0.0;

    if use_terrain_decode {
        let encoding = terrain_encoding.expect("terrain encoding checked");
        let Some(center_band) = fetch_and_decode_elevation(archive, z, x, y, encoding).await? else {
            PMTILES_METRICS.tile_holes.fetch_add(1, Ordering::Relaxed);
            return Err(PmTilesRouteError::NoContent);
        };
        let tile_px = center_band.width.max(1);
        if center_band.height != tile_px {
            return Err(PmTilesRouteError::BadRequest(format!(
                "PMTiles tile dimensions {}x{} are not square",
                center_band.width, center_band.height
            )));
        }

        let tile_size = resolve_pmtiles_tile_size(tile_px, scale_opt, has_explicit_ts, pq, max_ts)?;
        let out_dim = (tile_size as f32 + 2.0 * pq.buffer).round() as u32;
        if out_dim == 0 || out_dim > 4096 {
            return Err(PmTilesRouteError::BadRequest(format!(
                "buffered tile size {out_dim} out of allowed range 1..=4096"
            )));
        }

        let (tx0, tx1, ty0, ty1) = if needs_neighbors {
            (
                x.saturating_sub(1),
                (x + 1).min(n_tiles - 1),
                y.saturating_sub(1),
                (y + 1).min(n_tiles - 1),
            )
        } else {
            (x, x, y, y)
        };
        let grid_w = tx1 - tx0 + 1;
        let grid_h = ty1 - ty0 + 1;
        let gx_center = x - tx0;
        let gy_center = y - ty0;

        let mut grid_bands: Vec<Option<Arc<DecodedBand>>> = vec![None; (grid_w * grid_h) as usize];
        let mut futs = Vec::new();
        for ny in ty0..=ty1 {
            for nx in tx0..=tx1 {
                let slot = ((ny - ty0) * grid_w + (nx - tx0)) as usize;
                if nx == x && ny == y {
                    grid_bands[slot] = Some(Arc::clone(&center_band));
                } else {
                    let arch = Arc::clone(archive);
                    futs.push(async move {
                        let res = fetch_and_decode_elevation(&arch, z, nx, ny, encoding).await;
                        (slot, res)
                    });
                }
            }
        }
        for (slot, res) in join_all(futs).await {
            if let Some(b) = res?
                && b.width == tile_px
                && b.height == tile_px
            {
                grid_bands[slot] = Some(b);
            }
        }

        let bands = build_band_request(pq, 1, SampleType::Float32)?;
        let eff_fmt = geotiff_render_format(
            base_fmt,
            content_type,
            pq,
            None,
            &bands,
            SampleType::Float32,
            false,
        );

        // Optional elevation expression passed into a DEM/terrain algorithm.
        let transformed_bands: Option<Vec<Option<DecodedBand>>> = match &bands {
            BandRequest::Dem { math: Some(prog), .. }
            | BandRequest::Terrain { math: Some(prog), .. } => Some(
                grid_bands
                    .iter()
                    .map(|opt| opt.as_ref().map(|b| apply_expr_to_band(b, prog)))
                    .collect(),
            ),
            _ => None,
        };
        let block_refs: Vec<Option<&DecodedBand>> = if let Some(ref tb) = transformed_bands {
            tb.iter().map(|opt| opt.as_ref()).collect()
        } else {
            grid_bands.iter().map(|opt| opt.as_deref()).collect()
        };
        let mut src = cogzilla_kernel::BandSource::new(
            grid_w * tile_px,
            grid_h * tile_px,
            tile_px,
            tile_px,
            0,
            0,
            grid_w,
            grid_h,
            &block_refs,
        );
        if let Some(nd) = pq.nodata {
            src = src.with_nodata_override(Some(nd));
        }

        let (bx0, _, bx1, _) = tile_bounds_3857(TileCoord { z, x, y });
        let pixel_size_m = ((bx1 - bx0) / (tile_size as f64)) as f32;
        let bbox_3857 = super::web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, tile_size);

        let needs_post_rgba = color_formula.is_some()
            || custom_cmap.is_some()
            || !pq.return_mask
            || (out_dim != 256 && out_dim != 512);

        let raw_bytes = if !needs_post_rgba && (out_dim == 256 || out_dim == 512) {
            if out_dim == 256 {
                dispatch_terrain_n::<256>(
                    engine,
                    &src,
                    &bands,
                    tile_px,
                    tile_size,
                    pq.buffer,
                    gx_center * tile_px,
                    gy_center * tile_px,
                    grid_w,
                    grid_h,
                    pixel_size_m,
                    pq.resample,
                    eff_fmt,
                )
                .await?
            } else {
                dispatch_terrain_n::<512>(
                    engine,
                    &src,
                    &bands,
                    tile_px,
                    tile_size,
                    pq.buffer,
                    gx_center * tile_px,
                    gy_center * tile_px,
                    grid_w,
                    grid_h,
                    pixel_size_m,
                    pq.resample,
                    eff_fmt,
                )
                .await?
            }
        } else {
            render_pmtiles_general_terrain(
                &src,
                &bands,
                tile_px,
                tile_size,
                out_dim,
                pq.buffer,
                gx_center * tile_px,
                gy_center * tile_px,
                pixel_size_m,
                pq,
                eff_fmt,
                color_formula,
                custom_cmap,
            )?
        };

        let final_bytes = finalize_pmtiles_output(
            raw_bytes,
            content_type,
            eff_fmt,
            out_dim,
            bbox_3857,
            pq.return_mask,
        );
        return Ok((final_bytes, content_type));
    }

    // Plain RGB / RGBA / Grayscale raster PMTiles decode path
    let Some(center_tile) = fetch_and_decode_raster(archive, z, x, y, pq.return_mask).await? else {
        PMTILES_METRICS.tile_holes.fetch_add(1, Ordering::Relaxed);
        return Err(PmTilesRouteError::NoContent);
    };
    let n_channels = center_tile.bands.len();
    if n_channels == 0 {
        return Err(PmTilesRouteError::BadGateway(
            "decoded raster tile has 0 bands".into(),
        ));
    }
    let tile_px = center_tile.bands[0].width.max(1);
    if center_tile.bands[0].height != tile_px {
        return Err(PmTilesRouteError::BadRequest(format!(
            "PMTiles tile dimensions {}x{} are not square",
            center_tile.bands[0].width, center_tile.bands[0].height
        )));
    }
    let tile_size = resolve_pmtiles_tile_size(tile_px, scale_opt, has_explicit_ts, pq, max_ts)?;
    let out_dim = (tile_size as f32 + 2.0 * pq.buffer).round() as u32;
    if out_dim == 0 || out_dim > 4096 {
        return Err(PmTilesRouteError::BadRequest(format!(
            "buffered tile size {out_dim} out of allowed range 1..=4096"
        )));
    }

    let (tx0, tx1, ty0, ty1) = if needs_neighbors {
        (
            x.saturating_sub(1),
            (x + 1).min(n_tiles - 1),
            y.saturating_sub(1),
            (y + 1).min(n_tiles - 1),
        )
    } else {
        (x, x, y, y)
    };
    let grid_w = tx1 - tx0 + 1;
    let grid_h = ty1 - ty0 + 1;
    let gx_center = x - tx0;
    let gy_center = y - ty0;

    let mut grid_tiles: Vec<Option<Arc<DecodedTile>>> = vec![None; (grid_w * grid_h) as usize];
    let mut futs = Vec::new();
    for ny in ty0..=ty1 {
        for nx in tx0..=tx1 {
            let slot = ((ny - ty0) * grid_w + (nx - tx0)) as usize;
            if nx == x && ny == y {
                grid_tiles[slot] = Some(Arc::clone(&center_tile));
            } else {
                let arch = Arc::clone(archive);
                let rm = pq.return_mask;
                futs.push(async move {
                    let res = fetch_and_decode_raster(&arch, z, nx, ny, rm).await;
                    (slot, res)
                });
            }
        }
    }
    for (slot, res) in join_all(futs).await {
        if let Some(t) = res?
            && t.bands.len() == n_channels
            && t.bands[0].width == tile_px
            && t.bands[0].height == tile_px
        {
            grid_tiles[slot] = Some(t);
        }
    }

    let data_bands: u16 = if n_channels == 4 { 3 } else { n_channels as u16 };
    let bands = build_band_request(pq, data_bands, SampleType::Uint8)?;
    let eff_fmt = geotiff_render_format(
        base_fmt,
        content_type,
        pq,
        None,
        &bands,
        SampleType::Uint8,
        false,
    );
    let bbox_3857 = super::web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, tile_size);

    let has_alpha_band = n_channels == 4 && pq.return_mask;
    let alpha_refs: Vec<Option<&DecodedBand>> = if has_alpha_band {
        grid_tiles
            .iter()
            .map(|opt| opt.as_ref().and_then(|t| t.bands.get(3)))
            .collect()
    } else {
        Vec::new()
    };
    let alpha_src = has_alpha_band.then(|| {
        cogzilla_kernel::BandSource::new(
            grid_w * tile_px,
            grid_h * tile_px,
            tile_px,
            tile_px,
            0,
            0,
            grid_w,
            grid_h,
            &alpha_refs,
        )
    });
    let continuous_alpha = alpha_src
        .as_ref()
        .is_some_and(|a| has_intermediate_alpha(a, 255.0));

    let needs_post_rgba = (color_formula.is_some() || !pq.return_mask || continuous_alpha)
        && !matches!(eff_fmt, OutputFormat::RawF32 | OutputFormat::Npy);
    let can_fast_n = custom_cmap.is_none()
        && (out_dim == 256 || out_dim == 512)
        && !matches!(
            bands,
            BandRequest::MultiBand { .. } | BandRequest::CustomExprMulti { .. }
        );

    let raw_bytes = if can_fast_n {
        let target_fmt = if needs_post_rgba {
            OutputFormat::RawRgba
        } else {
            eff_fmt
        };
        let rendered = if out_dim == 256 {
            dispatch_raster_n::<256>(
                &grid_tiles,
                n_channels,
                &bands,
                tile_px,
                tile_size,
                pq.buffer,
                gx_center * tile_px,
                gy_center * tile_px,
                grid_w,
                grid_h,
                pq.resample,
                pq.nodata,
                target_fmt,
            )
            .await?
        } else {
            dispatch_raster_n::<512>(
                &grid_tiles,
                n_channels,
                &bands,
                tile_px,
                tile_size,
                pq.buffer,
                gx_center * tile_px,
                gy_center * tile_px,
                grid_w,
                grid_h,
                pq.resample,
                pq.nodata,
                target_fmt,
            )
            .await?
        };
        if needs_post_rgba {
            let mut rgba = rendered.to_vec();
            if continuous_alpha
                && let Some(ref a_src) = alpha_src
            {
                let a_plane = if out_dim == 256 {
                    let plan = build_pmtiles_coord_plan::<256>(
                        tile_px,
                        tile_size,
                        pq.buffer,
                        gx_center * tile_px,
                        gy_center * tile_px,
                        grid_w,
                        grid_h,
                    );
                    let st = SingleBandStyle {
                        rescale_min: 0.0,
                        rescale_max: 255.0,
                        colormap: ColormapName::Grayscale,
                        resample: pq.resample,
                        format: OutputFormat::RawF32,
                    };
                    render_single_band::<256>(&plan, a_src, &st)
                } else {
                    let plan = build_pmtiles_coord_plan::<512>(
                        tile_px,
                        tile_size,
                        pq.buffer,
                        gx_center * tile_px,
                        gy_center * tile_px,
                        grid_w,
                        grid_h,
                    );
                    let st = SingleBandStyle {
                        rescale_min: 0.0,
                        rescale_max: 255.0,
                        colormap: ColormapName::Grayscale,
                        resample: pq.resample,
                        format: OutputFormat::RawF32,
                    };
                    render_single_band::<512>(&plan, a_src, &st)
                };
                let alpha_f32: Vec<f32> = a_plane
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                apply_continuous_alpha_to_rgba(&mut rgba, &alpha_f32);
            }
            if let Some(cf) = color_formula {
                cf.apply_buffer_in_place(&mut rgba, 4);
            }
            encode_rgba_output(out_dim as usize, out_dim as usize, &rgba, eff_fmt, pq.return_mask)
        } else {
            rendered
        }
    } else {
        render_pmtiles_general_raster(
            &grid_tiles,
            grid_w,
            grid_h,
            n_channels,
            alpha_src.as_ref(),
            continuous_alpha,
            &bands,
            tile_px,
            tile_size,
            out_dim,
            pq.buffer,
            gx_center * tile_px,
            gy_center * tile_px,
            pq,
            eff_fmt,
            color_formula,
            custom_cmap,
        )?
    };

    let final_bytes = finalize_pmtiles_output(
        raw_bytes,
        content_type,
        eff_fmt,
        out_dim,
        bbox_3857,
        pq.return_mask,
    );
    Ok((final_bytes, content_type))
}

fn finalize_pmtiles_output(
    raw_bytes: Bytes,
    content_type: &'static str,
    eff_fmt: OutputFormat,
    out_dim: u32,
    bbox_3857: [f64; 4],
    return_mask: bool,
) -> Bytes {
    if content_type != GEOTIFF_CONTENT_TYPE
        && matches!(eff_fmt, OutputFormat::Npy)
        && !raw_bytes.starts_with(b"\x93NUMPY")
    {
        let n_px = (out_dim as usize).saturating_mul(out_dim as usize).max(1);
        let bands = (raw_bytes.len() / (n_px * 4)).max(1);
        return wrap_raw_f32_as_npy_with_mask(raw_bytes, bands, out_dim, out_dim, return_mask);
    }
    wrap_geotiff_fmt(
        raw_bytes,
        content_type,
        eff_fmt,
        out_dim,
        out_dim,
        bbox_3857,
        3857,
        return_mask,
    )
}

fn resolve_pmtiles_tile_size(
    tile_px: u32,
    scale_opt: Option<u32>,
    has_explicit_ts: bool,
    pq: &ParsedQuery,
    max_ts: u32,
) -> Result<u32, PmTilesRouteError> {
    let ts = match scale_opt {
        Some(sc) => tile_px.saturating_mul(sc),
        None if has_explicit_ts => pq.tile_size,
        None => tile_px,
    };
    if ts == 0 || ts > max_ts {
        return Err(PmTilesRouteError::BadRequest(format!(
            "tile_size {ts} out of allowed range 1..={max_ts}"
        )));
    }
    Ok(ts)
}

#[allow(clippy::too_many_arguments)]
async fn dispatch_terrain_n<const N: usize>(
    engine: &Arc<TileEngine>,
    src: &cogzilla_kernel::BandSource<'_>,
    bands: &BandRequest,
    tile_px: u32,
    tile_size: u32,
    buffer: f32,
    ox: u32,
    oy: u32,
    grid_w: u32,
    grid_h: u32,
    pixel_size_m: f32,
    resample: ResampleMode,
    format: OutputFormat,
) -> Result<Bytes, PmTilesRouteError> {
    let plan = build_pmtiles_coord_plan::<N>(tile_px, tile_size, buffer, ox, oy, grid_w, grid_h);
    match bands {
        BandRequest::Dem {
            algorithm,
            rescale,
            colormap,
            ..
        } => {
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            if let Some(gpu) = engine.gpu.as_ref()
                && let Some(bytes) = gpu
                    .try_render_dem::<N>(None, 0, 0, &plan, src, *algorithm, pixel_size_m, &style)
                    .await
            {
                engine.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                return Ok(bytes);
            }
            Ok(run_cpu_render(N, resample, || {
                render_dem_algorithm::<N>(&plan, src, *algorithm, pixel_size_m, &style)
            })
            .await)
        }
        BandRequest::Terrain { algorithm, .. } => {
            if let Some(gpu) = engine.gpu.as_ref()
                && let Some(bytes) = gpu
                    .try_render_terrain::<N>(None, 0, 0, &plan, src, *algorithm, resample, format)
                    .await
            {
                engine.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                return Ok(bytes);
            }
            Ok(run_cpu_render(N, resample, || {
                render_terrain_tile::<N>(&plan, src, *algorithm, resample, format)
            })
            .await)
        }
        BandRequest::Single {
            rescale,
            colormap,
            ..
        } => {
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            Ok(run_cpu_render(N, resample, || render_single_band::<N>(&plan, src, &style)).await)
        }
        BandRequest::CustomExpr {
            prog,
            rescale,
            colormap,
        } => {
            for &b in &prog.used_bands {
                if b > 1 {
                    return Err(PmTilesRouteError::BadRequest(format!(
                        "expression references band b{b}, but terrain PMTiles has 1 elevation band"
                    )));
                }
            }
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            let ifd_dims = (grid_w * tile_px, grid_h * tile_px);
            Ok(run_cpu_render(N, resample, || {
                render_expr_vm::<N>(&plan, std::slice::from_ref(src), prog, &style, ifd_dims)
            })
            .await)
        }
        _ => Err(PmTilesRouteError::BadRequest(
            "requested multi-band operation is not supported on 1-band terrain PMTiles".into(),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
async fn dispatch_raster_n<const N: usize>(
    grid_tiles: &[Option<Arc<DecodedTile>>],
    n_channels: usize,
    bands: &BandRequest,
    tile_px: u32,
    tile_size: u32,
    buffer: f32,
    ox: u32,
    oy: u32,
    grid_w: u32,
    grid_h: u32,
    resample: ResampleMode,
    nodata_override: Option<f32>,
    format: OutputFormat,
) -> Result<Bytes, PmTilesRouteError> {
    let plan = build_pmtiles_coord_plan::<N>(tile_px, tile_size, buffer, ox, oy, grid_w, grid_h);
    let make_src = |b0: usize| -> Result<Vec<Option<&DecodedBand>>, PmTilesRouteError> {
        if b0 >= n_channels {
            return Err(PmTilesRouteError::BadRequest(format!(
                "band {} out of range (PMTiles tile has {n_channels} channels)",
                b0 + 1
            )));
        }
        Ok(grid_tiles
            .iter()
            .map(|opt| opt.as_ref().and_then(|t| t.bands.get(b0)))
            .collect())
    };
    fn wrap_src<'a>(
        refs: &'a [Option<&'a DecodedBand>],
        grid_w: u32,
        grid_h: u32,
        tile_px: u32,
        nodata_override: Option<f32>,
    ) -> cogzilla_kernel::BandSource<'a> {
        cogzilla_kernel::BandSource::new(
            grid_w * tile_px,
            grid_h * tile_px,
            tile_px,
            tile_px,
            0,
            0,
            grid_w,
            grid_h,
            refs,
        )
        .with_nodata_override(nodata_override)
    }
    macro_rules! band_src {
        ($refs:expr) => {
            wrap_src($refs, grid_w, grid_h, tile_px, nodata_override)
        };
    }

    match bands {
        BandRequest::Single {
            band_1based,
            rescale,
            colormap,
        } => {
            let refs = make_src(band_1based.saturating_sub(1) as usize)?;
            let src = band_src!(&refs);
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            Ok(run_cpu_render(N, resample, || render_single_band::<N>(&plan, &src, &style)).await)
        }
        BandRequest::Rgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let r_refs = make_src(bands_1based[0].saturating_sub(1) as usize)?;
            let g_refs = make_src(bands_1based[1].saturating_sub(1) as usize)?;
            let b_refs = make_src(bands_1based[2].saturating_sub(1) as usize)?;
            let srcs = [band_src!(&r_refs), band_src!(&g_refs), band_src!(&b_refs)];
            let style = RgbStyle {
                rescale_min: *rescale_min,
                rescale_max: *rescale_max,
                resample,
                format,
            };
            Ok(run_cpu_render(N, resample, || render_rgb_bands::<N>(&plan, &srcs, &style)).await)
        }
        BandRequest::Spectral {
            expr,
            bands_1based,
            rescale,
            colormap,
        } => {
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            match expr.required_bands() {
                1 => {
                    let refs = make_src(bands_1based[0].saturating_sub(1) as usize)?;
                    let src = band_src!(&refs);
                    Ok(run_cpu_render(N, resample, || {
                        render_bandmath1::<N>(&plan, &src, *expr, &style)
                    })
                    .await)
                }
                2 => {
                    let a_refs = make_src(bands_1based[0].saturating_sub(1) as usize)?;
                    let b_refs = make_src(bands_1based[1].saturating_sub(1) as usize)?;
                    let srcs = [band_src!(&a_refs), band_src!(&b_refs)];
                    Ok(run_cpu_render(N, resample, || {
                        render_bandmath2::<N>(&plan, &srcs, *expr, &style)
                    })
                    .await)
                }
                _ => {
                    let a_refs = make_src(bands_1based[0].saturating_sub(1) as usize)?;
                    let b_refs = make_src(bands_1based[1].saturating_sub(1) as usize)?;
                    let c_refs = make_src(bands_1based[2].saturating_sub(1) as usize)?;
                    let srcs = [band_src!(&a_refs), band_src!(&b_refs), band_src!(&c_refs)];
                    Ok(run_cpu_render(N, resample, || {
                        render_bandmath3::<N>(&plan, &srcs, *expr, &style)
                    })
                    .await)
                }
            }
        }
        BandRequest::SarRgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let a_refs = make_src(bands_1based[0].saturating_sub(1) as usize)?;
            let b_refs = make_src(bands_1based[1].saturating_sub(1) as usize)?;
            let srcs = [band_src!(&a_refs), band_src!(&b_refs)];
            let style = RgbStyle {
                rescale_min: *rescale_min,
                rescale_max: *rescale_max,
                resample,
                format,
            };
            Ok(run_cpu_render(N, resample, || render_sar_rgb::<N>(&plan, &srcs, &style)).await)
        }
        BandRequest::CustomExpr {
            prog,
            rescale,
            colormap,
        } => {
            let mut ref_vecs = Vec::with_capacity(prog.used_bands.len());
            for &b in &prog.used_bands {
                ref_vecs.push(make_src(b.saturating_sub(1) as usize)?);
            }
            let srcs: Vec<_> = ref_vecs.iter().map(|r| band_src!(r)).collect();
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            let ifd_dims = (grid_w * tile_px, grid_h * tile_px);
            Ok(run_cpu_render(N, resample, || {
                render_expr_vm::<N>(&plan, &srcs, prog, &style, ifd_dims)
            })
            .await)
        }
        BandRequest::CustomExprRgb {
            progs,
            rescale_min,
            rescale_max,
        } => {
            let mut max_b = 1usize;
            for p in progs {
                for &b in &p.used_bands {
                    max_b = max_b.max(b as usize);
                }
            }
            let mut ref_vecs = Vec::with_capacity(max_b);
            for b0 in 0..max_b {
                ref_vecs.push(make_src(b0)?);
            }
            let srcs: Vec<_> = ref_vecs.iter().map(|r| band_src!(r)).collect();
            let ifd_dims = (grid_w * tile_px, grid_h * tile_px);
            let mut raw = Vec::with_capacity(N * N * 12);
            for ch in 0..3 {
                let st = SingleBandStyle {
                    rescale_min: rescale_min[ch],
                    rescale_max: rescale_max[ch],
                    colormap: ColormapName::Grayscale,
                    resample,
                    format: OutputFormat::RawF32,
                };
                let b_bytes = render_expr_vm::<N>(&plan, &srcs, &progs[ch], &st, ifd_dims);
                raw.extend_from_slice(&b_bytes);
            }
            let mut rgba = vec![0u8; N * N * 4];
            let n_px = N * N;
            for i in 0..n_px {
                let mut valid = true;
                for ch in 0..3 {
                    let off = (ch * n_px + i) * 4;
                    let v = f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
                    if v.is_nan() {
                        valid = false;
                        break;
                    }
                    let denom = cogzilla_kernel::safe_rescale_denom(rescale_min[ch], rescale_max[ch]);
                    rgba[i * 4 + ch] = (((v - rescale_min[ch]) / denom) * 255.0)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                }
                rgba[i * 4 + 3] = if valid { 255 } else { 0 };
            }
            Ok(encode_rgba_output(N, N, &rgba, format, true))
        }
        _ => Err(PmTilesRouteError::BadRequest(
            "unsupported band request on PMTiles tile".into(),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn render_pmtiles_general_terrain(
    src: &cogzilla_kernel::BandSource<'_>,
    bands: &BandRequest,
    tile_px: u32,
    tile_size: u32,
    out_dim: u32,
    buffer: f32,
    ox: u32,
    oy: u32,
    pixel_size_m: f32,
    pq: &ParsedQuery,
    format: OutputFormat,
    color_formula: Option<&ColorFormula>,
    custom_cmap: Option<&CustomColormap>,
) -> Result<Bytes, PmTilesRouteError> {
    let w = out_dim as usize;
    let h = out_dim as usize;
    let step = (tile_px as f64) / (tile_size.max(1) as f64);
    let buf = buffer as f64;
    let ox_f = ox as f64;
    let oy_f = oy as f64;

    let sample_at = |px_i: isize, py_i: isize| -> f32 {
        let u = (ox_f + (px_i as f64 - buf + 0.5) * step - 0.5) as f32;
        let v = (oy_f + (py_i as f64 - buf + 0.5) * step - 0.5) as f32;
        sample_general(src, u, v, pq.resample)
    };

    let mut out_plane = vec![f32::NAN; w * h];
    let (default_rescale, default_cmap, is_terrain_rgb_alg) = match bands {
        BandRequest::Dem {
            algorithm,
            rescale,
            colormap,
            ..
        } => {
            let mut padded = vec![f32::NAN; (w + 2) * (h + 2)];
            let pad_w = w + 2;
            for py in 0..=(h + 1) {
                for px in 0..=(w + 1) {
                    padded[py * pad_w + px] = sample_at(px as isize - 1, py as isize - 1);
                }
            }
            let inv_d = 1.0 / pixel_size_m.max(1e-9);
            for py in 0..h {
                for px in 0..w {
                    let c = (py + 1) * pad_w + (px + 1);
                    let stencil = cogzilla_kernel::DemStencil3x3 {
                        nw: padded[c - pad_w - 1],
                        n: padded[c - pad_w],
                        ne: padded[c - pad_w + 1],
                        w: padded[c - 1],
                        c: padded[c],
                        e: padded[c + 1],
                        sw: padded[c + pad_w - 1],
                        s: padded[c + pad_w],
                        se: padded[c + pad_w + 1],
                    };
                    out_plane[py * w + px] = eval_dem_stencil(
                        stencil,
                        inv_d,
                        inv_d,
                        *algorithm,
                    );
                }
            }
            (*rescale, *colormap, None)
        }
        BandRequest::Terrain { algorithm, .. } => {
            for py in 0..h {
                for px in 0..w {
                    out_plane[py * w + px] = sample_at(px as isize, py as isize);
                }
            }
            ((0.0, 255.0), ColormapName::Grayscale, Some(*algorithm))
        }
        BandRequest::Single {
            rescale, colormap, ..
        } => {
            for py in 0..h {
                for px in 0..w {
                    out_plane[py * w + px] = sample_at(px as isize, py as isize);
                }
            }
            (*rescale, *colormap, None)
        }
        BandRequest::CustomExpr {
            prog,
            rescale,
            colormap,
        } => {
            for &b in &prog.used_bands {
                if b > 1 {
                    return Err(PmTilesRouteError::BadRequest(format!(
                        "expression references band b{b}, but terrain PMTiles has 1 elevation band"
                    )));
                }
            }
            for py in 0..h {
                for px in 0..w {
                    let v = sample_at(px as isize, py as isize);
                    out_plane[py * w + px] = if v.is_finite() {
                        prog.eval(&[v])
                    } else {
                        f32::NAN
                    };
                }
            }
            (*rescale, *colormap, None)
        }
        _ => {
            return Err(PmTilesRouteError::BadRequest(
                "unsupported multi-band operation on terrain PMTiles".into(),
            ));
        }
    };

    if matches!(format, OutputFormat::Npy) {
        return Ok(wrap_raw_f32_as_npy_with_mask(
            Bytes::from(
                out_plane
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            ),
            1,
            out_dim,
            out_dim,
            pq.return_mask,
        ));
    }
    if matches!(format, OutputFormat::RawF32) {
        let mut raw = Vec::with_capacity(out_plane.len() * 4);
        for v in &out_plane {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        return Ok(Bytes::from(raw));
    }

    let mut rgba = vec![0u8; w * h * 4];
    if let Some(alg) = is_terrain_rgb_alg {
        for (i, &val) in out_plane.iter().enumerate() {
            if val.is_finite() {
                let [r, g, b] = cogzilla_kernel::encode_terrain_pixel(alg, val);
                rgba[i * 4] = r;
                rgba[i * 4 + 1] = g;
                rgba[i * 4 + 2] = b;
                rgba[i * 4 + 3] = 255;
            }
        }
    } else {
        let (rmin, rmax) = default_rescale;
        let denom = cogzilla_kernel::safe_rescale_denom(rmin, rmax);
        if let Some(custom) = custom_cmap {
            let inv_range = 255.0 / denom;
            for (i, &val) in out_plane.iter().enumerate() {
                if val.is_finite() {
                    let c = custom.lookup(val, rmin, inv_range);
                    rgba[i * 4..i * 4 + 4].copy_from_slice(&c);
                }
            }
        } else {
            let lut = default_cmap.lut();
            for (i, &val) in out_plane.iter().enumerate() {
                if val.is_finite() {
                    let idx = (((val - rmin) / denom) * 255.0)
                        .round()
                        .clamp(0.0, 255.0) as usize;
                    let c = lut.rgb[idx];
                    rgba[i * 4] = c[0];
                    rgba[i * 4 + 1] = c[1];
                    rgba[i * 4 + 2] = c[2];
                    rgba[i * 4 + 3] = 255;
                }
            }
        }
    }
    if let Some(cf) = color_formula {
        cf.apply_buffer_in_place(&mut rgba, 4);
    }
    Ok(encode_rgba_output(w, h, &rgba, format, pq.return_mask))
}

#[allow(clippy::too_many_arguments)]
fn render_pmtiles_general_raster(
    grid_tiles: &[Option<Arc<DecodedTile>>],
    grid_w: u32,
    grid_h: u32,
    n_channels: usize,
    alpha_src: Option<&cogzilla_kernel::BandSource<'_>>,
    continuous_alpha: bool,
    bands: &BandRequest,
    tile_px: u32,
    tile_size: u32,
    out_dim: u32,
    buffer: f32,
    ox: u32,
    oy: u32,
    pq: &ParsedQuery,
    format: OutputFormat,
    color_formula: Option<&ColorFormula>,
    custom_cmap: Option<&CustomColormap>,
) -> Result<Bytes, PmTilesRouteError> {
    let w = out_dim as usize;
    let h = out_dim as usize;
    let step = (tile_px as f64) / (tile_size.max(1) as f64);
    let buf = buffer as f64;
    let ox_f = ox as f64;
    let oy_f = oy as f64;

    let sample_band = |b0: usize| -> Result<Vec<f32>, PmTilesRouteError> {
        if b0 >= n_channels {
            return Err(PmTilesRouteError::BadRequest(format!(
                "band {} out of range (PMTiles tile has {n_channels} channels)",
                b0 + 1
            )));
        }
        let refs: Vec<Option<&DecodedBand>> = grid_tiles
            .iter()
            .map(|opt| opt.as_ref().and_then(|t| t.bands.get(b0)))
            .collect();
        let src = cogzilla_kernel::BandSource::new(
            grid_w * tile_px,
            grid_h * tile_px,
            tile_px,
            tile_px,
            0,
            0,
            grid_w,
            grid_h,
            &refs,
        )
        .with_nodata_override(pq.nodata);
        let mut out = vec![f32::NAN; w * h];
        for py in 0..h {
            let v = (oy_f + (py as f64 - buf + 0.5) * step - 0.5) as f32;
            for px in 0..w {
                let u = (ox_f + (px as f64 - buf + 0.5) * step - 0.5) as f32;
                out[py * w + px] = sample_general(&src, u, v, pq.resample);
            }
        }
        Ok(out)
    };

    let sample_alpha_plane = || -> Option<Vec<f32>> {
        let a_src = alpha_src?;
        if !continuous_alpha {
            return None;
        }
        let mut out = vec![f32::NAN; w * h];
        for py in 0..h {
            let v = (oy_f + (py as f64 - buf + 0.5) * step - 0.5) as f32;
            for px in 0..w {
                let u = (ox_f + (px as f64 - buf + 0.5) * step - 0.5) as f32;
                out[py * w + px] = sample_general(a_src, u, v, pq.resample);
            }
        }
        Some(out)
    };

    match bands {
        BandRequest::Rgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let p0 = sample_band(bands_1based[0].saturating_sub(1) as usize)?;
            let p1 = sample_band(bands_1based[1].saturating_sub(1) as usize)?;
            let p2 = sample_band(bands_1based[2].saturating_sub(1) as usize)?;
            if matches!(format, OutputFormat::RawF32 | OutputFormat::Npy) {
                let mut raw = Vec::with_capacity(w * h * 12);
                for p in [&p0, &p1, &p2] {
                    for &v in p {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                }
                let raw_b = Bytes::from(raw);
                return Ok(if matches!(format, OutputFormat::Npy) {
                    wrap_raw_f32_as_npy_with_mask(raw_b, 3, out_dim, out_dim, pq.return_mask)
                } else {
                    raw_b
                });
            }
            let mut rgba = vec![0u8; w * h * 4];
            let d0 = cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]);
            let d1 = cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]);
            let d2 = cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]);
            for i in 0..(w * h) {
                let (v0, v1, v2) = (p0[i], p1[i], p2[i]);
                if v0.is_finite() && v1.is_finite() && v2.is_finite() {
                    rgba[i * 4] = (((v0 - rescale_min[0]) / d0) * 255.0).round().clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 1] = (((v1 - rescale_min[1]) / d1) * 255.0).round().clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 2] = (((v2 - rescale_min[2]) / d2) * 255.0).round().clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 3] = 255;
                }
            }
            if let Some(a) = sample_alpha_plane() {
                apply_continuous_alpha_to_rgba(&mut rgba, &a);
            }
            if let Some(cf) = color_formula {
                cf.apply_buffer_in_place(&mut rgba, 4);
            }
            Ok(encode_rgba_output(w, h, &rgba, format, pq.return_mask))
        }
        BandRequest::Single {
            band_1based,
            rescale,
            colormap,
        } => {
            let p = sample_band(band_1based.saturating_sub(1) as usize)?;
            if matches!(format, OutputFormat::RawF32 | OutputFormat::Npy) {
                let raw_b = Bytes::from(p.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
                return Ok(if matches!(format, OutputFormat::Npy) {
                    wrap_raw_f32_as_npy_with_mask(raw_b, 1, out_dim, out_dim, pq.return_mask)
                } else {
                    raw_b
                });
            }
            let mut rgba = vec![0u8; w * h * 4];
            let denom = cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
            if let Some(custom) = custom_cmap {
                let inv_r = 255.0 / denom;
                for (i, &val) in p.iter().enumerate() {
                    if val.is_finite() {
                        let c = custom.lookup(val, rescale.0, inv_r);
                        rgba[i * 4..i * 4 + 4].copy_from_slice(&c);
                    }
                }
            } else {
                let lut = colormap.lut();
                for (i, &val) in p.iter().enumerate() {
                    if val.is_finite() {
                        let idx = (((val - rescale.0) / denom) * 255.0).round().clamp(0.0, 255.0) as usize;
                        let c = lut.rgb[idx];
                        rgba[i * 4] = c[0];
                        rgba[i * 4 + 1] = c[1];
                        rgba[i * 4 + 2] = c[2];
                        rgba[i * 4 + 3] = 255;
                    }
                }
            }
            if let Some(a) = sample_alpha_plane() {
                apply_continuous_alpha_to_rgba(&mut rgba, &a);
            }
            if let Some(cf) = color_formula {
                cf.apply_buffer_in_place(&mut rgba, 4);
            }
            Ok(encode_rgba_output(w, h, &rgba, format, pq.return_mask))
        }
        BandRequest::MultiBand { bands_1based } => {
            let mut raw = Vec::with_capacity(w * h * bands_1based.len() * 4);
            for &b in bands_1based {
                let p = sample_band(b.saturating_sub(1) as usize)?;
                for v in p {
                    raw.extend_from_slice(&v.to_le_bytes());
                }
            }
            let raw_b = Bytes::from(raw);
            Ok(if matches!(format, OutputFormat::Npy) {
                wrap_raw_f32_as_npy_with_mask(raw_b, bands_1based.len(), out_dim, out_dim, pq.return_mask)
            } else {
                raw_b
            })
        }
        _ => {
            // Fall back to fixed 256/512 evaluation or report cleanly if unsupported shape.
            Err(PmTilesRouteError::BadRequest(
                "unsupported custom expression/tilesize combination on PMTiles raster tile".into(),
            ))
        }
    }
}
