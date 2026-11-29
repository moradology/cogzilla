//! `/copc/*` cloud-native COPC v1.0 (`.copc.laz`) LiDAR elevation, CHM, intensity & density router.
//!
//! Shares `cogzilla-io`'s `CogStore` (SSRF allowlist, cloud credentials, AIMD limiter, range
//! fetching, TTL validator freshness), opens `.copc.laz` in 1 speculative 128 KiB GET (with EVLR
//! fallback), caches opened headers, octree hierarchy pages, and decoded LAZ chunks in bounded
//! `ByteBudget` LRUs, enforces pre-flight `COGZILLA_COPC_MAX_POINTS_PER_REQ` and
//! `COGZILLA_COPC_MAX_CHUNKS_PER_REQ` before fetching LAZ chunks, and splats halo-padded grids into
//! `cogzilla_kernel::BandSource` for `cogzilla-kernel` / `cogzilla-gpu` rendering.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use bytes::Bytes;
use cogzilla_codec::DecodedBand;
use cogzilla_copc::header::parse_copc_prefix;
use cogzilla_copc::octree::{MAX_OCTREE_DEPTH, plan_octree_traversal};
use cogzilla_copc::{
    CopcError, CopcHeaderMetadata, CopcMode, CopcPoint, HierarchyEntry, LazVlr, OctreeState,
    PrefixParseResult, SPECULATIVE_OPEN_BYTES, SplatGridSpec, SplatOptions, VoxelKey,
    decode_copc_chunk, parse_hierarchy_page, parse_laz_vlr, sample_point_value,
    select_octree_depth, splat_points_to_band, splat_points_to_f32,
};
use cogzilla_io::{ByteBudget, CogSource, EvictTarget, IoError, RemoteValidator};
use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormap, OutputFormat, ResampleMode, SingleBandStyle,
    eval_dem_stencil, render_dem_algorithm, render_expr_vm, render_single_band,
    render_terrain_tile, sample_general, wrap_raw_f32_as_npy_with_mask,
};
use cogzilla_proj::mercator::lonlat_deg_to_mercator;
use cogzilla_proj::{CoordPlan, CrsModel};
use cogzilla_raster::{Affine2D, ContourGrid, SampleType};
use dashmap::DashMap;
use futures_util::future::join_all;
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CACHE_CONTROL, CONTENT_TYPE, ETAG, HeaderValue};
use hyper::{Method, Request, Response, StatusCode};
use serde_json::{Value, json};

use crate::engine::{BandRequest, EngineError, TileEngine, run_cpu_render};
use crate::stats::contours::{
    DEFAULT_CONTOUR_MAX_SIZE, expanded_corner_bbox, extract_contours_geojson,
};
use crate::stats::point_batch::{SampledPointMatrix, normalize_batch_coords};
use crate::stats::profile::{
    MAX_PROFILE_OUTPUT_SAMPLES, ProfileSampling, discretize_geodesic_profile,
    discretize_native_profile, normalize_profile_parts, parse_profile_body, parse_profile_params,
};
use crate::stats::{
    PolygonMask, StatsOptions, build_map_html, build_wmts_capabilities, compute_f32_band_stats,
    encode_rgba_output,
};
use crate::zonal::{
    PixelAreaModel, ZonalGeomKind, compute_weighted_band_stats_with_geom,
    densify_ring_lonlat_to_pixel, rasterize_exact_coverage,
};

use super::html::append_vary_accept;
use super::query::{CopcParams, ParsedQuery};
use super::{
    GEOTIFF_CONTENT_TYPE, apply_point_filters, attach_geo_headers, attach_tile_geo_headers,
    build_band_request, build_ogc_tileset_json, build_ogc_tilesets_list, build_stats_options,
    cache_control_header, etag_matches, geotiff_render_format, json_error_resp,
    normalize_render_bbox, parse_bbox4, parse_ext_format, parse_point_coord, parse_u8_like,
    parse_u32_like, parse_wxh_ext, parse_y_scale_ext, plain_resp, read_limited_body,
    reproject_wgs84_bounds, resolve_input_bbox, resolve_query_dims, run_feature_collection_stats,
    wrap_geotiff_fmt,
};

const MAX_HIER_PAGE_CACHE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_DECODED_CHUNK_CACHE_BYTES: u64 = 64 * 1024 * 1024;
const DEFAULT_HALO_PX: u32 = 4;

// ============================================================================
// Telemetry & Prometheus Metrics
// ============================================================================

struct CopcMetrics {
    files_opened: AtomicU64,
    hier_page_fetches: AtomicU64,
    chunks_fetched: AtomicU64,
    points_decoded: AtomicU64,
    empty_tiles: AtomicU64,
    preflight_rejects: AtomicU64,
}

static COPC_METRICS: CopcMetrics = CopcMetrics {
    files_opened: AtomicU64::new(0),
    hier_page_fetches: AtomicU64::new(0),
    chunks_fetched: AtomicU64::new(0),
    points_decoded: AtomicU64::new(0),
    empty_tiles: AtomicU64::new(0),
    preflight_rejects: AtomicU64::new(0),
};

pub(crate) fn copc_stats_json() -> Value {
    json!({
        "files_opened": COPC_METRICS.files_opened.load(Ordering::Relaxed),
        "hier_page_fetches": COPC_METRICS.hier_page_fetches.load(Ordering::Relaxed),
        "chunks_fetched": COPC_METRICS.chunks_fetched.load(Ordering::Relaxed),
        "points_decoded": COPC_METRICS.points_decoded.load(Ordering::Relaxed),
        "empty_tiles": COPC_METRICS.empty_tiles.load(Ordering::Relaxed),
        "preflight_rejects": COPC_METRICS.preflight_rejects.load(Ordering::Relaxed),
        "file_cache_entries": copc_file_cache().len(),
        "hier_page_cache_bytes": copc_hier_page_cache().current_bytes(),
        "decoded_chunk_cache_bytes": copc_chunk_cache().current_bytes(),
    })
}

pub(crate) fn append_copc_metrics(out: &mut String) {
    let _ = writeln!(out, "# HELP cogzilla_copc_files_opened_total Total COPC files opened.");
    let _ = writeln!(out, "# TYPE cogzilla_copc_files_opened_total counter");
    let _ = writeln!(
        out,
        "cogzilla_copc_files_opened_total {}",
        COPC_METRICS.files_opened.load(Ordering::Relaxed)
    );
    let _ = writeln!(out, "# HELP cogzilla_copc_hierarchy_page_fetches_total Total COPC child hierarchy pages fetched.");
    let _ = writeln!(out, "# TYPE cogzilla_copc_hierarchy_page_fetches_total counter");
    let _ = writeln!(
        out,
        "cogzilla_copc_hierarchy_page_fetches_total {}",
        COPC_METRICS.hier_page_fetches.load(Ordering::Relaxed)
    );
    let _ = writeln!(out, "# HELP cogzilla_copc_chunks_fetched_total Total COPC LAZ voxel chunks fetched.");
    let _ = writeln!(out, "# TYPE cogzilla_copc_chunks_fetched_total counter");
    let _ = writeln!(
        out,
        "cogzilla_copc_chunks_fetched_total {}",
        COPC_METRICS.chunks_fetched.load(Ordering::Relaxed)
    );
    let _ = writeln!(out, "# HELP cogzilla_copc_points_decoded_total Total COPC points decoded from LAZ chunks.");
    let _ = writeln!(out, "# TYPE cogzilla_copc_points_decoded_total counter");
    let _ = writeln!(
        out,
        "cogzilla_copc_points_decoded_total {}",
        COPC_METRICS.points_decoded.load(Ordering::Relaxed)
    );
    let _ = writeln!(out, "# HELP cogzilla_copc_empty_tiles_total COPC tiles with zero intersecting points (204).");
    let _ = writeln!(out, "# TYPE cogzilla_copc_empty_tiles_total counter");
    let _ = writeln!(
        out,
        "cogzilla_copc_empty_tiles_total {}",
        COPC_METRICS.empty_tiles.load(Ordering::Relaxed)
    );
    let _ = writeln!(out, "# HELP cogzilla_copc_preflight_rejections_total COPC requests rejected pre-flight for exceeding point/chunk caps.");
    let _ = writeln!(out, "# TYPE cogzilla_copc_preflight_rejections_total counter");
    let _ = writeln!(
        out,
        "cogzilla_copc_preflight_rejections_total {}",
        COPC_METRICS.preflight_rejects.load(Ordering::Relaxed)
    );
    let _ = writeln!(out, "# HELP cogzilla_copc_file_cache_entries Cached opened COPC files.");
    let _ = writeln!(out, "# TYPE cogzilla_copc_file_cache_entries gauge");
    let _ = writeln!(
        out,
        "cogzilla_copc_file_cache_entries {}",
        copc_file_cache().len()
    );
    let _ = writeln!(out, "# HELP cogzilla_copc_hierarchy_page_cache_bytes Resident bytes in the COPC hierarchy page cache.");
    let _ = writeln!(out, "# TYPE cogzilla_copc_hierarchy_page_cache_bytes gauge");
    let _ = writeln!(
        out,
        "cogzilla_copc_hierarchy_page_cache_bytes {}",
        copc_hier_page_cache().current_bytes()
    );
    let _ = writeln!(out, "# HELP cogzilla_copc_decoded_chunk_cache_bytes Resident bytes in the COPC decoded chunk cache.");
    let _ = writeln!(out, "# TYPE cogzilla_copc_decoded_chunk_cache_bytes gauge");
    let _ = writeln!(
        out,
        "cogzilla_copc_decoded_chunk_cache_bytes {}",
        copc_chunk_cache().current_bytes()
    );
}

// ============================================================================
// Error Mapping
// ============================================================================

#[derive(Debug)]
enum CopcRouteError {
    NoContent,
    BadRequest(String),
    NotFound(String),
    BadGateway(String),
    Io(IoError),
}

impl From<IoError> for CopcRouteError {
    fn from(err: IoError) -> Self {
        Self::Io(err)
    }
}

impl From<CopcError> for CopcRouteError {
    fn from(err: CopcError) -> Self {
        match err {
            CopcError::SizeCapExceeded { .. } => {
                COPC_METRICS.preflight_rejects.fetch_add(1, Ordering::Relaxed);
                Self::BadRequest(err.to_string())
            }
            CopcError::LazDecode(_) => Self::BadGateway(err.to_string()),
            other => Self::BadRequest(other.to_string()),
        }
    }
}

impl From<EngineError> for CopcRouteError {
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
                EngineError::Io(e) => Self::Io(clone_io_error_for_engine(e)),
                other => Self::BadRequest(other.to_string()),
            },
            other => Self::BadRequest(other.to_string()),
        }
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

fn to_engine_err(err: CopcRouteError) -> EngineError {
    match err {
        CopcRouteError::NoContent => EngineError::NoContent,
        CopcRouteError::BadRequest(m) => EngineError::BadRequest(m),
        CopcRouteError::NotFound(m) => EngineError::NotFound(m),
        CopcRouteError::BadGateway(m) => EngineError::BadGateway(m),
        CopcRouteError::Io(e) => EngineError::Io(clone_io_error_for_engine(&e)),
    }
}

fn copc_error_to_response(err: &CopcRouteError) -> super::Resp {
    match err {
        CopcRouteError::NoContent => Response::builder()
            .status(StatusCode::NO_CONTENT)
            .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
            .body(super::RespBody::empty())
            .unwrap(),
        CopcRouteError::BadRequest(msg) => json_error_resp(StatusCode::BAD_REQUEST, msg),
        CopcRouteError::NotFound(msg) => json_error_resp(StatusCode::NOT_FOUND, msg),
        CopcRouteError::BadGateway(msg) => json_error_resp(StatusCode::BAD_GATEWAY, msg),
        CopcRouteError::Io(io_e) => {
            super::error_to_http_response(&EngineError::Io(clone_io_error_for_engine(io_e)))
        }
    }
}

// ============================================================================
// Caches: Opened COPC File Cache, Octree Hierarchy Page LRU, Decoded Chunk LRU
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

enum CopcFreshness {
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

struct OpenedCopc {
    url: String,
    source: CogSource,
    meta: CopcHeaderMetadata,
    laz_vlr: LazVlr,
    root_page: Vec<HierarchyEntry>,
    validator: String,
    remote_validator: Option<RemoteValidator>,
    freshness: CopcFreshness,
    last_used: AtomicU64,
}

impl OpenedCopc {
    async fn fetch_range(&self, start: u64, end: u64) -> Result<Bytes, IoError> {
        Ok(self
            .source
            .fetch_range_with_meta(start, end, self.remote_validator.as_ref())
            .await?
            .bytes)
    }

    fn resolve_crs(
        &self,
        override_crs: Option<&CrsModel>,
        override_epsg: Option<u16>,
    ) -> Result<(CrsModel, Option<u16>, f64), CopcRouteError> {
        let z_unit_metres = self
            .meta
            .parsed_crs
            .as_ref()
            .map_or(1.0, |p| p.z_unit_metres);
        if let Some(crs) = override_crs {
            return Ok((crs.clone(), override_epsg, z_unit_metres));
        }
        if let Some(ref parsed) = self.meta.parsed_crs {
            return Ok((parsed.model.clone(), parsed.epsg, parsed.z_unit_metres));
        }
        Err(CopcRouteError::BadRequest(
            "COPC file has no recognized OGC WKT CRS (pass ?coord_crs=EPSG:<code>)".into(),
        ))
    }

    fn native_bounds_xy(&self) -> [f64; 4] {
        [
            self.meta.las.min_x,
            self.meta.las.min_y,
            self.meta.las.max_x,
            self.meta.las.max_y,
        ]
    }

    fn wgs84_bounds(&self, src_crs: &CrsModel) -> [f64; 4] {
        let [minx, miny, maxx, maxy] = self.native_bounds_xy();
        if src_crs.is_wgs84_degrees() {
            return [minx, miny, maxx, maxy];
        }
        let mut w = f64::INFINITY;
        let mut s = f64::INFINITY;
        let mut e = f64::NEG_INFINITY;
        let mut n = f64::NEG_INFINITY;
        for iy in 0..=4 {
            let y = miny + (maxy - miny) * (iy as f64) / 4.0;
            for ix in 0..=4 {
                let x = minx + (maxx - minx) * (ix as f64) / 4.0;
                let (lon, lat) = src_crs.to_lonlat_deg(x, y);
                if lon.is_finite() && lat.is_finite() {
                    w = w.min(lon);
                    s = s.min(lat);
                    e = e.max(lon);
                    n = n.max(lat);
                }
            }
        }
        if !w.is_finite() || !s.is_finite() || !e.is_finite() || !n.is_finite() {
            [-180.0, -85.051_129, 180.0, 85.051_129]
        } else {
            [w.max(-180.0), s.max(-85.051_129), e.min(180.0), n.min(85.051_129)]
        }
    }

    fn zoom_range(&self, src_crs: &CrsModel) -> (u8, u8) {
        let unit_m = src_crs.linear_unit_metres().max(1e-6);
        let span_m = if src_crs.is_wgs84_degrees() {
            ((self.meta.las.max_x - self.meta.las.min_x) * 111_320.0).max(1.0)
        } else {
            ((self.meta.las.max_x - self.meta.las.min_x).max(self.meta.las.max_y - self.meta.las.min_y)
                * unit_m)
                .max(1.0)
        };
        let root_spacing_m = if src_crs.is_wgs84_degrees() {
            (self.meta.copc_info.spacing * 111_320.0).max(0.05)
        } else {
            (self.meta.copc_info.spacing * unit_m).max(0.05)
        };
        let min_z = ((156_543.033_928 / span_m).log2().floor() as i32).clamp(0, 18) as u8;
        let leaf_spacing_m = (root_spacing_m / 64.0).max(0.05);
        let max_z = ((156_543.033_928 / leaf_spacing_m).log2().ceil() as i32)
            .clamp(i32::from(min_z) + 2, 22) as u8;
        (min_z, max_z)
    }
}

struct CopcFileCache {
    map: DashMap<String, Arc<OpenedCopc>, ahash::RandomState>,
    inflight: DashMap<String, Arc<tokio::sync::Mutex<()>>, ahash::RandomState>,
    budget: ByteBudget,
}

impl CopcFileCache {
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

    fn touch(&self, entry: &OpenedCopc) {
        entry.last_used.store(self.budget.touch(), Ordering::Relaxed);
    }

    fn insert_and_evict(&self, key: String, entry: Arc<OpenedCopc>, max_entries: usize) {
        self.map.insert(key, entry);
        let limit = max_entries.max(1) as u64;
        if (self.map.len() as u64) > limit {
            self.budget.evict_to_limit(self, limit);
        }
    }
}

impl EvictTarget for CopcFileCache {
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

fn copc_file_cache() -> &'static CopcFileCache {
    static CACHE: OnceLock<CopcFileCache> = OnceLock::new();
    CACHE.get_or_init(CopcFileCache::new)
}

struct HierPageEntry {
    entries: Arc<Vec<HierarchyEntry>>,
    bytes: usize,
    last_used: AtomicU64,
}

struct CopcHierPageCache {
    map: DashMap<Arc<str>, HierPageEntry, ahash::RandomState>,
    inflight: DashMap<Arc<str>, Arc<tokio::sync::Mutex<()>>, ahash::RandomState>,
    budget: ByteBudget,
}

impl CopcHierPageCache {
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

    fn get(&self, key: &str) -> Option<Arc<Vec<HierarchyEntry>>> {
        let entry = self.map.get(key)?;
        self.budget.touch_hit(&entry.last_used);
        Some(Arc::clone(&entry.entries))
    }

    fn put(&self, key: Arc<str>, entries: Arc<Vec<HierarchyEntry>>) {
        let bytes = entries.len() * std::mem::size_of::<HierarchyEntry>() + key.len() + 64;
        if (bytes as u64) > self.budget.max_bytes() {
            return;
        }
        let mut now = self.budget.add(bytes as u64);
        let stamp = self.budget.touch();
        if let Some(old) = self.map.insert(
            key,
            HierPageEntry {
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
    ) -> Result<Arc<Vec<HierarchyEntry>>, CopcRouteError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Arc<Vec<HierarchyEntry>>, CopcRouteError>>,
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

impl EvictTarget for CopcHierPageCache {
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

fn copc_hier_page_cache() -> &'static CopcHierPageCache {
    static CACHE: OnceLock<CopcHierPageCache> = OnceLock::new();
    CACHE.get_or_init(|| CopcHierPageCache::new(MAX_HIER_PAGE_CACHE_BYTES))
}

struct DecodedChunkEntry {
    points: Arc<Vec<CopcPoint>>,
    bytes: usize,
    last_used: AtomicU64,
}

struct CopcChunkCache {
    map: DashMap<Arc<str>, DecodedChunkEntry, ahash::RandomState>,
    inflight: DashMap<Arc<str>, Arc<tokio::sync::Mutex<()>>, ahash::RandomState>,
    budget: ByteBudget,
}

impl CopcChunkCache {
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

    fn get(&self, key: &str) -> Option<Arc<Vec<CopcPoint>>> {
        let entry = self.map.get(key)?;
        self.budget.touch_hit(&entry.last_used);
        Some(Arc::clone(&entry.points))
    }

    fn put(&self, key: Arc<str>, points: Arc<Vec<CopcPoint>>) {
        let bytes = points.len() * std::mem::size_of::<CopcPoint>() + key.len() + 64;
        if (bytes as u64) > self.budget.max_bytes() {
            return;
        }
        let mut now = self.budget.add(bytes as u64);
        let stamp = self.budget.touch();
        if let Some(old) = self.map.insert(
            key,
            DecodedChunkEntry {
                points,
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
    ) -> Result<Arc<Vec<CopcPoint>>, CopcRouteError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Arc<Vec<CopcPoint>>, CopcRouteError>>,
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
        if let Ok(ref pts) = res {
            self.put(key_arc.clone(), Arc::clone(pts));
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

impl EvictTarget for CopcChunkCache {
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

fn copc_chunk_cache() -> &'static CopcChunkCache {
    static CACHE: OnceLock<CopcChunkCache> = OnceLock::new();
    CACHE.get_or_init(|| CopcChunkCache::new(MAX_DECODED_CHUNK_CACHE_BYTES))
}

pub(crate) fn clear_copc_cache() {
    copc_file_cache().clear();
    copc_hier_page_cache().clear();
    copc_chunk_cache().clear();
}

// ============================================================================
// Speculative 1-RTT Open + Freshness Revalidation
// ============================================================================

async fn is_cached_fresh(
    io: &cogzilla_io::CogStore,
    entry: &OpenedCopc,
) -> Result<bool, CopcRouteError> {
    match &entry.freshness {
        CopcFreshness::Local {
            path,
            len,
            mtime,
            inode,
        } => {
            let meta = match std::fs::metadata(path) {
                Ok(m) => m,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    copc_file_cache().map.remove(&entry.url);
                    return Err(CopcRouteError::NotFound(entry.url.clone()));
                }
                Err(e) => return Err(CopcRouteError::Io(IoError::Fs(e))),
            };
            let unchanged = meta.len() == *len
                && meta.modified().ok() == *mtime
                && file_inode(&meta) == *inode;
            if !unchanged {
                copc_file_cache().map.remove(&entry.url);
            }
            Ok(unchanged)
        }
        CopcFreshness::Remote {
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
            let elapsed_now = opened_at.elapsed().as_millis() as u64;
            if ttl > Duration::ZERO
                && elapsed_now.saturating_sub(last_checked_ms.load(Ordering::Relaxed))
                    < (ttl.as_millis() as u64)
            {
                return Ok(true);
            }
            if validator.etag.is_none() && validator.last_modified.is_none() {
                copc_file_cache().map.remove(&entry.url);
                return Ok(false);
            }
            match entry.source.revalidate_remote(validator).await {
                Ok(true) => {
                    last_checked_ms.store(opened_at.elapsed().as_millis() as u64, Ordering::Relaxed);
                    Ok(true)
                }
                Ok(false) => {
                    copc_file_cache().map.remove(&entry.url);
                    Ok(false)
                }
                Err(e) => {
                    copc_file_cache().map.remove(&entry.url);
                    Err(CopcRouteError::Io(e))
                }
            }
        }
        CopcFreshness::Cloud => Ok(true),
    }
}

async fn open_copc(io: &cogzilla_io::CogStore, url: &str) -> Result<Arc<OpenedCopc>, CopcRouteError> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err(CopcRouteError::BadRequest(
            "missing required 'url' query parameter".into(),
        ));
    }
    let cache = copc_file_cache();
    if let Some(hit) = cache.map.get(trimmed).map(|e| Arc::clone(e.value()))
        && is_cached_fresh(io, &hit).await?
    {
        cache.touch(&hit);
        return Ok(hit);
    }

    let lock = cache.acquire_lock(trimmed);
    let _guard = lock.lock().await;
    if let Some(hit) = cache.map.get(trimmed).map(|e| Arc::clone(e.value()))
        && is_cached_fresh(io, &hit).await?
    {
        cache.touch(&hit);
        drop(_guard);
        cache.release_lock(trimmed, &lock);
        return Ok(hit);
    }

    let opened_res: Result<Arc<OpenedCopc>, CopcRouteError> = async {
        let source = io.open_source(trimmed)?;
        match &source {
            CogSource::LocalMmap { mmap } => {
                let local_path = cogzilla_io::resolve_local_or_reject_scheme(trimmed)?;
                let meta = std::fs::metadata(local_path).map_err(IoError::Fs)?;
                let prefix_len = mmap.len().min(SPECULATIVE_OPEN_BYTES as usize);
                let (copc_meta, root_hier_bytes) = match parse_copc_prefix(&mmap[..prefix_len])? {
                    PrefixParseResult::Parsed {
                        meta,
                        root_hier_bytes,
                    } => (*meta, root_hier_bytes),
                    PrefixParseResult::NeedMorePrefix(need) => {
                        let end = (need as usize).min(mmap.len());
                        match parse_copc_prefix(&mmap[..end])? {
                            PrefixParseResult::Parsed {
                                meta,
                                root_hier_bytes,
                            } => (*meta, root_hier_bytes),
                            PrefixParseResult::NeedMorePrefix(_) => {
                                return Err(CopcRouteError::BadRequest(
                                    "COPC VLR block truncated at EOF".into(),
                                ));
                            }
                        }
                    }
                };
                let laz_vlr = parse_laz_vlr(&copc_meta.laz_vlr_bytes)?;
                let hier_slice = if let Some(ref bytes) = root_hier_bytes {
                    bytes.as_slice()
                } else {
                    let start = copc_meta.copc_info.root_hier_offset as usize;
                    let end = start.saturating_add(copc_meta.copc_info.root_hier_size as usize);
                    if end > mmap.len() {
                        return Err(CopcRouteError::BadRequest(
                            "COPC root hierarchy extends past EOF".into(),
                        ));
                    }
                    &mmap[start..end]
                };
                let root_page = parse_hierarchy_page(hier_slice)?;
                let mtime_ns = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_nanos())
                    .unwrap_or(0);
                let validator = format!("fs:{}:{mtime_ns}:{}", meta.len(), file_inode(&meta));
                let freshness = CopcFreshness::Local {
                    path: PathBuf::from(local_path),
                    len: meta.len(),
                    mtime: meta.modified().ok(),
                    inode: file_inode(&meta),
                };
                Ok(Arc::new(OpenedCopc {
                    url: trimmed.to_string(),
                    source,
                    meta: copc_meta,
                    laz_vlr,
                    root_page,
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
                // 1-RTT speculative 128 KiB prefix GET.
                let first = source
                    .fetch_range_with_meta(0, SPECULATIVE_OPEN_BYTES, None)
                    .await?;
                let rv = RemoteValidator {
                    etag: first.etag.clone(),
                    last_modified: first.last_modified.clone(),
                };
                let (copc_meta, root_hier_bytes) = match parse_copc_prefix(&first.bytes)? {
                    PrefixParseResult::Parsed {
                        meta,
                        root_hier_bytes,
                    } => (*meta, root_hier_bytes),
                    PrefixParseResult::NeedMorePrefix(need) => {
                        if need > 16 * 1024 * 1024 {
                            return Err(CopcRouteError::BadRequest(
                                "COPC VLR table exceeds 16 MiB limit".into(),
                            ));
                        }
                        let tail = source
                            .fetch_range_with_meta(first.bytes.len() as u64, need, Some(&rv))
                            .await?;
                        let mut full_prefix = Vec::with_capacity(first.bytes.len() + tail.bytes.len());
                        full_prefix.extend_from_slice(&first.bytes);
                        full_prefix.extend_from_slice(&tail.bytes);
                        match parse_copc_prefix(&full_prefix)? {
                            PrefixParseResult::Parsed {
                                meta,
                                root_hier_bytes,
                            } => (*meta, root_hier_bytes),
                            PrefixParseResult::NeedMorePrefix(_) => {
                                return Err(CopcRouteError::BadGateway(
                                    "COPC VLR read truncated".into(),
                                ));
                            }
                        }
                    }
                };
                let laz_vlr = parse_laz_vlr(&copc_meta.laz_vlr_bytes)?;
                let root_bytes = if let Some(b) = root_hier_bytes {
                    b
                } else {
                    let start = copc_meta.copc_info.root_hier_offset;
                    let sz = copc_meta.copc_info.root_hier_size;
                    if sz > 32 * 1024 * 1024 {
                        return Err(CopcRouteError::BadRequest(
                            "COPC root hierarchy page exceeds 32 MiB limit".into(),
                        ));
                    }
                    let fetched = source
                        .fetch_range_with_meta(start, start.saturating_add(sz), Some(&rv))
                        .await?
                        .bytes;
                    if (fetched.len() as u64) < sz {
                        return Err(CopcRouteError::BadGateway(
                            "COPC root hierarchy read truncated".into(),
                        ));
                    }
                    fetched.to_vec()
                };
                let root_page = parse_hierarchy_page(&root_bytes)?;
                let open_gen = COPC_METRICS.files_opened.load(Ordering::Relaxed) + 1;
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
                let remote_validator =
                    (rv.etag.is_some() || rv.last_modified.is_some()).then_some(rv.clone());
                let freshness = if is_http {
                    CopcFreshness::Remote {
                        validator: rv,
                        opened_at: Instant::now(),
                        last_checked_ms: AtomicU64::new(0),
                        revalidate_lock: tokio::sync::Mutex::new(()),
                    }
                } else {
                    CopcFreshness::Cloud
                };
                Ok(Arc::new(OpenedCopc {
                    url: trimmed.to_string(),
                    source,
                    meta: copc_meta,
                    laz_vlr,
                    root_page,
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
            COPC_METRICS.files_opened.fetch_add(1, Ordering::Relaxed);
            cache.insert_and_evict(trimmed.to_string(), Arc::clone(&arc), io.max_open_uris());
            drop(_guard);
            cache.release_lock(trimmed, &lock);
            Ok(arc)
        }
        Err(e) => {
            drop(_guard);
            cache.release_lock(trimmed, &lock);
            Err(e)
        }
    }
}

async fn open_with_retry_once(
    io: &cogzilla_io::CogStore,
    url: &str,
) -> Result<Arc<OpenedCopc>, CopcRouteError> {
    open_copc(io, url).await
}

// ============================================================================
// Octree Resolution & Chunk Fetching (with Pre-Flight Caps)
// ============================================================================

async fn fetch_hier_page(
    copc: &OpenedCopc,
    offset: u64,
    byte_size: u64,
) -> Result<Arc<Vec<HierarchyEntry>>, CopcRouteError> {
    let key = format!("{}#{}@h:{offset}:{byte_size}", copc.url, copc.validator);
    copc_hier_page_cache()
        .get_or_fetch(&key, || async {
            let raw = copc
                .fetch_range(offset, offset.saturating_add(byte_size))
                .await?;
            if (raw.len() as u64) < byte_size {
                return Err(CopcRouteError::BadGateway(
                    "COPC child hierarchy page truncated".into(),
                ));
            }
            COPC_METRICS.hier_page_fetches.fetch_add(1, Ordering::Relaxed);
            let parsed = parse_hierarchy_page(&raw[..byte_size as usize])?;
            Ok(Arc::new(parsed))
        })
        .await
}

async fn fetch_and_decode_chunk(
    copc: &OpenedCopc,
    offset: u64,
    byte_size: u64,
    point_count: u64,
    z_unit_metres: f64,
) -> Result<Arc<Vec<CopcPoint>>, CopcRouteError> {
    let key = format!(
        "{}#{}@c:{offset}:{byte_size}:{point_count}:{z_unit_metres:.12}",
        copc.url, copc.validator
    );
    copc_chunk_cache()
        .get_or_fetch(&key, || async {
            let raw = copc
                .fetch_range(offset, offset.saturating_add(byte_size))
                .await?;
            if (raw.len() as u64) < byte_size {
                return Err(CopcRouteError::BadGateway(
                    "COPC LAZ chunk read truncated".into(),
                ));
            }
            COPC_METRICS.chunks_fetched.fetch_add(1, Ordering::Relaxed);
            let pts = decode_copc_chunk(
                &raw[..byte_size as usize],
                point_count as usize,
                &copc.meta.las,
                &copc.laz_vlr,
                z_unit_metres,
            )?;
            COPC_METRICS
                .points_decoded
                .fetch_add(pts.len() as u64, Ordering::Relaxed);
            Ok(Arc::new(pts))
        })
        .await
}

async fn query_copc_chunks_with_keys(
    copc: &OpenedCopc,
    src_bbox: [f64; 4],
    target_gsd: f64,
    max_points: u64,
    max_chunks: u64,
) -> Result<Vec<(VoxelKey, Arc<Vec<CopcPoint>>)>, CopcRouteError> {
    let mut octree = OctreeState::new(copc.root_page.clone());
    let target_depth = select_octree_depth(
        copc.meta.copc_info.spacing,
        target_gsd,
        MAX_OCTREE_DEPTH,
    );

    let plan = loop {
        let p = plan_octree_traversal(
            &octree,
            &copc.meta.copc_info,
            src_bbox,
            target_depth,
            max_points,
            max_chunks,
        )?;
        if p.pending_pages.is_empty() {
            break p;
        }
        let page_futs = p.pending_pages.iter().map(|pg| async move {
            let entries = fetch_hier_page(copc, pg.offset, pg.byte_size).await?;
            Ok::<_, CopcRouteError>((pg.offset, pg.byte_size, entries))
        });
        for res in join_all(page_futs).await {
            let (off, sz, entries) = res?;
            octree.insert_child_page(off, sz, (*entries).clone());
        }
    };

    if plan.chunks.is_empty() {
        return Ok(Vec::new());
    }

    let z_unit_metres = copc
        .meta
        .parsed_crs
        .as_ref()
        .map_or(1.0, |p| p.z_unit_metres);
    let chunk_futs = plan.chunks.iter().map(|ch| async move {
        let pts = fetch_and_decode_chunk(copc, ch.offset, ch.byte_size, ch.point_count, z_unit_metres).await?;
        Ok::<_, CopcRouteError>((ch.key, pts))
    });
    let mut decoded = Vec::with_capacity(plan.chunks.len());
    for res in join_all(chunk_futs).await {
        decoded.push(res?);
    }
    Ok(decoded)
}

async fn query_copc_chunks(
    copc: &OpenedCopc,
    src_bbox: [f64; 4],
    target_gsd: f64,
    max_points: u64,
    max_chunks: u64,
) -> Result<Vec<Arc<Vec<CopcPoint>>>, CopcRouteError> {
    let keyed = query_copc_chunks_with_keys(copc, src_bbox, target_gsd, max_points, max_chunks).await?;
    Ok(keyed.into_iter().map(|(_, pts)| pts).collect())
}

// ============================================================================
// Coordinate Mapping & Splat -> BandSource Pipeline
// ============================================================================

#[inline]
fn bboxes_overlap(a: [f64; 4], b: [f64; 4]) -> bool {
    a[0] <= b[2] && a[2] >= b[0] && a[1] <= b[3] && a[3] >= b[1]
}

fn project_bbox_5x5(bbox: [f64; 4], from: &CrsModel, to: &CrsModel) -> Option<[f64; 4]> {
    if (from.is_wgs84_degrees() && to.is_wgs84_degrees())
        || (from.is_web_mercator() && to.is_web_mercator())
    {
        return Some(bbox);
    }
    let mut minx = f64::INFINITY;
    let mut miny = f64::INFINITY;
    let mut maxx = f64::NEG_INFINITY;
    let mut maxy = f64::NEG_INFINITY;
    for iy in 0..=4 {
        let y = bbox[1] + (bbox[3] - bbox[1]) * (iy as f64) / 4.0;
        for ix in 0..=4 {
            let x = bbox[0] + (bbox[2] - bbox[0]) * (ix as f64) / 4.0;
            let (lon, lat) = if from.is_wgs84_degrees() {
                (x, y)
            } else {
                from.to_lonlat_deg(x, y)
            };
            if !lon.is_finite() || !lat.is_finite() {
                continue;
            }
            let (tx, ty) = if to.is_wgs84_degrees() {
                (lon, lat)
            } else if matches!(to, CrsModel::Epsg3857) {
                lonlat_deg_to_mercator(lon, lat)
            } else {
                to.from_lonlat_deg(lon, lat)
            };
            if tx.is_finite() && ty.is_finite() {
                minx = minx.min(tx);
                miny = miny.min(ty);
                maxx = maxx.max(tx);
                maxy = maxy.max(ty);
            }
        }
    }
    if minx.is_finite() && miny.is_finite() && maxx > minx && maxy > miny {
        Some([minx, miny, maxx, maxy])
    } else {
        None
    }
}

fn pixel_size_and_area_metres(dst_crs: &CrsModel, dst_bbox: [f64; 4], w: u32, h: u32) -> (f32, f64) {
    let dx = (dst_bbox[2] - dst_bbox[0]) / (f64::from(w.max(1)));
    let dy = (dst_bbox[3] - dst_bbox[1]) / (f64::from(h.max(1)));
    if dst_crs.is_wgs84_degrees() {
        let mid_lat = (0.5 * (dst_bbox[1] + dst_bbox[3])).clamp(-89.9, 89.9);
        let (mx_deg, my_deg) = cogzilla_proj::Ellipsoid::WGS84.meters_per_degree(mid_lat);
        let mx = (dx * mx_deg).abs();
        let my = (dy * my_deg).abs();
        ((0.5 * (mx + my)) as f32, mx * my)
    } else {
        let u = dst_crs.linear_unit_metres();
        let mx = (dx * u).abs();
        let my = (dy * u).abs();
        ((0.5 * (mx + my)) as f32, mx * my)
    }
}

fn splat_options_from_params(cp: &CopcParams) -> SplatOptions {
    let mut opts = SplatOptions::new(cp.mode);
    opts.classes = cp.classes;
    opts.return_filter = cp.return_filter;
    if let Some(mf) = cp.max_fill_px {
        opts.max_fill_px = mf;
    }
    opts.intensity_max = cp.intensity_max;
    opts
}

async fn splat_copc_halo_band(
    copc: &OpenedCopc,
    src_crs: &CrsModel,
    dst_crs: &CrsModel,
    dst_bbox: [f64; 4],
    out_w: u32,
    out_h: u32,
    halo_px: u32,
    opts: &SplatOptions,
) -> Result<Option<(DecodedBand, f32)>, CopcRouteError> {
    let dx = (dst_bbox[2] - dst_bbox[0]) / f64::from(out_w.max(1));
    let dy = (dst_bbox[3] - dst_bbox[1]) / f64::from(out_h.max(1));
    let padded_w = out_w + 2 * halo_px;
    let padded_h = out_h + 2 * halo_px;
    let padded_bbox = [
        dst_bbox[0] - f64::from(halo_px) * dx,
        dst_bbox[1] - f64::from(halo_px) * dy,
        dst_bbox[2] + f64::from(halo_px) * dx,
        dst_bbox[3] + f64::from(halo_px) * dy,
    ];

    let Some(src_bbox_raw) = project_bbox_5x5(padded_bbox, dst_crs, src_crs) else {
        return Ok(None);
    };
    let gsd_x = (src_bbox_raw[2] - src_bbox_raw[0]) / f64::from(padded_w.max(1));
    let gsd_y = (src_bbox_raw[3] - src_bbox_raw[1]) / f64::from(padded_h.max(1));
    let target_gsd = gsd_x.min(gsd_y).max(1e-6);
    let idw_pad = (f64::from(opts.max_fill_px) + 2.0) * target_gsd;
    let query_bbox = [
        src_bbox_raw[0] - idw_pad,
        src_bbox_raw[1] - idw_pad,
        src_bbox_raw[2] + idw_pad,
        src_bbox_raw[3] + idw_pad,
    ];

    if !bboxes_overlap(query_bbox, copc.native_bounds_xy()) {
        return Ok(None);
    }

    let cfg = crate::config::Config::global();
    let chunks = query_copc_chunks(
        copc,
        query_bbox,
        target_gsd,
        cfg.copc_max_points_per_req as u64,
        cfg.copc_max_chunks_per_req as u64,
    )
    .await?;
    if chunks.is_empty() {
        return Ok(None);
    }

    let (pixel_size_m, cell_area_m2) = pixel_size_and_area_metres(dst_crs, dst_bbox, out_w, out_h);
    let chunk_refs: Vec<&[CopcPoint]> = chunks.iter().map(|c| c.as_slice()).collect();
    let grid_spec = SplatGridSpec {
        width: padded_w,
        height: padded_h,
        dst_bbox: padded_bbox,
        src_cull_bbox: query_bbox,
        cell_area_m2,
    };
    let values = splat_points_to_f32(&chunk_refs, src_crs, dst_crs, &grid_spec, opts);
    let band = splat_points_to_band(&values, padded_w, padded_h);
    if band.stats.all_nodata {
        return Ok(None);
    }
    Ok(Some((band, pixel_size_m)))
}

// ============================================================================
// HTTP Route Dispatch
// ============================================================================

pub(super) async fn handle<B>(
    ctx: super::RequestCtx<'_>,
    method: Method,
    sub: &[&str],
    pq: ParsedQuery,
    cp: CopcParams,
    req: Request<B>,
) -> super::Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let super::RequestCtx {
        engine,
        path,
        raw_query,
        host,
        forwarded_prefix,
        if_none_match,
    } = ctx;

    if let Some(ref err_msg) = cp.param_error {
        return copc_error_to_response(&CopcRouteError::BadRequest(err_msg.clone()));
    }
    if cp.profile_native && sub != ["profile"] {
        return copc_error_to_response(&CopcRouteError::BadRequest(
            "mode=native is only valid on POST /copc/profile".into(),
        ));
    }

    let url = pq.urls.last().map(String::as_str).unwrap_or("");
    if (method == Method::GET || method == Method::POST) && sub == ["statistics"] {
        let resp = match handle_statistics(engine, &method, url, &pq, &cp, req).await {
            Ok(r) => r,
            Err(e) => copc_error_to_response(&e),
        };
        return resp;
    }
    if sub == ["statistics"] {
        return super::method_not_allowed_resp("GET, HEAD, POST");
    }
    if sub == ["points"] {
        if method != Method::POST {
            return super::method_not_allowed_resp("POST");
        }
        return match handle_points(engine, url, &pq, &cp, req).await {
            Ok(r) => r,
            Err(e) => copc_error_to_response(&e),
        };
    }
    if sub == ["profile"] {
        if method != Method::POST {
            return super::method_not_allowed_resp("POST");
        }
        return match handle_profile(engine, url, &pq, &cp, raw_query, req).await {
            Ok(r) => r,
            Err(e) => copc_error_to_response(&e),
        };
    }

    if method != Method::GET {
        return super::method_not_allowed_resp("GET, HEAD");
    }

    let res = match sub {
        ["info"] => handle_info(&engine.store, url, &pq, &cp, false).await,
        ["info.geojson"] => handle_info(&engine.store, url, &pq, &cp, true).await,
        ["bounds"] => handle_bounds(&engine.store, url, &pq).await,
        ["tiles"] => handle_ogc_tiles_list(&engine.store, url, host, forwarded_prefix, raw_query, &pq).await,
        ["tiles", tms] => handle_ogc_tileset(&engine.store, url, tms, host, forwarded_prefix, raw_query, &pq).await,
        ["tilejson.json"] => handle_tilejson(&engine.store, url, "WebMercatorQuad", host, raw_query, &pq).await,
        [tms, "tilejson.json"] => handle_tilejson(&engine.store, url, tms, host, raw_query, &pq).await,
        ["WMTSCapabilities.xml"] => {
            handle_wmts(&engine.store, url, "WebMercatorQuad", host, raw_query, &pq).await
        }
        [tms, "WMTSCapabilities.xml"] => handle_wmts(&engine.store, url, tms, host, raw_query, &pq).await,
        ["map.html"] => handle_map_html(&engine.store, url, "WebMercatorQuad", host, raw_query).await,
        [tms, "map.html"] => handle_map_html(&engine.store, url, tms, host, raw_query).await,
        ["point", coords] => {
            handle_point(&engine.store, url, &super::percent_decode(coords), &pq, &cp).await
        }
        ["contours"] => handle_contours(engine, url, &pq, &cp, if_none_match).await,
        ["tiles", zs, xs, ys] => {
            handle_tile(engine, url, path, "WebMercatorQuad", zs, xs, ys, &pq, &cp, raw_query, if_none_match).await
        }
        ["tiles", tms, zs, xs, ys] => {
            handle_tile(engine, url, path, tms, zs, xs, ys, &pq, &cp, raw_query, if_none_match).await
        }
        [p] if *p == "preview" || p.starts_with("preview.") => {
            let ext_opt = p.strip_prefix("preview.");
            handle_preview(engine, url, None, ext_opt, &pq, &cp, if_none_match).await
        }
        ["preview", dims_ext] => {
            let (w, h, ext_opt) = match parse_wxh_ext(dims_ext) {
                Ok(v) => v,
                Err(e) => return copc_error_to_response(&CopcRouteError::BadRequest(e)),
            };
            handle_preview(engine, url, Some((w, h)), ext_opt, &pq, &cp, if_none_match).await
        }
        ["bbox", bbox_seg] => {
            let Some((raw_bbox, ext_opt)) = parse_bbox4(bbox_seg) else {
                return copc_error_to_response(&CopcRouteError::BadRequest(
                    "expected /copc/bbox/{minx},{miny},{maxx},{maxy}.{ext}".into(),
                ));
            };
            handle_bbox(engine, url, raw_bbox, None, ext_opt, &pq, &cp, if_none_match).await
        }
        ["bbox", bbox_seg, dims_ext] => {
            let Some((raw_bbox, _)) = parse_bbox4(bbox_seg) else {
                return copc_error_to_response(&CopcRouteError::BadRequest(
                    "invalid bbox coordinates".into(),
                ));
            };
            let (w, h, ext_opt) = match parse_wxh_ext(dims_ext) {
                Ok(v) => v,
                Err(e) => return copc_error_to_response(&CopcRouteError::BadRequest(e)),
            };
            handle_bbox(engine, url, raw_bbox, Some((w, h)), ext_opt, &pq, &cp, if_none_match).await
        }
        _ => Err(CopcRouteError::NotFound(format!("unknown COPC route {path}"))),
    };
    match res {
        Ok(resp) => {
            if resp.status() == StatusCode::NOT_MODIFIED {
                engine.stats.http_304_not_modified.fetch_add(1, Ordering::Relaxed);
            }
            resp
        }
        Err(e) => copc_error_to_response(&e),
    }
}

fn json_ok(val: &Value, content_type: &'static str) -> super::Resp {
    let body = serde_json::to_vec(val).unwrap_or_default();
    let mut resp = plain_resp(StatusCode::OK, Bytes::from(body), content_type);
    append_vary_accept(resp.headers_mut());
    resp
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
        return Response::builder()
            .status(StatusCode::NOT_MODIFIED)
            .header(ETAG, etag_hv)
            .header(CACHE_CONTROL, cc)
            .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
            .body(super::RespBody::empty())
            .unwrap();
    }
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, HeaderValue::from_static(content_type))
        .header(ETAG, etag_hv)
        .header(CACHE_CONTROL, cc)
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
        .body(super::RespBody::Full(Full::new(bytes)))
        .unwrap()
}

// ============================================================================
// Metadata & Discovery Endpoints
// ============================================================================

async fn handle_info(
    io: &cogzilla_io::CogStore,
    url: &str,
    pq: &ParsedQuery,
    cp: &CopcParams,
    as_geojson: bool,
) -> Result<super::Resp, CopcRouteError> {
    let copc = open_with_retry_once(io, url).await?;
    let (src_crs, src_epsg, z_unit_metres) =
        copc.resolve_crs(pq.coord_crs.as_ref(), pq.coord_crs_epsg)?;
    let wgs84 = copc.wgs84_bounds(&src_crs);
    let (minzoom, maxzoom) = copc.zoom_range(&src_crs);
    let (bounds, crs_uri) = if let Some((ref dst, dst_epsg)) = pq.bounds_crs {
        (
            reproject_wgs84_bounds(wgs84, dst)?,
            format!("http://www.opengis.net/def/crs/EPSG/0/{dst_epsg}"),
        )
    } else if let Some(code) = src_epsg {
        (wgs84, format!("http://www.opengis.net/def/crs/EPSG/0/{code}"))
    } else {
        (wgs84, "http://www.opengis.net/def/crs/EPSG/0/4326".to_string())
    };
    let mut info = json!({
        "bounds": bounds,
        "wgs84_bounds": wgs84,
        "native_bounds": copc.native_bounds_xy(),
        "z_bounds_m": [copc.meta.las.min_z * z_unit_metres, copc.meta.las.max_z * z_unit_metres],
        "z_unit_metres": z_unit_metres,
        "minzoom": minzoom,
        "maxzoom": maxzoom,
        "band_descriptions": [["b1", cp.mode.band_description()]],
        "dtype": "float32",
        "driver": "COPC",
        "crs": crs_uri,
        "epsg": src_epsg,
        "las_version": format!("{}.{}", copc.meta.las.version_major, copc.meta.las.version_minor),
        "point_data_format": copc.meta.las.point_data_format,
        "point_data_record_length": copc.meta.las.point_data_record_length,
        "point_count": copc.meta.las.point_count,
        "copc_info": {
            "center": [copc.meta.copc_info.center_x, copc.meta.copc_info.center_y, copc.meta.copc_info.center_z],
            "halfsize": copc.meta.copc_info.halfsize,
            "spacing": copc.meta.copc_info.spacing,
        },
        "mode": cp.mode.as_str(),
    });
    if let Some(ref wkt) = copc.meta.wkt_crs {
        info["wkt"] = json!(wkt);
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
) -> Result<super::Resp, CopcRouteError> {
    let copc = open_with_retry_once(io, url).await?;
    let (src_crs, _, _) = copc.resolve_crs(pq.coord_crs.as_ref(), pq.coord_crs_epsg)?;
    let wgs84 = copc.wgs84_bounds(&src_crs);
    let bounds = if let Some((ref dst, _)) = pq.bounds_crs {
        reproject_wgs84_bounds(wgs84, dst)?
    } else {
        wgs84
    };
    Ok(json_ok(&json!({ "bounds": bounds }), "application/json"))
}

async fn handle_ogc_tiles_list(
    io: &cogzilla_io::CogStore,
    url: &str,
    host: &str,
    forwarded_prefix: &str,
    raw_query: &str,
    pq: &ParsedQuery,
) -> Result<super::Resp, CopcRouteError> {
    let bounds = if !url.is_empty() {
        let copc = open_with_retry_once(io, url).await?;
        copc.resolve_crs(pq.coord_crs.as_ref(), pq.coord_crs_epsg)
            .ok()
            .map(|(crs, _, _)| copc.wgs84_bounds(&crs))
    } else {
        None
    };
    Ok(json_ok(
        &build_ogc_tilesets_list(host, forwarded_prefix, "copc", raw_query, bounds),
        "application/json",
    ))
}

async fn handle_ogc_tileset(
    io: &cogzilla_io::CogStore,
    url: &str,
    tms_id: &str,
    host: &str,
    forwarded_prefix: &str,
    raw_query: &str,
    pq: &ParsedQuery,
) -> Result<super::Resp, CopcRouteError> {
    let Some(tms_def) = crate::tms::lookup_tms(tms_id) else {
        return Err(CopcRouteError::NotFound(format!(
            "unknown TileMatrixSet '{tms_id}'"
        )));
    };
    let (bounds, minz, maxz) = if !url.is_empty() {
        let copc = open_with_retry_once(io, url).await?;
        let (crs, _, _) = copc.resolve_crs(pq.coord_crs.as_ref(), pq.coord_crs_epsg)?;
        let (dmin, dmax) = copc.zoom_range(&crs);
        let mn = pq.minzoom.unwrap_or(dmin);
        let mx = pq.maxzoom.unwrap_or(dmax).max(mn);
        (Some(copc.wgs84_bounds(&crs)), Some(mn), Some(mx))
    } else {
        (None, pq.minzoom, pq.maxzoom)
    };
    Ok(json_ok(
        &build_ogc_tileset_json(
            host,
            forwarded_prefix,
            "copc",
            tms_def,
            raw_query,
            bounds,
            minz,
            maxz,
        ),
        "application/json",
    ))
}

async fn handle_tilejson(
    io: &cogzilla_io::CogStore,
    url: &str,
    tms_id: &str,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
) -> Result<super::Resp, CopcRouteError> {
    if crate::tms::lookup_tms(tms_id).is_none() {
        return Err(CopcRouteError::BadRequest(format!(
            "tile matrix set '{tms_id}' is not supported (see /tileMatrixSets)"
        )));
    }
    let copc = open_with_retry_once(io, url).await?;
    let (src_crs, _, _) = copc.resolve_crs(pq.coord_crs.as_ref(), pq.coord_crs_epsg)?;
    let bounds = copc.wgs84_bounds(&src_crs);
    let (minzoom, maxzoom) = copc.zoom_range(&src_crs);
    let center = [
        0.5 * (bounds[0] + bounds[2]),
        0.5 * (bounds[1] + bounds[3]),
        f64::from(minzoom.saturating_add(maxzoom) / 2),
    ];
    let mut tj = json!({
        "tilejson": "3.0.0",
        "name": url,
        "version": "1.0.0",
        "scheme": "xyz",
        "tiles": [],
        "minzoom": minzoom,
        "maxzoom": maxzoom,
        "bounds": bounds,
        "center": center,
    });
    super::apply_tilejson_overrides(&mut tj, pq, host, "copc", tms_id, raw_query);
    Ok(json_ok(&tj, "application/json"))
}

async fn handle_map_html(
    io: &cogzilla_io::CogStore,
    url: &str,
    tms_id: &str,
    host: &str,
    raw_query: &str,
) -> Result<super::Resp, CopcRouteError> {
    if crate::tms::lookup_tms(tms_id).is_none() {
        return Err(CopcRouteError::BadRequest(format!(
            "tile matrix set '{tms_id}' is not supported (see /tileMatrixSets)"
        )));
    }
    let _ = open_with_retry_once(io, url).await?;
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
    let tj_url = format!("{origin}/copc/{tms_id}/tilejson.json{qs}");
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
) -> Result<super::Resp, CopcRouteError> {
    if crate::tms::lookup_tms(tms_id).is_none() {
        return Err(CopcRouteError::BadRequest(format!(
            "tile matrix set '{tms_id}' is not supported (see /tileMatrixSets)"
        )));
    }
    let copc = open_with_retry_once(io, url).await?;
    let (src_crs, _, _) = copc.resolve_crs(pq.coord_crs.as_ref(), pq.coord_crs_epsg)?;
    let bounds = copc.wgs84_bounds(&src_crs);
    let (def_min, def_max) = copc.zoom_range(&src_crs);
    let (minzoom, maxzoom) = match (pq.minzoom, pq.maxzoom) {
        (Some(mn), Some(mx)) => (mn, mx.max(mn)),
        (Some(mn), None) => (mn, def_max.max(mn)),
        (None, Some(mx)) => (def_min.min(mx), mx),
        (None, None) => (def_min, def_max),
    };
    let tile_format = pq
        .tile_format
        .as_deref()
        .or(pq.format_param.as_deref())
        .unwrap_or("png");
    let tile_scale = pq.tile_scale.unwrap_or(1).clamp(1, 4);
    let tile_query = super::filter_tile_template_query(raw_query);
    let xml = build_wmts_capabilities(
        host,
        "copc",
        tms_id,
        url,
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
// Tile, Preview & Bbox Rendering via BandSource -> cogzilla-kernel / cogzilla-gpu
// ============================================================================

fn apply_default_copc_rescale(
    bands: &mut BandRequest,
    copc: &OpenedCopc,
    band: &DecodedBand,
    cp: &CopcParams,
    z_unit_metres: f64,
    pq: &ParsedQuery,
) {
    if !pq.rescale.is_empty() {
        return;
    }
    if let BandRequest::Single { rescale, .. } = bands {
        let (lo, hi) = match cp.mode {
            CopcMode::Dsm | CopcMode::Dtm => {
                let lo = (copc.meta.las.min_z * z_unit_metres) as f32;
                let hi = (copc.meta.las.max_z * z_unit_metres) as f32;
                if hi > lo { (lo, hi) } else { (band.stats.min, band.stats.max) }
            }
            CopcMode::Chm => {
                let span = ((copc.meta.las.max_z - copc.meta.las.min_z) * z_unit_metres) as f32;
                if span > 0.0 { (0.0, span) } else { (0.0, band.stats.max.max(1.0)) }
            }
            CopcMode::Intensity | CopcMode::Density => {
                if band.stats.max > band.stats.min {
                    (band.stats.min, band.stats.max)
                } else {
                    (0.0, band.stats.max.max(1.0))
                }
            }
        };
        if lo.is_finite() && hi.is_finite() && hi > lo {
            *rescale = (lo, hi);
        }
    }
}

fn build_halo_coord_plan<const N: usize>(halo_px: u32) -> CoordPlan<N> {
    let mut u = Box::new([0.0f32; N]);
    let mut v = Box::new([0.0f32; N]);
    let h = halo_px as f32;
    for i in 0..N {
        let pos = h + (i as f32);
        u[i] = pos;
        v[i] = pos;
    }
    let max_idx = (halo_px as i32) + (N as i32) - 1;
    CoordPlan::Separable1D {
        u,
        v,
        src_min_col: halo_px as i32,
        src_max_col: max_idx,
        src_min_row: halo_px as i32,
        src_max_row: max_idx,
        all_in_bounds: true,
    }
}

async fn render_band_to_output(
    engine: &Arc<TileEngine>,
    band: &DecodedBand,
    halo_px: u32,
    out_w: u32,
    out_h: u32,
    pixel_size_m: f32,
    bands: &BandRequest,
    pq: &ParsedQuery,
    eff_fmt: OutputFormat,
    color_formula: Option<&ColorFormula>,
    custom_cmap: Option<&CustomColormap>,
) -> Result<Bytes, CopcRouteError> {
    let blocks = [Some(band)];
    let mut src = cogzilla_kernel::BandSource::new(
        band.width,
        band.height,
        band.width,
        band.height,
        0,
        0,
        1,
        1,
        &blocks,
    );
    if let Some(nd) = pq.nodata {
        src = src.with_nodata_override(Some(nd));
    }

    let needs_post_rgba = color_formula.is_some()
        || custom_cmap.is_some()
        || !pq.return_mask
        || out_w != out_h
        || (out_w != 256 && out_w != 512);

    if !needs_post_rgba && (out_w == 256 || out_w == 512) {
        if out_w == 256 {
            return dispatch_copc_n::<256>(
                engine,
                &src,
                halo_px,
                band.width,
                band.height,
                bands,
                pixel_size_m,
                pq.resample,
                eff_fmt,
            )
            .await;
        }
        return dispatch_copc_n::<512>(
            engine,
            &src,
            halo_px,
            band.width,
            band.height,
            bands,
            pixel_size_m,
            pq.resample,
            eff_fmt,
        )
        .await;
    }

    render_copc_general(
        &src,
        halo_px,
        out_w,
        out_h,
        pixel_size_m,
        bands,
        pq,
        eff_fmt,
        color_formula,
        custom_cmap,
    )
}

#[allow(clippy::too_many_arguments)]
async fn dispatch_copc_n<const N: usize>(
    engine: &Arc<TileEngine>,
    src: &cogzilla_kernel::BandSource<'_>,
    halo_px: u32,
    grid_w: u32,
    grid_h: u32,
    bands: &BandRequest,
    pixel_size_m: f32,
    resample: ResampleMode,
    format: OutputFormat,
) -> Result<Bytes, CopcRouteError> {
    let plan = build_halo_coord_plan::<N>(halo_px);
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
            rescale, colormap, ..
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
                    return Err(CopcRouteError::BadRequest(format!(
                        "expression references band b{b}, but COPC raster has 1 band"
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
            let ifd_dims = (grid_w, grid_h);
            Ok(run_cpu_render(N, resample, || {
                render_expr_vm::<N>(&plan, std::slice::from_ref(src), prog, &style, ifd_dims)
            })
            .await)
        }
        _ => Err(CopcRouteError::BadRequest(
            "requested multi-band operation is not supported on 1-band COPC surface".into(),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn render_copc_general(
    src: &cogzilla_kernel::BandSource<'_>,
    halo_px: u32,
    out_w: u32,
    out_h: u32,
    pixel_size_m: f32,
    bands: &BandRequest,
    pq: &ParsedQuery,
    format: OutputFormat,
    color_formula: Option<&ColorFormula>,
    custom_cmap: Option<&CustomColormap>,
) -> Result<Bytes, CopcRouteError> {
    let w = out_w as usize;
    let h = out_h as usize;
    let hf = halo_px as f32;
    let sample_at = |px_i: isize, py_i: isize| -> f32 {
        let u = hf + (px_i as f32);
        let v = hf + (py_i as f32);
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
                    out_plane[py * w + px] =
                        eval_dem_stencil(stencil, inv_d, inv_d, *algorithm);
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
                    return Err(CopcRouteError::BadRequest(format!(
                        "expression references band b{b}, but COPC raster has 1 band"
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
            return Err(CopcRouteError::BadRequest(
                "unsupported multi-band operation on 1-band COPC surface".into(),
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
            out_w,
            out_h,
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

fn finalize_copc_output(
    raw_bytes: Bytes,
    content_type: &'static str,
    eff_fmt: OutputFormat,
    out_w: u32,
    out_h: u32,
    bbox: [f64; 4],
    epsg: u16,
    return_mask: bool,
) -> Bytes {
    if content_type != GEOTIFF_CONTENT_TYPE
        && matches!(eff_fmt, OutputFormat::Npy)
        && !raw_bytes.starts_with(b"\x93NUMPY")
    {
        let n_px = (out_w as usize).saturating_mul(out_h as usize).max(1);
        let bands = (raw_bytes.len() / (n_px * 4)).max(1);
        return wrap_raw_f32_as_npy_with_mask(raw_bytes, bands, out_w, out_h, return_mask);
    }
    wrap_geotiff_fmt(
        raw_bytes,
        content_type,
        eff_fmt,
        out_w,
        out_h,
        bbox,
        epsg,
        return_mask,
    )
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
    cp: &CopcParams,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<super::Resp, CopcRouteError> {
    let Some(tms_def) = crate::tms::lookup_tms(tms_id) else {
        return Err(CopcRouteError::BadRequest(format!(
            "tile matrix set '{tms_id}' is not supported (see /tileMatrixSets)"
        )));
    };
    let (Some(z), Some(x), Some((y, scale_opt, ext_opt))) =
        (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys))
    else {
        return Err(CopcRouteError::BadRequest(format!(
            "invalid tile coordinate z={zs} x={xs} y={ys}"
        )));
    };
    if let Some(sc) = scale_opt
        && !(1..=4).contains(&sc)
    {
        return Err(CopcRouteError::BadRequest(format!(
            "invalid tile scale @{sc}x (expected 1..=4)"
        )));
    }
    if !pq.buffer.is_finite() || pq.buffer < 0.0 || pq.buffer > 256.0 {
        return Err(CopcRouteError::BadRequest(format!(
            "buffer {} out of allowed range 0..=256",
            pq.buffer
        )));
    }
    let Some(matrix) = tms_def.matrix(z) else {
        return Err(CopcRouteError::NotFound(format!(
            "zoom {z} does not exist in TileMatrixSet '{tms_id}'"
        )));
    };
    if u64::from(x) >= matrix.matrix_width || u64::from(y) >= matrix.matrix_height {
        return Err(CopcRouteError::NotFound(format!(
            "tile {z}/{x}/{y} out of bounds for '{tms_id}'"
        )));
    }

    let base_ts = matrix.tile_width.clamp(64, 4096);
    let has_explicit_ts = pq
        .keys
        .iter()
        .any(|k| matches!(k.as_str(), "tile_size" | "tilesize" | "size" | "scale"));
    let max_ts = crate::config::Config::global().max_tilesize;
    let tile_size = match scale_opt {
        Some(sc) => base_ts.saturating_mul(sc),
        None if has_explicit_ts => pq.tile_size,
        None => base_ts,
    };
    if tile_size == 0 || tile_size > max_ts {
        return Err(CopcRouteError::BadRequest(format!(
            "tile_size {tile_size} out of allowed range 1..={max_ts}"
        )));
    }
    let out_dim = (tile_size as f32 + 2.0 * pq.buffer).round() as u32;
    if out_dim == 0 || out_dim > 4096 {
        return Err(CopcRouteError::BadRequest(format!(
            "buffered tile size {out_dim} out of allowed range 1..=4096"
        )));
    }

    let Some(dst_bbox) = tms_def.tile_bounds(z, x, y, pq.buffer, tile_size) else {
        return Err(CopcRouteError::NotFound(format!(
            "tile {z}/{x}/{y} has no bounds in '{tms_id}'"
        )));
    };
    let dst_crs = tms_def.crs_model()?;
    let req_ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
    if req_ext.eq_ignore_ascii_case("geojson") {
        return handle_contour_tile(
            engine,
            url,
            tms_id,
            z,
            x,
            y,
            scale_opt,
            pq,
            cp,
            if_none_match,
        )
        .await;
    }
    let (base_fmt, content_type) = parse_ext_format(req_ext, pq.webp_quality, pq.jpeg_quality)?;
    let color_formula = pq.parse_color_formula()?;
    let custom_cmap = pq
        .custom_colormap_json
        .as_deref()
        .map(|j| CustomColormap::from_json_str_with_type(j, !pq.rescale.is_empty(), pq.colormap_type_linear))
        .transpose()
        .map_err(CopcRouteError::BadRequest)?;

    let mut active_copc = open_with_retry_once(&engine.store, url).await?;
    let cache_key = format!("{path}?{raw_query}#{}", active_copc.validator);

    let render_once = |copc: Arc<OpenedCopc>| {
        let engine = Arc::clone(engine);
        let dst_crs = dst_crs.clone();
        let pq = pq.clone();
        let cp = cp.clone();
        let color_formula = color_formula.clone();
        let custom_cmap = custom_cmap.clone();
        async move {
            let (src_crs, _, z_unit_metres) =
                copc.resolve_crs(pq.coord_crs.as_ref(), pq.coord_crs_epsg)?;
            let opts = splat_options_from_params(&cp);
            let halo_px = DEFAULT_HALO_PX.max(opts.max_fill_px);
            let Some((band, pixel_size_m)) = splat_copc_halo_band(
                &copc,
                &src_crs,
                &dst_crs,
                dst_bbox,
                out_dim,
                out_dim,
                halo_px,
                &opts,
            )
            .await?
            else {
                COPC_METRICS.empty_tiles.fetch_add(1, Ordering::Relaxed);
                return Err(CopcRouteError::NoContent);
            };
            let mut bands = build_band_request(&pq, 1, SampleType::Float32)?;
            apply_default_copc_rescale(&mut bands, &copc, &band, &cp, z_unit_metres, &pq);
            let eff_fmt = geotiff_render_format(
                base_fmt,
                content_type,
                &pq,
                None,
                &bands,
                SampleType::Float32,
                false,
            );
            let raw_bytes = render_band_to_output(
                &engine,
                &band,
                halo_px,
                out_dim,
                out_dim,
                pixel_size_m,
                &bands,
                &pq,
                eff_fmt,
                color_formula.as_ref(),
                custom_cmap.as_ref(),
            )
            .await?;
            let final_bytes = finalize_copc_output(
                raw_bytes,
                content_type,
                eff_fmt,
                out_dim,
                out_dim,
                dst_bbox,
                tms_def.epsg,
                pq.return_mask,
            );
            Ok((final_bytes, content_type))
        }
    };

    let mut rendered = engine
        .tile_cache
        .get_or_render(cache_key, || {
            let c = Arc::clone(&active_copc);
            async move { render_once(c).await.map_err(to_engine_err) }
        })
        .await;

    if let Err(EngineError::Io(ref io_e)) = rendered
        && matches!(io_e.root(), IoError::SourceChanged { .. })
    {
        copc_file_cache().map.remove(url.trim());
        active_copc = open_with_retry_once(&engine.store, url).await?;
        let fresh_key = format!("{path}?{raw_query}#{}", active_copc.validator);
        let c = Arc::clone(&active_copc);
        rendered = engine
            .tile_cache
            .get_or_render(fresh_key, || async move {
                render_once(c).await.map_err(to_engine_err)
            })
            .await;
    }

    match rendered {
        Ok(cached) => {
            engine.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
            let etag_hdr = crate::tile_cache::compute_tile_etag(
                Some(&active_copc.validator),
                &cached.bytes,
            );
            let mut resp = cached_resp_with_etag(cached.bytes, cached.content_type, etag_hdr, if_none_match);
            attach_tile_geo_headers(&mut resp, tms_id, z, x, y, scale_opt, pq);
            Ok(resp)
        }
        Err(EngineError::NoContent) => Err(CopcRouteError::NoContent),
        Err(e) => Err(CopcRouteError::from(e)),
    }
}

async fn handle_preview(
    engine: &Arc<TileEngine>,
    url: &str,
    dims_opt: Option<(u32, u32)>,
    ext_opt: Option<&str>,
    pq: &ParsedQuery,
    cp: &CopcParams,
    if_none_match: Option<&str>,
) -> Result<super::Resp, CopcRouteError> {
    let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
    let (base_fmt, content_type) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality)?;
    let copc = open_with_retry_once(&engine.store, url).await?;
    let (src_crs, src_epsg, z_unit_metres) =
        copc.resolve_crs(pq.coord_crs.as_ref(), pq.coord_crs_epsg)?;

    let (dst_crs, out_bbox, out_epsg) = if let Some((ref dst, dst_epsg)) = pq.dst_crs {
        let wgs = copc.wgs84_bounds(&src_crs);
        let db = reproject_wgs84_bounds(wgs, dst)?;
        (dst.clone(), db, dst_epsg)
    } else {
        (src_crs.clone(), copc.native_bounds_xy(), src_epsg.unwrap_or(4326))
    };

    let (out_w, out_h) = match dims_opt {
        Some((w, h)) => (w, h),
        None => {
            let max_s = pq.max_size.clamp(64, 4096);
            let dx = (out_bbox[2] - out_bbox[0]).abs().max(1e-9);
            let dy = (out_bbox[3] - out_bbox[1]).abs().max(1e-9);
            let (def_w, def_h) = if dx >= dy {
                (max_s, ((f64::from(max_s) * (dy / dx)).round() as u32).max(1))
            } else {
                (((f64::from(max_s) * (dx / dy)).round() as u32).max(1), max_s)
            };
            resolve_query_dims(def_w, def_h, pq.width, pq.height)
        }
    };
    if out_w == 0 || out_h == 0 || out_w > 4096 || out_h > 4096 {
        return Err(CopcRouteError::BadRequest(format!(
            "preview dimensions {out_w}x{out_h} out of allowed range 1..=4096"
        )));
    }

    let opts = splat_options_from_params(cp);
    let halo_px = DEFAULT_HALO_PX.max(opts.max_fill_px);
    let Some((band, pixel_size_m)) = splat_copc_halo_band(
        &copc,
        &src_crs,
        &dst_crs,
        out_bbox,
        out_w,
        out_h,
        halo_px,
        &opts,
    )
    .await?
    else {
        return Err(CopcRouteError::NoContent);
    };

    let mut bands = build_band_request(pq, 1, SampleType::Float32)?;
    apply_default_copc_rescale(&mut bands, &copc, &band, cp, z_unit_metres, pq);
    let eff_fmt = geotiff_render_format(
        base_fmt,
        content_type,
        pq,
        None,
        &bands,
        SampleType::Float32,
        false,
    );
    let color_formula = pq.parse_color_formula()?;
    let custom_cmap = pq
        .custom_colormap_json
        .as_deref()
        .map(|j| CustomColormap::from_json_str_with_type(j, !pq.rescale.is_empty(), pq.colormap_type_linear))
        .transpose()
        .map_err(CopcRouteError::BadRequest)?;

    let raw_bytes = render_band_to_output(
        engine,
        &band,
        halo_px,
        out_w,
        out_h,
        pixel_size_m,
        &bands,
        pq,
        eff_fmt,
        color_formula.as_ref(),
        custom_cmap.as_ref(),
    )
    .await?;
    let final_bytes = finalize_copc_output(
        raw_bytes,
        content_type,
        eff_fmt,
        out_w,
        out_h,
        out_bbox,
        out_epsg,
        pq.return_mask,
    );
    let etag_hdr = crate::tile_cache::compute_tile_etag(Some(&copc.validator), &final_bytes);
    let mut resp = cached_resp_with_etag(final_bytes, content_type, etag_hdr, if_none_match);
    if resp.status() == StatusCode::OK {
        attach_geo_headers(&mut resp, out_bbox, Some(out_epsg), out_epsg == 4326);
    }
    Ok(resp)
}

#[allow(clippy::too_many_arguments)]
async fn handle_bbox(
    engine: &Arc<TileEngine>,
    url: &str,
    raw_bbox: [f64; 4],
    dims_opt: Option<(u32, u32)>,
    ext_opt: Option<&str>,
    pq: &ParsedQuery,
    cp: &CopcParams,
    if_none_match: Option<&str>,
) -> Result<super::Resp, CopcRouteError> {
    if !raw_bbox.iter().all(|v| v.is_finite())
        || raw_bbox[0] >= raw_bbox[2]
        || raw_bbox[1] >= raw_bbox[3]
    {
        return Err(CopcRouteError::BadRequest(
            "invalid bbox: expected minx < maxx and miny < maxy".into(),
        ));
    }
    let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
    let (base_fmt, content_type) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality)?;
    let copc = open_with_retry_once(&engine.store, url).await?;
    let (src_crs, _, z_unit_metres) =
        copc.resolve_crs(pq.coord_crs.as_ref(), pq.coord_crs_epsg)?;

    let in_crs = pq.coord_crs.clone().unwrap_or(CrsModel::Geographic);
    let in_epsg = pq.coord_crs_epsg.unwrap_or(4326);
    let (dst_crs, out_bbox, out_epsg) = if let Some((ref dst, dst_epsg)) = pq.dst_crs {
        let db = if in_epsg == dst_epsg {
            raw_bbox
        } else {
            project_bbox_5x5(raw_bbox, &in_crs, dst).ok_or_else(|| {
                CopcRouteError::BadRequest("bbox could not be projected into dst_crs".into())
            })?
        };
        (dst.clone(), db, dst_epsg)
    } else {
        (in_crs, raw_bbox, in_epsg)
    };

    let (out_w, out_h) = match dims_opt {
        Some((w, h)) => (w, h),
        None => {
            let max_s = pq.max_size.clamp(64, 4096);
            let dx = (out_bbox[2] - out_bbox[0]).abs().max(1e-9);
            let dy = (out_bbox[3] - out_bbox[1]).abs().max(1e-9);
            let (def_w, def_h) = if dx >= dy {
                (max_s, ((f64::from(max_s) * (dy / dx)).round() as u32).max(1))
            } else {
                (((f64::from(max_s) * (dx / dy)).round() as u32).max(1), max_s)
            };
            resolve_query_dims(def_w, def_h, pq.width, pq.height)
        }
    };
    if out_w == 0 || out_h == 0 || out_w > 4096 || out_h > 4096 {
        return Err(CopcRouteError::BadRequest(format!(
            "bbox dimensions {out_w}x{out_h} out of allowed range 1..=4096"
        )));
    }

    let opts = splat_options_from_params(cp);
    let halo_px = DEFAULT_HALO_PX.max(opts.max_fill_px);
    let Some((band, pixel_size_m)) = splat_copc_halo_band(
        &copc,
        &src_crs,
        &dst_crs,
        out_bbox,
        out_w,
        out_h,
        halo_px,
        &opts,
    )
    .await?
    else {
        return Err(CopcRouteError::NoContent);
    };

    let mut bands = build_band_request(pq, 1, SampleType::Float32)?;
    apply_default_copc_rescale(&mut bands, &copc, &band, cp, z_unit_metres, pq);
    let eff_fmt = geotiff_render_format(
        base_fmt,
        content_type,
        pq,
        None,
        &bands,
        SampleType::Float32,
        false,
    );
    let color_formula = pq.parse_color_formula()?;
    let custom_cmap = pq
        .custom_colormap_json
        .as_deref()
        .map(|j| CustomColormap::from_json_str_with_type(j, !pq.rescale.is_empty(), pq.colormap_type_linear))
        .transpose()
        .map_err(CopcRouteError::BadRequest)?;

    let raw_bytes = render_band_to_output(
        engine,
        &band,
        halo_px,
        out_w,
        out_h,
        pixel_size_m,
        &bands,
        pq,
        eff_fmt,
        color_formula.as_ref(),
        custom_cmap.as_ref(),
    )
    .await?;
    let final_bytes = finalize_copc_output(
        raw_bytes,
        content_type,
        eff_fmt,
        out_w,
        out_h,
        out_bbox,
        out_epsg,
        pq.return_mask,
    );
    let etag_hdr = crate::tile_cache::compute_tile_etag(Some(&copc.validator), &final_bytes);
    let mut resp = cached_resp_with_etag(final_bytes, content_type, etag_hdr, if_none_match);
    if resp.status() == StatusCode::OK {
        attach_geo_headers(&mut resp, out_bbox, Some(out_epsg), out_epsg == 4326);
    }
    Ok(resp)
}

// ============================================================================
// Analytics Endpoints: /point, /points, /profile, /statistics, /contours
// ============================================================================

fn lonlat_to_src_crs(src_crs: &CrsModel, lon: f64, lat: f64) -> (f64, f64) {
    if src_crs.is_wgs84_degrees() {
        (lon, lat)
    } else if matches!(src_crs, CrsModel::Epsg3857) {
        lonlat_deg_to_mercator(lon, lat)
    } else {
        src_crs.from_lonlat_deg(lon, lat)
    }
}

fn default_search_radius_src(copc: &OpenedCopc, src_crs: &CrsModel, target_gsd: f64) -> f64 {
    let min_r = if src_crs.is_wgs84_degrees() {
        1.5 / 111_320.0
    } else {
        1.5 / src_crs.linear_unit_metres().max(1e-6)
    };
    let leaf_spacing = (copc.meta.copc_info.spacing / 16.0).max(min_r);
    (target_gsd * 1.5).max(leaf_spacing).max(min_r)
}

async fn handle_point(
    io: &cogzilla_io::CogStore,
    url: &str,
    coords: &str,
    pq: &ParsedQuery,
    cp: &CopcParams,
) -> Result<super::Resp, CopcRouteError> {
    let Some((px, py)) = parse_point_coord(coords) else {
        return Err(CopcRouteError::BadRequest(format!(
            "invalid point coordinate '{coords}', expected {{lon}},{{lat}}"
        )));
    };
    let (lon, lat) = if let Some(ref coord_crs) = pq.coord_crs {
        coord_crs.to_lonlat_deg(px, py)
    } else {
        (px, py)
    };
    let Some(norm_lon) = cogzilla_proj::normalize_geographic_lon(lon) else {
        return Err(CopcRouteError::NotFound(format!(
            "point ({px}, {py}) is outside valid geographic bounds"
        )));
    };
    if !lat.is_finite() || lat.abs() > 90.0 {
        return Err(CopcRouteError::NotFound(format!(
            "point ({px}, {py}) is outside valid geographic bounds"
        )));
    }

    let copc = open_with_retry_once(io, url).await?;
    let (src_crs, _, _) = copc.resolve_crs(pq.coord_crs.as_ref(), pq.coord_crs_epsg)?;
    let (sx, sy) = lonlat_to_src_crs(&src_crs, norm_lon, lat);
    if !sx.is_finite() || !sy.is_finite() {
        return Err(CopcRouteError::NotFound(format!(
            "point ({px}, {py}) could not be projected into COPC CRS"
        )));
    }
    let nat = copc.native_bounds_xy();
    let pad = copc.meta.copc_info.spacing.max(1.0);
    if sx < nat[0] - pad || sx > nat[2] + pad || sy < nat[1] - pad || sy > nat[3] + pad {
        return Err(CopcRouteError::NotFound(format!(
            "point ({px}, {py}) is outside COPC bounds"
        )));
    }

    let depth = cp.z.unwrap_or(MAX_OCTREE_DEPTH).min(MAX_OCTREE_DEPTH);
    let target_gsd = if cp.z.is_some() {
        copc.meta.copc_info.spacing / ((1u64 << u32::from(depth)) as f64)
    } else {
        (copc.meta.copc_info.spacing / 64.0).min(0.25)
    };
    let search_r = default_search_radius_src(&copc, &src_crs, target_gsd);
    let q_bbox = [sx - search_r, sy - search_r, sx + search_r, sy + search_r];

    let cfg = crate::config::Config::global();
    let chunks = query_copc_chunks(
        &copc,
        q_bbox,
        target_gsd,
        cfg.copc_max_points_per_req as u64,
        cfg.copc_max_chunks_per_req as u64,
    )
    .await?;
    let opts = splat_options_from_params(cp);
    let refs: Vec<&[CopcPoint]> = chunks.iter().map(|c| c.as_slice()).collect();
    let mut val = sample_point_value(&refs, sx, sy, search_r, &opts);
    if let Some(nd) = pq.nodata
        && !nd.is_nan()
        && (val - f64::from(nd)).abs() < 1e-6
    {
        val = f64::NAN;
    }

    let val_json = if val.is_finite() {
        json!(val)
    } else {
        Value::Null
    };
    let mut pt = json!({
        "coordinates": [px, py],
        "values": [val_json],
        "band_names": ["b1"],
        "band_descriptions": [cp.mode.band_description()],
    });
    apply_point_filters(&mut pt, pq.expr_raw.as_deref(), &pq.bidx)?;
    Ok(json_ok(&pt, "application/json"))
}

async fn sample_copc_lonlat_points(
    copc: &OpenedCopc,
    src_crs: &CrsModel,
    lonlat_pts: &[(f64, f64)],
    target_gsd: f64,
    nodata: Option<f32>,
    cp: &CopcParams,
) -> Result<SampledPointMatrix, CopcRouteError> {
    let n_pts = lonlat_pts.len();
    let desc = cp.mode.band_description().to_string();
    if n_pts == 0 {
        return Ok(SampledPointMatrix::empty(vec!["b1".into()], vec![desc], 0));
    }

    let nat = copc.native_bounds_xy();
    let search_r = default_search_radius_src(copc, src_crs, target_gsd);
    let mut src_pts = Vec::with_capacity(n_pts);
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut in_bounds_points = 0usize;

    for &(lon, lat) in lonlat_pts {
        if !lon.is_finite() || !lat.is_finite() {
            src_pts.push(None);
            continue;
        }
        let (sx, sy) = lonlat_to_src_crs(src_crs, lon, lat);
        if !sx.is_finite()
            || !sy.is_finite()
            || sx < nat[0] - search_r
            || sx > nat[2] + search_r
            || sy < nat[1] - search_r
            || sy > nat[3] + search_r
        {
            src_pts.push(None);
            continue;
        }
        in_bounds_points += 1;
        min_x = min_x.min(sx);
        min_y = min_y.min(sy);
        max_x = max_x.max(sx);
        max_y = max_y.max(sy);
        src_pts.push(Some((sx, sy)));
    }

    if in_bounds_points == 0 {
        return Ok(SampledPointMatrix::empty(
            vec!["b1".into()],
            vec![desc],
            n_pts,
        ));
    }

    let q_bbox = [
        min_x - search_r,
        min_y - search_r,
        max_x + search_r,
        max_y + search_r,
    ];
    let cfg = crate::config::Config::global();
    let keyed_chunks = query_copc_chunks_with_keys(
        copc,
        q_bbox,
        target_gsd,
        cfg.copc_max_points_per_req as u64,
        cfg.copc_max_chunks_per_req as u64,
    )
    .await?;

    let info = &copc.meta.copc_info;
    let chunk_boxes: Vec<([f64; 4], &[CopcPoint])> = keyed_chunks
        .iter()
        .filter_map(|(k, pts)| {
            k.bounds_xy(info.center_x, info.center_y, info.halfsize)
                .map(|b| (b, pts.as_slice()))
        })
        .collect();

    let opts = splat_options_from_params(cp);
    let mut rows = Vec::with_capacity(n_pts);
    let mut local_refs: Vec<&[CopcPoint]> = Vec::new();
    for pt_opt in src_pts {
        let Some((sx, sy)) = pt_opt else {
            rows.push(vec![f64::NAN]);
            continue;
        };
        let pt_box = [sx - search_r, sy - search_r, sx + search_r, sy + search_r];
        local_refs.clear();
        for &(cbox, pts) in &chunk_boxes {
            if bboxes_overlap(cbox, pt_box) {
                local_refs.push(pts);
            }
        }
        let mut v = if local_refs.is_empty() {
            f64::NAN
        } else {
            sample_point_value(&local_refs, sx, sy, search_r, &opts)
        };
        if let Some(nd) = nodata
            && !nd.is_nan()
            && (v - f64::from(nd)).abs() < 1e-6
        {
            v = f64::NAN;
        }
        rows.push(vec![v]);
    }

    Ok(SampledPointMatrix {
        band_names: vec!["b1".into()],
        band_descriptions: vec![desc],
        rows,
        blocks_fetched: keyed_chunks.len(),
        in_bounds_points,
    })
}

async fn handle_points<B>(
    engine: &Arc<TileEngine>,
    url: &str,
    pq: &ParsedQuery,
    cp: &CopcParams,
    req: Request<B>,
) -> Result<super::Resp, CopcRouteError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let body_bytes = read_limited_body(req.into_body()).await?;
    let (raw_coords, body_crs) = super::analytics::parse_points_body(&body_bytes)?;
    let cfg = crate::config::Config::global();
    let eff_crs = pq.coord_crs.as_ref().or(body_crs.as_ref());
    let lonlat_pts = normalize_batch_coords(&raw_coords, eff_crs, cfg.max_batch_points)?;

    let copc = open_with_retry_once(&engine.store, url).await?;
    let (src_crs, _, _) = copc.resolve_crs(pq.coord_crs.as_ref(), pq.coord_crs_epsg)?;
    let depth = cp.z.unwrap_or(MAX_OCTREE_DEPTH).min(MAX_OCTREE_DEPTH);
    let target_gsd = if cp.z.is_some() {
        copc.meta.copc_info.spacing / ((1u64 << u32::from(depth)) as f64)
    } else {
        (copc.meta.copc_info.spacing / 64.0).min(0.5)
    };
    let mut matrix =
        sample_copc_lonlat_points(&copc, &src_crs, &lonlat_pts, target_gsd, pq.nodata, cp).await?;
    if pq.expr_raw.is_some() {
        matrix = super::analytics::apply_batch_expression(matrix, pq.expr_raw.as_deref())?;
    } else if !pq.bidx.is_empty() {
        matrix = super::analytics::select_matrix_bands(matrix, &pq.bidx)?;
    }
    let body = super::analytics::build_points_response_json(&raw_coords, &matrix);
    Ok(json_ok(&body, "application/json"))
}

async fn handle_profile<B>(
    engine: &Arc<TileEngine>,
    url: &str,
    pq: &ParsedQuery,
    cp: &CopcParams,
    raw_query: &str,
    req: Request<B>,
) -> Result<super::Resp, CopcRouteError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let body_bytes = read_limited_body(req.into_body()).await?;
    let resample_explicit = pq
        .keys
        .iter()
        .any(|k| matches!(k.as_str(), "resample" | "resampling"));
    // Strip COPC surface `mode=dsm|dtm|chm|intensity|density` before passing to
    // `parse_profile_params` (which reserves `mode=native`).
    let profile_query: String = raw_query
        .split('&')
        .filter(|pair| {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            if k.eq_ignore_ascii_case("mode") {
                v.trim().eq_ignore_ascii_case("native")
            } else {
                true
            }
        })
        .collect::<Vec<_>>()
        .join("&");
    let params = parse_profile_params(&profile_query, pq.resample, resample_explicit)?;
    let (raw_parts, is_multi, body_crs) = parse_profile_body(&body_bytes)?;
    let eff_crs = pq.coord_crs.as_ref().or(body_crs.as_ref());
    let norm_parts = normalize_profile_parts(&raw_parts, eff_crs)?;

    let copc = open_with_retry_once(&engine.store, url).await?;
    let (src_crs, _, _) = copc.resolve_crs(pq.coord_crs.as_ref(), pq.coord_crs_epsg)?;
    let nat = copc.native_bounds_xy();

    let (prof, target_gsd) = match params.sampling {
        ProfileSampling::NativeGrid => {
            let leaf_spacing = (copc.meta.copc_info.spacing / 16.0).max(0.25);
            let w = (((nat[2] - nat[0]) / leaf_spacing).ceil() as u32).clamp(2, 65536);
            let h = (((nat[3] - nat[1]) / leaf_spacing).ceil() as u32).clamp(2, 65536);
            let affine = Affine2D {
                a: (nat[2] - nat[0]) / f64::from(w),
                b: 0.0,
                c: nat[0],
                d: 0.0,
                e: -(nat[3] - nat[1]) / f64::from(h),
                f: nat[3],
            };
            let p = discretize_native_profile(
                &norm_parts,
                is_multi,
                &src_crs,
                &affine,
                w,
                h,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            (p, leaf_spacing)
        }
        sampling => {
            let p = discretize_geodesic_profile(
                &norm_parts,
                is_multi,
                &sampling,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            // Select octree depth from DiscretizedProfile::avg_step_m()!
            let step_m = p.avg_step_m().max(0.25);
            let gsd_src = if src_crs.is_wgs84_degrees() {
                step_m / 111_320.0
            } else {
                step_m / src_crs.linear_unit_metres().max(1e-6)
            };
            (p, gsd_src)
        }
    };

    let mut matrix = sample_copc_lonlat_points(
        &copc,
        &src_crs,
        &prof.lonlat_pts,
        target_gsd,
        pq.nodata,
        cp,
    )
    .await?;
    if pq.expr_raw.is_some() {
        matrix = super::analytics::apply_batch_expression(matrix, pq.expr_raw.as_deref())?;
    } else if !pq.bidx.is_empty() {
        matrix = super::analytics::select_matrix_bands(matrix, &pq.bidx)?;
    }
    let body = super::analytics::build_profile_response_json(&prof, &matrix)?;
    Ok(json_ok(&body, "application/json"))
}

// ============================================================================
// Statistics: GET|POST /copc/statistics (incl. ?zones_url= & NDJSON)
// ============================================================================

async fn compute_copc_mask_stats(
    copc: &OpenedCopc,
    src_crs: &CrsModel,
    mask_opt: Option<&PolygonMask>,
    pq: &ParsedQuery,
    cp: &CopcParams,
    stats_opts: &StatsOptions,
    empty_if_outside: bool,
) -> Result<Value, CopcRouteError> {
    let desc = cp.mode.band_description();
    let null_stats = || {
        let mut empty = compute_f32_band_stats(&[], desc, stats_opts);
        if let Some(o) = empty.as_object_mut() {
            o.insert("area".into(), Value::Null);
        }
        json!({ "b1": empty })
    };

    let nat = copc.native_bounds_xy();
    let max_dim = pq.max_size.clamp(32, 512);
    let opts = splat_options_from_params(cp);

    let Some(mask) = mask_opt else {
        let dx = (nat[2] - nat[0]).abs().max(1e-9);
        let dy = (nat[3] - nat[1]).abs().max(1e-9);
        let (out_w, out_h) = if dx >= dy {
            (max_dim, ((f64::from(max_dim) * (dy / dx)).round() as u32).max(1))
        } else {
            (((f64::from(max_dim) * (dx / dy)).round() as u32).max(1), max_dim)
        };
        let Some((band, _)) = splat_copc_halo_band(
            copc,
            src_crs,
            src_crs,
            nat,
            out_w,
            out_h,
            0,
            &opts,
        )
        .await?
        else {
            return Ok(null_stats());
        };
        let n = (band.width as usize) * (band.height as usize);
        let mut pixels = Vec::with_capacity(n);
        for i in 0..n {
            pixels.push(band.data.get_f32(i));
        }
        let b1 = compute_f32_band_stats(&pixels, desc, stats_opts);
        return Ok(json!({ "b1": b1 }));
    };

    if mask.is_empty() {
        return Ok(null_stats());
    }

    let is_geo = src_crs.is_geographic();
    let ident = Affine2D {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: 1.0,
        f: 0.0,
    };
    let mut crs_polys = Vec::new();
    let mut crs_lines = Vec::new();
    let mut crs_points = Vec::new();
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut track = |x: f64, y: f64| {
        if x.is_finite() && y.is_finite() {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
    };
    for poly in &mask.polygons {
        let mut rings = Vec::with_capacity(poly.len());
        for ring in poly {
            let d = densify_ring_lonlat_to_pixel(ring, src_crs, &ident, None, is_geo, !is_geo, 0.0, ring.len());
            for &(x, y) in &d {
                track(x, y);
            }
            rings.push(d);
        }
        crs_polys.push(rings);
    }
    for line in &mask.lines {
        let d = densify_ring_lonlat_to_pixel(line, src_crs, &ident, None, is_geo, !is_geo, 0.0, line.len());
        for &(x, y) in &d {
            track(x, y);
        }
        if !d.is_empty() {
            crs_lines.push(d);
        }
    }
    for &(lon, lat) in &mask.points {
        let (x, y) = lonlat_to_src_crs(src_crs, lon, lat);
        track(x, y);
        crs_points.push((x, y));
    }

    if !min_x.is_finite() || !bboxes_overlap([min_x, min_y, max_x, max_y], nat) {
        if empty_if_outside {
            return Ok(null_stats());
        }
        return Err(CopcRouteError::NotFound(
            "GeoJSON geometry does not intersect COPC dataset bounds".into(),
        ));
    }

    let cmin_x = min_x.max(nat[0]);
    let cmax_x = max_x.min(nat[2]);
    let cmin_y = min_y.max(nat[1]);
    let cmax_y = max_y.min(nat[3]);
    let span_x = (cmax_x - cmin_x).abs().max(copc.meta.copc_info.spacing * 0.1);
    let span_y = (cmax_y - cmin_y).abs().max(copc.meta.copc_info.spacing * 0.1);
    let win_bbox = [
        cmin_x - span_x * 0.01,
        cmin_y - span_y * 0.01,
        cmax_x + span_x * 0.01,
        cmax_y + span_y * 0.01,
    ];
    let w_span = (win_bbox[2] - win_bbox[0]).abs();
    let h_span = (win_bbox[3] - win_bbox[1]).abs();
    let (win_w, win_h) = if w_span >= h_span {
        (max_dim as usize, ((f64::from(max_dim) * (h_span / w_span)).round() as usize).max(2))
    } else {
        (((f64::from(max_dim) * (w_span / h_span)).round() as usize).max(2), max_dim as usize)
    };

    let halo = 2u32;
    let Some((band, _)) = splat_copc_halo_band(
        copc,
        src_crs,
        src_crs,
        win_bbox,
        win_w as u32,
        win_h as u32,
        halo,
        &opts,
    )
    .await?
    else {
        return Ok(null_stats());
    };

    let mut pixels = Vec::with_capacity(win_w * win_h);
    let bw = band.width as usize;
    let h_off = halo as usize;
    for r in 0..win_h {
        for c in 0..win_w {
            pixels.push(band.data.get_f32((r + h_off) * bw + (c + h_off)));
        }
    }

    let dx = w_span / (win_w as f64);
    let dy = h_span / (win_h as f64);
    let affine = Affine2D {
        a: dx,
        b: 0.0,
        c: win_bbox[0],
        d: 0.0,
        e: -dy,
        f: win_bbox[3],
    };
    let to_px = |x: f64, y: f64| -> (f64, f64) { ((x - win_bbox[0]) / dx, (win_bbox[3] - y) / dy) };
    let px_polys: Vec<Vec<Vec<(f64, f64)>>> = crs_polys
        .into_iter()
        .map(|poly| {
            poly.into_iter()
                .map(|ring| ring.into_iter().map(|(x, y)| to_px(x, y)).collect())
                .collect()
        })
        .collect();
    let px_lines: Vec<Vec<(f64, f64)>> = crs_lines
        .into_iter()
        .map(|l| l.into_iter().map(|(x, y)| to_px(x, y)).collect())
        .collect();
    let px_points: Vec<(f64, f64)> = crs_points.into_iter().map(|(x, y)| to_px(x, y)).collect();

    let cov = rasterize_exact_coverage(&px_polys, &px_lines, &px_points, 0, 0, win_w, win_h);
    let geom_kind = if !px_polys.is_empty() {
        ZonalGeomKind::Polygon
    } else if !px_lines.is_empty() {
        ZonalGeomKind::Line
    } else {
        ZonalGeomKind::Point
    };
    let area_model = PixelAreaModel::build(src_crs, &affine, 0, 0, win_w, win_h);
    let b1 = compute_weighted_band_stats_with_geom(
        &pixels,
        &cov,
        win_w,
        win_h,
        &area_model,
        pq.area_weighted,
        geom_kind,
        None,
        None,
        desc,
        stats_opts,
    );
    Ok(json!({ "b1": b1 }))
}

async fn handle_statistics<B>(
    engine: &Arc<TileEngine>,
    method: &Method,
    url: &str,
    pq: &ParsedQuery,
    cp: &CopcParams,
    req: Request<B>,
) -> Result<super::Resp, CopcRouteError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let accept_hdr = req
        .headers()
        .get(hyper::header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let ndjson = super::statistics::wants_ndjson(accept_hdr.as_deref(), pq.format_param.as_deref());
    let body_bytes = if *method == Method::POST {
        read_limited_body(req.into_body()).await?
    } else {
        Bytes::new()
    };
    super::statistics::reject_zones_url_with_body(pq.zones_url.as_deref(), &body_bytes)?;
    let stats_opts = Arc::new(build_stats_options(pq, false)?);
    let copc = open_with_retry_once(&engine.store, url).await?;
    let (src_crs, _, _) = copc.resolve_crs(pq.coord_crs.as_ref(), pq.coord_crs_epsg)?;

    if let Some(zones_url) = pq.zones_url.as_deref() {
        let ds_bounds = copc.wgs84_bounds(&src_crs);
        let copc_c = Arc::clone(&copc);
        let src_c = src_crs.clone();
        let pq_c = Arc::new(pq.clone());
        let cp_c = cp.clone();
        let opts_c = Arc::clone(&stats_opts);
        return super::statistics::execute_fgb_zones_statistics(
            engine,
            zones_url,
            pq.id_field.as_deref(),
            pq.return_geometry,
            pq.coord_crs.as_ref(),
            Some(ds_bounds),
            ndjson,
            move |mask, _| {
                let copc_i = Arc::clone(&copc_c);
                let src_i = src_c.clone();
                let pq_i = Arc::clone(&pq_c);
                let cp_i = cp_c.clone();
                let opts_i = Arc::clone(&opts_c);
                async move {
                    let st = compute_copc_mask_stats(
                        &copc_i,
                        &src_i,
                        Some(&mask),
                        &pq_i,
                        &cp_i,
                        &opts_i,
                        true,
                    )
                    .await
                    .map_err(to_engine_err)?;
                    Ok((st, Vec::new()))
                }
            },
        )
        .await
        .map_err(CopcRouteError::from);
    }

    if *method == Method::GET || body_bytes.is_empty() {
        let body =
            compute_copc_mask_stats(&copc, &src_crs, None, pq, cp, &stats_opts, false).await?;
        return Ok(json_ok(&body, "application/json"));
    }

    let mut geojson: Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| CopcRouteError::BadRequest(format!("invalid GeoJSON: {e}")))?;

    if geojson.get("type").and_then(Value::as_str) == Some("FeatureCollection") {
        let copc_c = Arc::clone(&copc);
        let src_c = src_crs.clone();
        let pq_c = Arc::new(pq.clone());
        let cp_c = cp.clone();
        let opts_c = Arc::clone(&stats_opts);
        run_feature_collection_stats(&mut geojson, pq.coord_crs.as_ref(), move |mask, _| {
            let copc_i = Arc::clone(&copc_c);
            let src_i = src_c.clone();
            let pq_i = Arc::clone(&pq_c);
            let cp_i = cp_c.clone();
            let opts_i = Arc::clone(&opts_c);
            async move {
                let st = compute_copc_mask_stats(
                    &copc_i,
                    &src_i,
                    Some(&mask),
                    &pq_i,
                    &cp_i,
                    &opts_i,
                    true,
                )
                .await
                .map_err(to_engine_err)?;
                Ok((st, ()))
            }
        })
        .await?;
        return Ok(super::statistics::format_statistics_response(
            geojson,
            pq.return_geometry,
            ndjson,
            None,
        ));
    }

    let (mask, _) = PolygonMask::from_geojson_in_crs(&geojson, pq.coord_crs.as_ref())?;
    let stats = compute_copc_mask_stats(&copc, &src_crs, Some(&mask), pq, cp, &stats_opts, false)
        .await?;
    let out = if geojson.get("type").and_then(Value::as_str) == Some("Feature") {
        if !geojson.get("properties").is_some_and(Value::is_object) {
            geojson["properties"] = json!({});
        }
        geojson["properties"]["statistics"] = stats;
        geojson
    } else {
        json!({
            "type": "Feature",
            "geometry": geojson,
            "properties": { "statistics": stats },
        })
    };
    Ok(super::statistics::format_statistics_response(
        out,
        pq.return_geometry,
        ndjson,
        None,
    ))
}

// ============================================================================
// Vector Contours: GET /copc/contours & GET /copc/tiles/...geojson?algorithm=contours
// ============================================================================

async fn handle_contours(
    engine: &Arc<TileEngine>,
    url: &str,
    pq: &ParsedQuery,
    cp: &CopcParams,
    if_none_match: Option<&str>,
) -> Result<super::Resp, CopcRouteError> {
    let spec = super::contours::contour_spec_from_query(pq)?;
    let copc = open_with_retry_once(&engine.store, url).await?;
    let (src_crs, _, _) = copc.resolve_crs(pq.coord_crs.as_ref(), pq.coord_crs_epsg)?;

    let (dst_crs, dst_epsg) = pq
        .dst_crs
        .clone()
        .or_else(|| pq.bounds_crs.clone())
        .unwrap_or((CrsModel::Geographic, 4326));
    let max_dim = if pq.keys.iter().any(|k| k == "max_size") || pq.max_size_zero {
        super::contours::contour_max_size(pq)
    } else {
        DEFAULT_CONTOUR_MAX_SIZE
    };

    let ds_wgs = copc.wgs84_bounds(&src_crs);
    let dst_bbox = if let Some(raw_bbox) = pq.bbox_param {
        let in_crs_pair = pq
            .bbox_crs
            .as_ref()
            .map(|(c, e)| (c, *e))
            .or_else(|| pq.coord_crs.as_ref().zip(pq.coord_crs_epsg));
        let raw_bbox = resolve_input_bbox(raw_bbox, in_crs_pair.map(|(c, _)| c))?;
        let (in_crs, in_epsg) = match in_crs_pair {
            Some((c, e)) => (c, e),
            None => (&CrsModel::Geographic, 4326),
        };
        if in_epsg == dst_epsg {
            normalize_render_bbox(raw_bbox, &dst_crs)?
        } else {
            project_bbox_5x5(raw_bbox, in_crs, &dst_crs).ok_or_else(|| {
                CopcRouteError::BadRequest("contour bbox could not be projected to dst_crs".into())
            })?
        }
    } else if dst_epsg == 4326 {
        normalize_render_bbox(ds_wgs, &dst_crs)?
    } else {
        reproject_wgs84_bounds(ds_wgs, &dst_crs)?
    };

    let dx = (dst_bbox[2] - dst_bbox[0]).abs().max(1e-9);
    let dy = (dst_bbox[3] - dst_bbox[1]).abs().max(1e-9);
    let (def_w, def_h) = if dx >= dy {
        (max_dim, ((f64::from(max_dim) * (dy / dx)).round() as u32).max(2))
    } else {
        (((f64::from(max_dim) * (dx / dy)).round() as u32).max(2), max_dim)
    };
    let (raw_w, raw_h) = resolve_query_dims(def_w, def_h, pq.width, pq.height);
    let (out_w, out_h) = super::contours::validate_contour_dims(pq, raw_w, raw_h)?;

    let opts = splat_options_from_params(cp);
    let halo_px = DEFAULT_HALO_PX.max(opts.max_fill_px);
    let rs = super::contours::contour_resample(pq);
    let values = match splat_copc_halo_band(
        &copc,
        &src_crs,
        &dst_crs,
        dst_bbox,
        out_w,
        out_h,
        halo_px,
        &opts,
    )
    .await?
    {
        Some((band, _)) => {
            let blocks = [Some(&band)];
            let mut src = cogzilla_kernel::BandSource::new(
                band.width,
                band.height,
                band.width,
                band.height,
                0,
                0,
                1,
                1,
                &blocks,
            );
            if let Some(nd) = pq.nodata {
                src = src.with_nodata_override(Some(nd));
            }
            let w = out_w as usize;
            let h = out_h as usize;
            let hf = halo_px as f32;
            let mut out = Vec::with_capacity(w * h);
            for py in 0..h {
                for px in 0..w {
                    out.push(f64::from(sample_general(&src, hf + px as f32, hf + py as f32, rs)));
                }
            }
            out
        }
        None => vec![f64::NAN; (out_w as usize) * (out_h as usize)],
    };

    let grid = ContourGrid::from_pixel_centers(dst_bbox, out_w as usize, out_h as usize, values)
        .map_err(EngineError::BadRequest)?;
    let bytes = Bytes::from(extract_contours_geojson(&grid, &dst_crs, &dst_crs, &spec)?);
    let etag_hdr = crate::tile_cache::compute_tile_etag(Some(&copc.validator), &bytes);
    Ok(cached_resp_with_etag(
        bytes,
        "application/geo+json",
        etag_hdr,
        if_none_match,
    ))
}

#[allow(clippy::too_many_arguments)]
async fn handle_contour_tile(
    engine: &Arc<TileEngine>,
    url: &str,
    tms_id: &str,
    z: u8,
    x: u32,
    y: u32,
    scale_opt: Option<u32>,
    pq: &ParsedQuery,
    cp: &CopcParams,
    if_none_match: Option<&str>,
) -> Result<super::Resp, CopcRouteError> {
    if pq.algorithm.as_deref() != Some("contours") {
        return Err(CopcRouteError::BadRequest(
            ".geojson tile output is only supported when algorithm=contours".into(),
        ));
    }
    let spec = super::contours::contour_spec_from_query(pq)?;
    let Some(tms_def) = crate::tms::lookup_tms(tms_id) else {
        return Err(CopcRouteError::BadRequest(format!(
            "tile matrix set '{tms_id}' is not supported (see /tileMatrixSets)"
        )));
    };
    let base_ts = if pq
        .keys
        .iter()
        .any(|k| matches!(k.as_str(), "tilesize" | "tile_size"))
    {
        pq.tile_size
    } else {
        256 * scale_opt.unwrap_or(1).clamp(1, 4)
    };
    let n_cells = base_ts.clamp(16, 256);
    let Some(tb) = tms_def.tile_bounds(z, x, y, pq.buffer, base_ts) else {
        return Err(CopcRouteError::NotFound(format!(
            "tile {z}/{x}/{y} out of range for '{tms_id}'"
        )));
    };
    let tms_crs = tms_def.crs_model()?;
    let dst_crs = pq
        .dst_crs
        .as_ref()
        .map(|(c, _)| c.clone())
        .unwrap_or(CrsModel::Geographic);

    let copc = open_with_retry_once(&engine.store, url).await?;
    let (src_crs, _, _) = copc.resolve_crs(pq.coord_crs.as_ref(), pq.coord_crs_epsg)?;
    let (expanded_bbox, n_plus_1) = expanded_corner_bbox(tb, n_cells);
    let opts = splat_options_from_params(cp);
    let halo_px = DEFAULT_HALO_PX.max(opts.max_fill_px);
    let rs = super::contours::contour_resample(pq);

    let Some((band, _)) = splat_copc_halo_band(
        &copc,
        &src_crs,
        &tms_crs,
        expanded_bbox,
        n_plus_1,
        n_plus_1,
        halo_px,
        &opts,
    )
    .await?
    else {
        return Err(CopcRouteError::NoContent);
    };

    let blocks = [Some(&band)];
    let mut src = cogzilla_kernel::BandSource::new(
        band.width,
        band.height,
        band.width,
        band.height,
        0,
        0,
        1,
        1,
        &blocks,
    );
    if let Some(nd) = pq.nodata {
        src = src.with_nodata_override(Some(nd));
    }
    let n = n_plus_1 as usize;
    let hf = halo_px as f32;
    let mut values = Vec::with_capacity(n * n);
    for py in 0..n {
        for px in 0..n {
            values.push(f64::from(sample_general(
                &src,
                hf + px as f32,
                hf + py as f32,
                rs,
            )));
        }
    }

    let grid = ContourGrid::from_vertex_corners(tb, n, n, values)
        .map_err(EngineError::BadRequest)?;
    let bytes = Bytes::from(extract_contours_geojson(&grid, &tms_crs, &dst_crs, &spec)?);
    let etag_hdr = crate::tile_cache::compute_tile_etag(Some(&copc.validator), &bytes);
    Ok(cached_resp_with_etag(
        bytes,
        "application/geo+json",
        etag_hdr,
        if_none_match,
    ))
}
