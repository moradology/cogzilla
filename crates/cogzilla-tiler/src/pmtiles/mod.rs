//! Cloud-native Raster & Terrain PMTiles v3 engine: archive opening, directory caching,
//! tile fetching, terrain/raster decoding, 3×3 neighbor halo assembly, and kernel/GPU rendering.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::ExprProgram;
use cogzilla_codec::{BandData, DecodedBand, ImageFormatHint};
use cogzilla_io::IoError;
pub use cogzilla_pmtiles::{
    Compression, DirEntry, ErrorKind, PmTilesError, PmTilesHeader, PmTilesMetadata,
    TerrainEncoding, TileType,
};
use cogzilla_proj::CoordPlan;
use serde_json::{Value, json};

use crate::error::TilerError;

/// Maximum byte length of an individual tile payload.
pub const MAX_PMTILES_TILE_BYTES: usize = 32 * 1024 * 1024;
/// Default memory budget for cached leaf directories.
pub const MAX_LEAF_DIR_CACHE_BYTES: u64 = 16 * 1024 * 1024;
/// Default memory budget for decoded tiles.
pub const MAX_DECODED_TILE_CACHE_BYTES: u64 = 64 * 1024 * 1024;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod bake;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod cache;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod dispatch;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod general;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod io;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod render;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use self::cache::{
    CachedDecodedTile, OpenedPmTiles, PmTilesArchiveCache, PmTilesDecodedTileCache,
    PmTilesFreshness, PmTilesLeafDirCache, is_cached_archive_fresh,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use self::dispatch::{
    PmTilesGridLayout, RasterDispatchParams, TerrainDispatchParams, dispatch_raster_n,
    dispatch_terrain_n,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use self::general::{
    PmTilesGeneralLayout, PmTilesGeneralOpts, PmTilesGeneralOutput, PmTilesRasterGrid,
    render_pmtiles_general_raster, render_pmtiles_general_terrain,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use self::io::{
    PmTilesPointResult, PmTilesPointSample, PmTilesPointValues, fetch_and_decode_elevation,
    fetch_and_decode_raster, fetch_passthrough_tile, fetch_passthrough_tile_with_retry,
    fetch_raw_tile_payload, fetch_uncompressed_tile_payload, lookup_tile_byte_range, open_pmtiles,
    sample_pmtiles_point, sample_pmtiles_point_elevation,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use self::render::{PmTilesRenderParams, PmTilesRenderedTile, render_pmtiles_decoded};

// ============================================================================
// Telemetry & Metrics Snapshots
// ============================================================================

/// Counters for archive reads, cache hits and decoding.
#[derive(Debug, Default)]
pub struct PmTilesMetrics {
    /// Archives opened.
    pub archives_opened: AtomicU64,
    /// Leaf directories fetched.
    pub leaf_dir_fetches: AtomicU64,
    /// Tile payloads fetched.
    pub tiles_fetched: AtomicU64,
    /// Tiles served from their encoded payload.
    pub passthrough_hits: AtomicU64,
    /// Tile coordinates absent from the archive.
    pub tile_holes: AtomicU64,
    /// Number of decoded bytes.
    pub bytes_decoded: AtomicU64,
}

/// Point-in-time snapshot of [`PmTilesMetrics`] counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PmTilesMetricsSnapshot {
    /// Archives opened.
    pub archives_opened: u64,
    /// Leaf directories fetched.
    pub leaf_dir_fetches: u64,
    /// Tile payloads fetched.
    pub tiles_fetched: u64,
    /// Tiles served from their encoded payload.
    pub passthrough_hits: u64,
    /// Tile coordinates absent from the archive.
    pub tile_holes: u64,
    /// Number of decoded bytes.
    pub bytes_decoded: u64,
}

impl PmTilesMetrics {
    /// Create zeroed counters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Read the current value of each counter.
    pub fn snapshot(&self) -> PmTilesMetricsSnapshot {
        PmTilesMetricsSnapshot {
            archives_opened: self.archives_opened.load(Ordering::Relaxed),
            leaf_dir_fetches: self.leaf_dir_fetches.load(Ordering::Relaxed),
            tiles_fetched: self.tiles_fetched.load(Ordering::Relaxed),
            passthrough_hits: self.passthrough_hits.load(Ordering::Relaxed),
            tile_holes: self.tile_holes.load(Ordering::Relaxed),
            bytes_decoded: self.bytes_decoded.load(Ordering::Relaxed),
        }
    }
}

/// Point-in-time snapshot of [`PmTilesState`] telemetry counters and cache occupancy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PmTilesStats {
    /// Archives opened.
    pub archives_opened: u64,
    /// Leaf directories fetched.
    pub leaf_dir_fetches: u64,
    /// Tile payloads fetched.
    pub tiles_fetched: u64,
    /// Tiles served from their encoded payload.
    pub passthrough_hits: u64,
    /// Tile coordinates absent from the archive.
    pub tile_holes: u64,
    /// Number of decoded bytes.
    pub bytes_decoded: u64,
    /// Number of cached open archives.
    pub archive_cache_entries: usize,
    /// Bytes occupied by cached leaf directories.
    pub leaf_dir_cache_bytes: u64,
    /// Bytes occupied by cached decoded tiles.
    pub decoded_tile_cache_bytes: u64,
}

/// Context-scoped PMTiles caches and telemetry metrics owned by [`crate::TilerContext`].
///
/// Replaces the former process-wide `OnceLock` caches and `PMTILES_METRICS` static so
/// multiple `TilerContext` instances in the same process maintain isolated PMTiles state.
#[derive(Debug)]
pub struct PmTilesState {
    pub(crate) working_mem: std::sync::RwLock<std::sync::Arc<cogzilla_rt::WorkingMemoryBudget>>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub archive_cache: PmTilesArchiveCache,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub leaf_dir_cache: PmTilesLeafDirCache,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub decoded_tile_cache: PmTilesDecodedTileCache,
    pub metrics: PmTilesMetrics,
}

impl Default for PmTilesState {
    fn default() -> Self {
        Self::new()
    }
}

impl PmTilesState {
    pub fn new() -> Self {
        Self::with_total_budget(MAX_LEAF_DIR_CACHE_BYTES + MAX_DECODED_TILE_CACHE_BYTES)
    }

    /// Construct from one total byte budget, split 1/5 leaf directories and 4/5 decoded tiles.
    /// 80 MiB gives 16 + 64 MiB; `0` disables both caches.
    #[cfg_attr(
        not(all(feature = "native-io", not(target_arch = "wasm32"))),
        allow(unused_variables)
    )]
    pub fn with_total_budget(total_bytes: u64) -> Self {
        let leaf_dir_bytes = total_bytes / 5;
        let decoded_tile_bytes = total_bytes - leaf_dir_bytes;
        Self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            archive_cache: PmTilesArchiveCache::new(),
            working_mem: std::sync::RwLock::new(std::sync::Arc::new(
                cogzilla_rt::WorkingMemoryBudget::unlimited(),
            )),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            leaf_dir_cache: PmTilesLeafDirCache::new(leaf_dir_bytes),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            decoded_tile_cache: PmTilesDecodedTileCache::new(decoded_tile_bytes),
            metrics: PmTilesMetrics::new(),
        }
    }

    /// Flush all cached PMTiles archives, leaf directories, and decoded tiles in this context.
    pub fn clear_caches(&self) {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.archive_cache.clear();
            self.leaf_dir_cache.clear();
            self.decoded_tile_cache.clear();
        }
    }

    pub fn archive_cache_entries(&self) -> usize {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.archive_cache.len()
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            0
        }
    }

    pub fn leaf_dir_cache_bytes(&self) -> u64 {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.leaf_dir_cache.current_bytes()
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            0
        }
    }

    pub fn decoded_tile_cache_bytes(&self) -> u64 {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.decoded_tile_cache.current_bytes()
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            0
        }
    }

    pub fn stats(&self) -> PmTilesStats {
        let m = self.metrics.snapshot();
        PmTilesStats {
            archives_opened: m.archives_opened,
            leaf_dir_fetches: m.leaf_dir_fetches,
            tiles_fetched: m.tiles_fetched,
            passthrough_hits: m.passthrough_hits,
            tile_holes: m.tile_holes,
            bytes_decoded: m.bytes_decoded,
            archive_cache_entries: self.archive_cache_entries(),
            leaf_dir_cache_bytes: self.leaf_dir_cache_bytes(),
            decoded_tile_cache_bytes: self.decoded_tile_cache_bytes(),
        }
    }

    pub fn stats_json(&self) -> Value {
        let s = self.stats();
        json!({
            "archives_opened": s.archives_opened,
            "leaf_dir_fetches": s.leaf_dir_fetches,
            "tiles_fetched": s.tiles_fetched,
            "passthrough_hits": s.passthrough_hits,
            "tile_holes": s.tile_holes,
            "bytes_decoded": s.bytes_decoded,
            "archive_cache_entries": s.archive_cache_entries,
            "leaf_dir_cache_bytes": s.leaf_dir_cache_bytes,
            "decoded_tile_cache_bytes": s.decoded_tile_cache_bytes,
        })
    }
}

pub fn clear_pmtiles_cache(state: &PmTilesState) {
    state.clear_caches();
}

pub fn pmtiles_stats_json(state: &PmTilesState) -> Value {
    state.stats_json()
}

// ============================================================================
// Pure Error Mapping & Validation Helpers
// ============================================================================

pub fn map_pmtiles_err(err: PmTilesError) -> TilerError {
    match err {
        PmTilesError::UnsupportedCompression(_) => TilerError::NotImplemented(err.to_string()),
        PmTilesError::Decompress(_) => TilerError::Upstream(err.to_string()),
        other => TilerError::BadRequest(other.to_string()),
    }
}

pub fn map_codec_err(err: cogzilla_codec::CodecError) -> TilerError {
    TilerError::Io(IoError::Codec(err))
}

pub fn is_source_changed(err: &TilerError) -> bool {
    match err {
        TilerError::Shared(inner) => is_source_changed(inner),
        TilerError::Io(e) => matches!(e.root(), IoError::SourceChanged { .. }),
        _ => false,
    }
}

pub fn ensure_supported_archive_header(header: &PmTilesHeader) -> Result<(), TilerError> {
    if matches!(header.tile_type, TileType::Unknown | TileType::Other(_)) {
        return Err(TilerError::NotImplemented(format!(
            "unsupported PMTiles tile_type {:?}",
            header.tile_type
        )));
    }
    if matches!(
        header.internal_compression,
        Compression::Unknown | Compression::Other(_)
    ) {
        return Err(TilerError::NotImplemented(format!(
            "unsupported PMTiles internal_compression {:?}",
            header.internal_compression
        )));
    }
    if matches!(
        header.tile_compression,
        Compression::Unknown | Compression::Other(_)
    ) {
        return Err(TilerError::NotImplemented(format!(
            "unsupported PMTiles tile_compression {:?}",
            header.tile_compression
        )));
    }
    Ok(())
}

pub fn tile_type_image_hint(tile_type: TileType) -> Result<ImageFormatHint, TilerError> {
    match tile_type {
        TileType::Png => Ok(ImageFormatHint::Png),
        TileType::Jpeg => Ok(ImageFormatHint::Jpeg),
        TileType::Webp => Ok(ImageFormatHint::Webp),
        TileType::Mvt => Err(TilerError::BadRequest(
            "PMTiles archive contains MVT vector tiles; raster decoding, image conversion, and terrain algorithms are not supported on vector archives".into(),
        )),
        TileType::Avif => Err(TilerError::NotImplemented(
            "AVIF image decoding is not implemented; only PNG, JPEG, and WebP PMTiles support decoding and dynamic rendering".into(),
        )),
        other => Err(TilerError::NotImplemented(format!(
            "unsupported PMTiles tile_type {other:?}"
        ))),
    }
}

pub fn ext_matches_tile_type(ext: &str, tile_type: TileType) -> bool {
    match tile_type {
        TileType::Mvt => matches!(ext, "mvt" | "pbf"),
        TileType::Png => matches!(ext, "png" | "pngraw"),
        TileType::Jpeg => matches!(ext, "jpg" | "jpeg"),
        TileType::Webp => ext == "webp",
        TileType::Avif => ext == "avif",
        _ => false,
    }
}

pub fn pmtiles_needs_dem_halo(algorithm: Option<&str>) -> bool {
    algorithm.is_some_and(|a| {
        crate::algorithms::lookup_algorithm(a).is_some_and(|d| {
            d.dem_margin.is_some()
                || (d.kind == crate::algorithms::AlgorithmKind::Dem
                    && !matches!(
                        d.id,
                        crate::algorithms::AlgorithmId::Terrarium
                            | crate::algorithms::AlgorithmId::TerrainRgb
                            | crate::algorithms::AlgorithmId::Contours
                    ))
        })
    })
}

pub fn pmtiles_needs_expr_halo(expr_raw: Option<&str>) -> bool {
    expr_raw.is_some_and(|raw| {
        raw.split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .any(|part| ExprProgram::compile(part).is_ok_and(|p| p.halo_pixels() > 0))
    })
}

pub fn resolve_pmtiles_tile_size(
    tile_px: u32,
    scale_opt: Option<u32>,
    has_explicit_ts: bool,
    requested_tile_size: u32,
    max_ts: u32,
) -> Result<u32, TilerError> {
    let ts = match scale_opt {
        Some(sc) => tile_px.saturating_mul(sc),
        None if has_explicit_ts => requested_tile_size,
        None => tile_px,
    };
    if ts == 0 || ts > max_ts {
        return Err(TilerError::BadRequest(format!(
            "tile_size {ts} out of allowed range 1..={max_ts}"
        )));
    }
    Ok(ts)
}

pub use crate::geo::web_mercator_buffered_3857_bbox;

fn pmtiles_origin(ox: u32, oy: u32) -> cogzilla_proj::PlanOrigin {
    cogzilla_proj::PlanOrigin {
        col: i32::try_from(ox).unwrap_or(i32::MAX),
        row: i32::try_from(oy).unwrap_or(i32::MAX),
    }
}

pub fn build_pmtiles_coord_plan<const N: usize>(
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
    let origin = pmtiles_origin(ox, oy);
    for i in 0..N {
        let off = (i as f64 - buf + 0.5) * step - 0.5;
        u[i] = off as f32;
        v[i] = off as f32;
    }
    let bounds = |base: i32, tiles: u32| {
        let last =
            (i64::from(tiles).saturating_mul(i64::from(tile_px)) - 1).min(i64::from(i32::MAX));
        let lo = i64::from(base).saturating_add(u[0].floor() as i64);
        let hi = i64::from(base).saturating_add(u[N - 1].ceil() as i64);
        (
            lo.clamp(0, i64::from(i32::MAX)) as i32,
            hi.clamp(i64::from(i32::MIN), last) as i32,
            lo >= 0 && hi <= last,
        )
    };
    let (src_min_col, src_max_col, in_x) = bounds(origin.col, grid_w);
    let (src_min_row, src_max_row, in_y) = bounds(origin.row, grid_h);
    let all_in_bounds = in_x && in_y;
    CoordPlan::Separable1D {
        origin,
        u,
        v,
        src_min_col,
        src_max_col,
        src_min_row,
        src_max_row,
        all_in_bounds,
    }
}

pub fn apply_expr_to_band(band: &DecodedBand, prog: &ExprProgram) -> DecodedBand {
    apply_expr_to_band_with_nodata(band, prog, None)
}

fn apply_expr_to_band_with_nodata(
    band: &DecodedBand,
    prog: &ExprProgram,
    nodata: Option<f64>,
) -> DecodedBand {
    let n = band.data.len();
    let mut slab = cogzilla_codec::AlignedF32Slab::new_uninit(n);
    let dst = slab.as_mut_slice();
    let mut any_valid = false;
    let mut any_nodata = false;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for (i, out_slot) in dst.iter_mut().enumerate() {
        let v = band.data.get_f32(i);
        let out = if v.is_finite() && nodata != Some(f64::from(v)) {
            prog.eval(&[v])
        } else {
            f32::NAN
        };
        *out_slot = out;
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

#[cfg(test)]
mod tests;
