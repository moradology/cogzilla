//! Cloud-native Raster & Terrain PMTiles v3 engine: archive opening, directory caching,
//! tile fetching, terrain/raster decoding, 3×3 neighbor halo assembly, and kernel/GPU rendering.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

use cogzilla_codec::{BandData, DecodedBand, ImageFormatHint};
use cogzilla_io::IoError;
use cogzilla_kernel::ExprProgram;
use cogzilla_pmtiles::{Compression, PmTilesError, PmTilesHeader, TileType};
use cogzilla_proj::CoordPlan;
use serde_json::{Value, json};

use crate::error::TilerError;

pub const MAX_PMTILES_TILE_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_LEAF_DIR_CACHE_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_DECODED_TILE_CACHE_BYTES: u64 = 64 * 1024 * 1024;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod cache;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod dispatch;
pub mod general;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod io;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod render;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use self::cache::{
    CachedDecodedTile, OpenedPmTiles, PmTilesArchiveCache, PmTilesBackend,
    PmTilesDecodedTileCache, PmTilesFreshness, PmTilesLeafDirCache, PmTilesRangeReader,
    is_cached_archive_fresh,
};
pub use self::general::{
    PmTilesGeneralOpts, render_pmtiles_general_raster, render_pmtiles_general_terrain,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use self::io::{
    PmTilesPointSample, fetch_and_decode_elevation, fetch_and_decode_raster,
    fetch_passthrough_tile_with_retry, fetch_raw_tile_payload, fetch_uncompressed_tile_payload,
    lookup_tile_byte_range, open_pmtiles, sample_pmtiles_point_elevation,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use self::dispatch::{dispatch_raster_n, dispatch_terrain_n};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use self::render::{PmTilesRenderParams, PmTilesRenderedTile, render_pmtiles_decoded};

// ============================================================================
// Telemetry & Prometheus Metrics
// ============================================================================

#[derive(Debug, Default)]
pub struct PmTilesMetrics {
    pub archives_opened: AtomicU64,
    pub leaf_dir_fetches: AtomicU64,
    pub tiles_fetched: AtomicU64,
    pub passthrough_hits: AtomicU64,
    pub tile_holes: AtomicU64,
    pub bytes_decoded: AtomicU64,
}

impl PmTilesMetrics {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Context-scoped PMTiles caches and telemetry metrics owned by [`crate::TilerContext`].
///
/// Replaces the former process-wide `OnceLock` caches and `PMTILES_METRICS` static so
/// multiple `TilerContext` instances in the same process maintain isolated PMTiles state.
#[derive(Debug)]
pub struct PmTilesState {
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
        Self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            archive_cache: PmTilesArchiveCache::new(),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            leaf_dir_cache: PmTilesLeafDirCache::new(MAX_LEAF_DIR_CACHE_BYTES),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            decoded_tile_cache: PmTilesDecodedTileCache::new(MAX_DECODED_TILE_CACHE_BYTES),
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

    pub fn stats_json(&self) -> Value {
        json!({
            "archives_opened": self.metrics.archives_opened.load(Ordering::Relaxed),
            "leaf_dir_fetches": self.metrics.leaf_dir_fetches.load(Ordering::Relaxed),
            "tiles_fetched": self.metrics.tiles_fetched.load(Ordering::Relaxed),
            "passthrough_hits": self.metrics.passthrough_hits.load(Ordering::Relaxed),
            "tile_holes": self.metrics.tile_holes.load(Ordering::Relaxed),
            "bytes_decoded": self.metrics.bytes_decoded.load(Ordering::Relaxed),
            "archive_cache_entries": self.archive_cache_entries(),
            "leaf_dir_cache_bytes": self.leaf_dir_cache_bytes(),
            "decoded_tile_cache_bytes": self.decoded_tile_cache_bytes(),
        })
    }

    pub fn append_metrics(&self, out: &mut String) {
        let _ = writeln!(out, "# HELP cogzilla_pmtiles_archives_opened_total Total PMTiles archives opened.");
        let _ = writeln!(out, "# TYPE cogzilla_pmtiles_archives_opened_total counter");
        let _ = writeln!(
            out,
            "cogzilla_pmtiles_archives_opened_total {}",
            self.metrics.archives_opened.load(Ordering::Relaxed)
        );
        let _ = writeln!(out, "# HELP cogzilla_pmtiles_leaf_dir_fetches_total Total PMTiles leaf directory fetches.");
        let _ = writeln!(out, "# TYPE cogzilla_pmtiles_leaf_dir_fetches_total counter");
        let _ = writeln!(
            out,
            "cogzilla_pmtiles_leaf_dir_fetches_total {}",
            self.metrics.leaf_dir_fetches.load(Ordering::Relaxed)
        );
        let _ = writeln!(out, "# HELP cogzilla_pmtiles_tiles_fetched_total Total PMTiles tiles fetched.");
        let _ = writeln!(out, "# TYPE cogzilla_pmtiles_tiles_fetched_total counter");
        let _ = writeln!(
            out,
            "cogzilla_pmtiles_tiles_fetched_total {}",
            self.metrics.tiles_fetched.load(Ordering::Relaxed)
        );
        let _ = writeln!(out, "# HELP cogzilla_pmtiles_passthrough_hits_total Zero-decode PMTiles pass-through tiles.");
        let _ = writeln!(out, "# TYPE cogzilla_pmtiles_passthrough_hits_total counter");
        let _ = writeln!(
            out,
            "cogzilla_pmtiles_passthrough_hits_total {}",
            self.metrics.passthrough_hits.load(Ordering::Relaxed)
        );
        let _ = writeln!(out, "# HELP cogzilla_pmtiles_tile_holes_total Missing sparse interior PMTiles tiles (204).");
        let _ = writeln!(out, "# TYPE cogzilla_pmtiles_tile_holes_total counter");
        let _ = writeln!(
            out,
            "cogzilla_pmtiles_tile_holes_total {}",
            self.metrics.tile_holes.load(Ordering::Relaxed)
        );
        let _ = writeln!(out, "# HELP cogzilla_pmtiles_bytes_decoded_total Resident bytes decoded from PMTiles tiles.");
        let _ = writeln!(out, "# TYPE cogzilla_pmtiles_bytes_decoded_total counter");
        let _ = writeln!(
            out,
            "cogzilla_pmtiles_bytes_decoded_total {}",
            self.metrics.bytes_decoded.load(Ordering::Relaxed)
        );
        let _ = writeln!(out, "# HELP cogzilla_pmtiles_archive_cache_entries Cached opened PMTiles archives.");
        let _ = writeln!(out, "# TYPE cogzilla_pmtiles_archive_cache_entries gauge");
        let _ = writeln!(
            out,
            "cogzilla_pmtiles_archive_cache_entries {}",
            self.archive_cache_entries()
        );
        let _ = writeln!(out, "# HELP cogzilla_pmtiles_leaf_dir_cache_bytes Resident bytes in the PMTiles leaf directory cache.");
        let _ = writeln!(out, "# TYPE cogzilla_pmtiles_leaf_dir_cache_bytes gauge");
        let _ = writeln!(
            out,
            "cogzilla_pmtiles_leaf_dir_cache_bytes {}",
            self.leaf_dir_cache_bytes()
        );
        let _ = writeln!(out, "# HELP cogzilla_pmtiles_decoded_tile_cache_bytes Resident bytes in the PMTiles decoded tile cache.");
        let _ = writeln!(out, "# TYPE cogzilla_pmtiles_decoded_tile_cache_bytes gauge");
        let _ = writeln!(
            out,
            "cogzilla_pmtiles_decoded_tile_cache_bytes {}",
            self.decoded_tile_cache_bytes()
        );
    }
}

pub fn clear_pmtiles_cache(state: &PmTilesState) {
    state.clear_caches();
}

pub fn pmtiles_stats_json(state: &PmTilesState) -> Value {
    state.stats_json()
}

pub fn append_pmtiles_metrics(state: &PmTilesState, out: &mut String) {
    state.append_metrics(out);
}

// ============================================================================
// Pure Error Mapping & Validation Helpers
// ============================================================================

pub fn map_pmtiles_err(err: PmTilesError) -> TilerError {
    match err {
        PmTilesError::UnsupportedCompression(_) => TilerError::NotImplemented(err.to_string()),
        PmTilesError::Decompress(_) => TilerError::BadGateway(err.to_string()),
        other => TilerError::BadRequest(other.to_string()),
    }
}

pub fn map_codec_err(err: cogzilla_codec::CodecError) -> TilerError {
    TilerError::Io(IoError::Codec(err))
}

pub fn is_source_changed(err: &TilerError) -> bool {
    matches!(err, TilerError::Io(e) if matches!(e.root(), IoError::SourceChanged { .. }))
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

pub fn apply_expr_to_band(band: &DecodedBand, prog: &ExprProgram) -> DecodedBand {
    let n = band.data.len();
    let mut slab = cogzilla_codec::AlignedF32Slab::new_uninit(n);
    let dst = slab.as_mut_slice();
    let mut any_valid = false;
    let mut any_nodata = false;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for (i, out_slot) in dst.iter_mut().enumerate() {
        let v = band.data.get_f32(i);
        let out = if v.is_finite() {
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
