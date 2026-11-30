//! Cloud-native Raster & Terrain PMTiles v3 engine: archive opening, directory caching,
//! tile fetching, terrain/raster decoding, 3×3 neighbor halo assembly, and kernel/GPU rendering.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

use cogzilla_codec::{BandData, DecodedBand, ImageFormatHint};
use cogzilla_io::IoError;
use cogzilla_kernel::ExprProgram;
use cogzilla_pmtiles::{Compression, PmTilesError, PmTilesHeader, TileType};
use cogzilla_proj::{CoordPlan, TileCoord, tile_bounds_3857};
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
    CachedDecodedTile, OpenedPmTiles, PmTilesArchiveCache, PmTilesDecodedTileCache,
    PmTilesFreshness, PmTilesLeafDirCache, clear_pmtiles_cache, is_cached_archive_fresh,
    pmtiles_archive_cache, pmtiles_decoded_tile_cache, pmtiles_leaf_dir_cache,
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

pub struct PmTilesMetrics {
    pub archives_opened: AtomicU64,
    pub leaf_dir_fetches: AtomicU64,
    pub tiles_fetched: AtomicU64,
    pub passthrough_hits: AtomicU64,
    pub tile_holes: AtomicU64,
    pub bytes_decoded: AtomicU64,
}

pub static PMTILES_METRICS: PmTilesMetrics = PmTilesMetrics {
    archives_opened: AtomicU64::new(0),
    leaf_dir_fetches: AtomicU64::new(0),
    tiles_fetched: AtomicU64::new(0),
    passthrough_hits: AtomicU64::new(0),
    tile_holes: AtomicU64::new(0),
    bytes_decoded: AtomicU64::new(0),
};

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn archive_cache_entries() -> usize {
    pmtiles_archive_cache().len()
}

#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
fn archive_cache_entries() -> usize {
    0
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn leaf_dir_cache_bytes() -> u64 {
    pmtiles_leaf_dir_cache().current_bytes()
}

#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
fn leaf_dir_cache_bytes() -> u64 {
    0
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn decoded_tile_cache_bytes() -> u64 {
    pmtiles_decoded_tile_cache().current_bytes()
}

#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
fn decoded_tile_cache_bytes() -> u64 {
    0
}

pub fn pmtiles_stats_json() -> Value {
    json!({
        "archives_opened": PMTILES_METRICS.archives_opened.load(Ordering::Relaxed),
        "leaf_dir_fetches": PMTILES_METRICS.leaf_dir_fetches.load(Ordering::Relaxed),
        "tiles_fetched": PMTILES_METRICS.tiles_fetched.load(Ordering::Relaxed),
        "passthrough_hits": PMTILES_METRICS.passthrough_hits.load(Ordering::Relaxed),
        "tile_holes": PMTILES_METRICS.tile_holes.load(Ordering::Relaxed),
        "bytes_decoded": PMTILES_METRICS.bytes_decoded.load(Ordering::Relaxed),
        "archive_cache_entries": archive_cache_entries(),
        "leaf_dir_cache_bytes": leaf_dir_cache_bytes(),
        "decoded_tile_cache_bytes": decoded_tile_cache_bytes(),
    })
}

pub fn append_pmtiles_metrics(out: &mut String) {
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
        archive_cache_entries()
    );
    let _ = writeln!(out, "# HELP cogzilla_pmtiles_leaf_dir_cache_bytes Resident bytes in the PMTiles leaf directory cache.");
    let _ = writeln!(out, "# TYPE cogzilla_pmtiles_leaf_dir_cache_bytes gauge");
    let _ = writeln!(
        out,
        "cogzilla_pmtiles_leaf_dir_cache_bytes {}",
        leaf_dir_cache_bytes()
    );
    let _ = writeln!(out, "# HELP cogzilla_pmtiles_decoded_tile_cache_bytes Resident bytes in the PMTiles decoded tile cache.");
    let _ = writeln!(out, "# TYPE cogzilla_pmtiles_decoded_tile_cache_bytes gauge");
    let _ = writeln!(
        out,
        "cogzilla_pmtiles_decoded_tile_cache_bytes {}",
        decoded_tile_cache_bytes()
    );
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
    TilerError::BadGateway(err.to_string())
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

pub fn web_mercator_buffered_3857_bbox(
    z: u8,
    x: u32,
    y: u32,
    buffer: f32,
    tile_size: u32,
) -> [f64; 4] {
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(TileCoord { z, x, y });
    let pad_x = (max_x - min_x) * (buffer as f64 / tile_size as f64);
    let pad_y = (max_y - min_y) * (buffer as f64 / tile_size as f64);
    [min_x - pad_x, min_y - pad_y, max_x + pad_x, max_y + pad_y]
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
