//! Cloud-native Raster & Terrain PMTiles v3 engine: archive opening, directory caching,
//! tile fetching, terrain/raster decoding, 3×3 neighbor halo assembly, and kernel/GPU rendering.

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
pub use self::dispatch::{
    PmTilesGridLayout, RasterDispatchParams, TerrainDispatchParams, dispatch_raster_n,
    dispatch_terrain_n,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use self::render::{PmTilesRenderParams, PmTilesRenderedTile, render_pmtiles_decoded};

// ============================================================================
// Telemetry & Metrics Snapshots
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

/// Point-in-time snapshot of [`PmTilesMetrics`] counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PmTilesMetricsSnapshot {
    pub archives_opened: u64,
    pub leaf_dir_fetches: u64,
    pub tiles_fetched: u64,
    pub passthrough_hits: u64,
    pub tile_holes: u64,
    pub bytes_decoded: u64,
}

impl PmTilesMetrics {
    pub fn new() -> Self {
        Self::default()
    }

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
    pub archives_opened: u64,
    pub leaf_dir_fetches: u64,
    pub tiles_fetched: u64,
    pub passthrough_hits: u64,
    pub tile_holes: u64,
    pub bytes_decoded: u64,
    pub archive_cache_entries: usize,
    pub leaf_dir_cache_bytes: u64,
    pub decoded_tile_cache_bytes: u64,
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
        PmTilesError::Decompress(_) => TilerError::BadGateway(err.to_string()),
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cogzilla_codec::{AlignedF32Slab, BlockStats, CodecError};

    use super::*;

    fn sample_header() -> PmTilesHeader {
        PmTilesHeader {
            root_dir_offset: 127,
            root_dir_bytes: 64,
            json_metadata_offset: 191,
            json_metadata_bytes: 2,
            leaf_dirs_offset: 193,
            leaf_dirs_bytes: 0,
            tile_data_offset: 193,
            tile_data_bytes: 128,
            addressed_tiles_count: 1,
            tile_entries_count: 1,
            tile_contents_count: 1,
            clustered: true,
            internal_compression: Compression::Gzip,
            tile_compression: Compression::None,
            tile_type: TileType::Png,
            min_zoom: 0,
            max_zoom: 4,
            min_lon_e7: -1_800_000_000,
            min_lat_e7: -850_000_000,
            max_lon_e7: 1_800_000_000,
            max_lat_e7: 850_000_000,
            center_zoom: 2,
            center_lon_e7: 0,
            center_lat_e7: 0,
        }
    }

    fn make_f32_band(width: u32, height: u32, values: &[f32]) -> DecodedBand {
        assert_eq!((width * height) as usize, values.len());
        let mut slab = AlignedF32Slab::new_uninit(values.len());
        slab.as_mut_slice().copy_from_slice(values);
        DecodedBand {
            width,
            height,
            data: BandData::F32(slab),
            stats: BlockStats::ALL_NODATA,
        }
    }

    #[test]
    fn constants_have_expected_limits() {
        assert_eq!(MAX_PMTILES_TILE_BYTES, 32 * 1024 * 1024);
        assert_eq!(MAX_LEAF_DIR_CACHE_BYTES, 16 * 1024 * 1024);
        assert_eq!(MAX_DECODED_TILE_CACHE_BYTES, 64 * 1024 * 1024);
    }

    #[test]
    fn metrics_default_and_snapshot_track_all_counters() {
        let m = PmTilesMetrics::new();
        assert_eq!(m.snapshot(), PmTilesMetricsSnapshot::default());

        m.archives_opened.fetch_add(2, Ordering::Relaxed);
        m.leaf_dir_fetches.fetch_add(5, Ordering::Relaxed);
        m.tiles_fetched.fetch_add(17, Ordering::Relaxed);
        m.passthrough_hits.fetch_add(9, Ordering::Relaxed);
        m.tile_holes.fetch_add(3, Ordering::Relaxed);
        m.bytes_decoded.fetch_add(4096, Ordering::Relaxed);

        assert_eq!(
            m.snapshot(),
            PmTilesMetricsSnapshot {
                archives_opened: 2,
                leaf_dir_fetches: 5,
                tiles_fetched: 17,
                passthrough_hits: 9,
                tile_holes: 3,
                bytes_decoded: 4096,
            }
        );
    }

    #[test]
    fn state_default_stats_json_and_isolation() {
        let s1 = PmTilesState::default();
        let s2 = PmTilesState::new();

        assert_eq!(s1.stats(), PmTilesStats::default());
        assert_eq!(s1.archive_cache_entries(), 0);
        assert_eq!(s1.leaf_dir_cache_bytes(), 0);
        assert_eq!(s1.decoded_tile_cache_bytes(), 0);

        s1.metrics.archives_opened.fetch_add(1, Ordering::Relaxed);
        s1.metrics.leaf_dir_fetches.fetch_add(2, Ordering::Relaxed);
        s1.metrics.tiles_fetched.fetch_add(3, Ordering::Relaxed);
        s1.metrics.passthrough_hits.fetch_add(4, Ordering::Relaxed);
        s1.metrics.tile_holes.fetch_add(5, Ordering::Relaxed);
        s1.metrics.bytes_decoded.fetch_add(6, Ordering::Relaxed);

        // s2 remains completely isolated from s1.
        assert_eq!(s2.stats(), PmTilesStats::default());

        let expected = json!({
            "archives_opened": 1,
            "leaf_dir_fetches": 2,
            "tiles_fetched": 3,
            "passthrough_hits": 4,
            "tile_holes": 5,
            "bytes_decoded": 6,
            "archive_cache_entries": 0,
            "leaf_dir_cache_bytes": 0,
            "decoded_tile_cache_bytes": 0,
        });
        assert_eq!(s1.stats_json(), expected);
        assert_eq!(pmtiles_stats_json(&s1), expected);

        clear_pmtiles_cache(&s1);
        // Clearing caches does not reset telemetry counters.
        assert_eq!(s1.stats().tiles_fetched, 3);
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[test]
    fn state_caches_accounting_and_clear() {
        use cogzilla_codec::DecodedTile;
        use cogzilla_pmtiles::DirEntry;

        let state = PmTilesState::new();
        state.metrics.tiles_fetched.fetch_add(11, Ordering::Relaxed);

        let entries = Arc::new(vec![
            DirEntry {
                tile_id: 0,
                offset: 0,
                length: 100,
                run_length: 1,
            },
            DirEntry {
                tile_id: 1,
                offset: 100,
                length: 200,
                run_length: 1,
            },
        ]);
        state
            .leaf_dir_cache
            .put(Arc::from("archive:leaf:0"), entries);

        let elev_band = Arc::new(make_f32_band(2, 2, &[1.0, 2.0, 3.0, 4.0]));
        state.decoded_tile_cache.put(
            Arc::from("archive:elev:0/0/0"),
            Some(CachedDecodedTile::Elevation(elev_band)),
        );
        let raster_tile = Arc::new(DecodedTile {
            bands: vec![make_f32_band(2, 2, &[10.0, 20.0, 30.0, 40.0])],
        });
        state.decoded_tile_cache.put(
            Arc::from("archive:raster:0/0/0"),
            Some(CachedDecodedTile::Raster(raster_tile)),
        );

        assert!(state.leaf_dir_cache_bytes() > 0);
        assert!(state.decoded_tile_cache_bytes() > 0);
        let stats = state.stats();
        assert_eq!(stats.leaf_dir_cache_bytes, state.leaf_dir_cache_bytes());
        assert_eq!(
            stats.decoded_tile_cache_bytes,
            state.decoded_tile_cache_bytes()
        );
        assert_eq!(
            state.stats_json()["leaf_dir_cache_bytes"],
            json!(stats.leaf_dir_cache_bytes)
        );
        assert_eq!(
            state.stats_json()["decoded_tile_cache_bytes"],
            json!(stats.decoded_tile_cache_bytes)
        );

        clear_pmtiles_cache(&state);
        assert_eq!(state.archive_cache_entries(), 0);
        assert_eq!(state.leaf_dir_cache_bytes(), 0);
        assert_eq!(state.decoded_tile_cache_bytes(), 0);
        assert!(state.leaf_dir_cache.get("archive:leaf:0").is_none());
        assert!(state.decoded_tile_cache.get("archive:elev:0/0/0").is_none());
        // Metrics remain intact after cache clear.
        assert_eq!(state.stats().tiles_fetched, 11);
    }

    #[test]
    fn map_pmtiles_err_classifies_all_variants() {
        let err = map_pmtiles_err(PmTilesError::UnsupportedCompression(Compression::Other(99)));
        assert!(
            matches!(err, TilerError::NotImplemented(ref msg) if msg.contains("Other(99)")),
            "expected NotImplemented, got {err:?}"
        );

        let err = map_pmtiles_err(PmTilesError::Decompress("corrupt gzip stream".into()));
        assert!(
            matches!(err, TilerError::BadGateway(ref msg) if msg.contains("corrupt gzip stream")),
            "expected BadGateway, got {err:?}"
        );

        let bad_request_cases = [
            PmTilesError::InvalidHeader("bad magic".into()),
            PmTilesError::UnsupportedVersion(2),
            PmTilesError::InvalidDirectory("truncated varint".into()),
            PmTilesError::InvalidMetadata("not json".into()),
            PmTilesError::InvalidTileCoord("z=33".into()),
            PmTilesError::SizeCapExceeded {
                limit: 1024,
                actual: 2048,
            },
        ];
        for case in bad_request_cases {
            let expected_msg = case.to_string();
            let mapped = map_pmtiles_err(case);
            assert!(
                matches!(mapped, TilerError::BadRequest(ref msg) if msg == &expected_msg),
                "expected BadRequest({expected_msg:?}), got {mapped:?}"
            );
        }
    }

    #[test]
    fn map_codec_err_wraps_into_io_codec_error() {
        let err = map_codec_err(CodecError::Png("bad crc".into()));
        assert!(
            matches!(err, TilerError::Io(IoError::Codec(CodecError::Png(ref m))) if m == "bad crc"),
            "unexpected mapped error: {err:?}"
        );

        let err2 = map_codec_err(CodecError::Deflate("unexpected eof".into()));
        assert!(
            matches!(err2, TilerError::Io(IoError::Codec(CodecError::Deflate(ref m))) if m == "unexpected eof"),
            "unexpected mapped error: {err2:?}"
        );
    }

    #[test]
    fn is_source_changed_unwraps_shared_wrappers_and_rejects_others() {
        let direct = TilerError::Io(IoError::SourceChanged {
            url: "https://example.com/a.pmtiles".into(),
        });
        assert!(is_source_changed(&direct));

        let shared_io = TilerError::Io(IoError::Shared(Arc::new(IoError::SourceChanged {
            url: "https://example.com/b.pmtiles".into(),
        })));
        assert!(is_source_changed(&shared_io));

        let shared_tiler = TilerError::Shared(Arc::new(direct));
        assert!(is_source_changed(&shared_tiler));

        let doubly_shared = TilerError::Shared(Arc::new(TilerError::Shared(Arc::new(shared_io))));
        assert!(is_source_changed(&doubly_shared));

        // Negative cases.
        assert!(!is_source_changed(&TilerError::Io(IoError::Transport(
            "connection reset".into()
        ))));
        assert!(!is_source_changed(&TilerError::Io(IoError::HttpStatus {
            status: 404,
            url: "https://example.com/missing.pmtiles".into(),
        })));
        assert!(!is_source_changed(&TilerError::BadRequest("bad".into())));
        assert!(!is_source_changed(&TilerError::NoContent));
        assert!(!is_source_changed(&TilerError::Shared(Arc::new(
            TilerError::BadRequest("wrapped".into())
        ))));
    }

    #[test]
    fn ensure_supported_archive_header_accepts_all_valid_combinations() {
        let valid_types = [
            TileType::Mvt,
            TileType::Png,
            TileType::Jpeg,
            TileType::Webp,
            TileType::Avif,
        ];
        let valid_compressions = [
            Compression::None,
            Compression::Gzip,
            Compression::Brotli,
            Compression::Zstd,
        ];

        for tile_type in valid_types {
            for internal_compression in valid_compressions {
                for tile_compression in valid_compressions {
                    let mut h = sample_header();
                    h.tile_type = tile_type;
                    h.internal_compression = internal_compression;
                    h.tile_compression = tile_compression;
                    assert!(
                        ensure_supported_archive_header(&h).is_ok(),
                        "expected Ok for ({tile_type:?}, {internal_compression:?}, {tile_compression:?})"
                    );
                }
            }
        }
    }

    #[test]
    fn ensure_supported_archive_header_rejects_unknown_and_other_fields() {
        for bad_type in [TileType::Unknown, TileType::Other(99)] {
            let mut h = sample_header();
            h.tile_type = bad_type;
            let err = ensure_supported_archive_header(&h).unwrap_err();
            assert!(
                matches!(err, TilerError::NotImplemented(ref msg) if msg.contains("tile_type")),
                "expected tile_type NotImplemented for {bad_type:?}, got {err:?}"
            );
        }

        for bad_comp in [Compression::Unknown, Compression::Other(7)] {
            let mut h = sample_header();
            h.internal_compression = bad_comp;
            let err = ensure_supported_archive_header(&h).unwrap_err();
            assert!(
                matches!(err, TilerError::NotImplemented(ref msg) if msg.contains("internal_compression")),
                "expected internal_compression NotImplemented for {bad_comp:?}, got {err:?}"
            );
        }

        for bad_comp in [Compression::Unknown, Compression::Other(8)] {
            let mut h = sample_header();
            h.tile_compression = bad_comp;
            let err = ensure_supported_archive_header(&h).unwrap_err();
            assert!(
                matches!(err, TilerError::NotImplemented(ref msg) if msg.contains("tile_compression")),
                "expected tile_compression NotImplemented for {bad_comp:?}, got {err:?}"
            );
        }

        // Check validation precedence: tile_type checked before internal_compression, then tile_compression.
        let mut h = sample_header();
        h.tile_type = TileType::Unknown;
        h.internal_compression = Compression::Unknown;
        h.tile_compression = Compression::Unknown;
        let err = ensure_supported_archive_header(&h).unwrap_err();
        assert!(matches!(err, TilerError::NotImplemented(ref msg) if msg.contains("tile_type")));
    }

    #[test]
    fn tile_type_image_hint_maps_supported_and_rejects_others() {
        assert_eq!(
            tile_type_image_hint(TileType::Png).unwrap(),
            ImageFormatHint::Png
        );
        assert_eq!(
            tile_type_image_hint(TileType::Jpeg).unwrap(),
            ImageFormatHint::Jpeg
        );
        assert_eq!(
            tile_type_image_hint(TileType::Webp).unwrap(),
            ImageFormatHint::Webp
        );

        let mvt_err = tile_type_image_hint(TileType::Mvt).unwrap_err();
        assert!(
            matches!(mvt_err, TilerError::BadRequest(ref msg) if msg.contains("MVT")),
            "expected BadRequest for MVT, got {mvt_err:?}"
        );

        let avif_err = tile_type_image_hint(TileType::Avif).unwrap_err();
        assert!(
            matches!(avif_err, TilerError::NotImplemented(ref msg) if msg.contains("AVIF")),
            "expected NotImplemented for AVIF, got {avif_err:?}"
        );

        for unsupported in [TileType::Unknown, TileType::Other(42)] {
            let err = tile_type_image_hint(unsupported).unwrap_err();
            assert!(
                matches!(err, TilerError::NotImplemented(ref msg) if msg.contains("unsupported")),
                "expected NotImplemented for {unsupported:?}, got {err:?}"
            );
        }
    }

    #[test]
    fn ext_matches_tile_type_exhaustive() {
        // MVT
        assert!(ext_matches_tile_type("mvt", TileType::Mvt));
        assert!(ext_matches_tile_type("pbf", TileType::Mvt));
        assert!(!ext_matches_tile_type("MVT", TileType::Mvt));
        assert!(!ext_matches_tile_type("png", TileType::Mvt));
        assert!(!ext_matches_tile_type("", TileType::Mvt));

        // PNG
        assert!(ext_matches_tile_type("png", TileType::Png));
        assert!(ext_matches_tile_type("pngraw", TileType::Png));
        assert!(!ext_matches_tile_type("PNG", TileType::Png));
        assert!(!ext_matches_tile_type("jpg", TileType::Png));

        // JPEG
        assert!(ext_matches_tile_type("jpg", TileType::Jpeg));
        assert!(ext_matches_tile_type("jpeg", TileType::Jpeg));
        assert!(!ext_matches_tile_type("jpe", TileType::Jpeg));
        assert!(!ext_matches_tile_type("png", TileType::Jpeg));

        // WebP
        assert!(ext_matches_tile_type("webp", TileType::Webp));
        assert!(!ext_matches_tile_type("png", TileType::Webp));

        // AVIF
        assert!(ext_matches_tile_type("avif", TileType::Avif));
        assert!(!ext_matches_tile_type("webp", TileType::Avif));

        // Unknown & Other never match
        for bad in [TileType::Unknown, TileType::Other(7)] {
            for ext in ["mvt", "pbf", "png", "jpg", "webp", "avif", ""] {
                assert!(!ext_matches_tile_type(ext, bad));
            }
        }
    }

    #[test]
    fn pmtiles_needs_dem_halo_classifies_algorithms() {
        assert!(!pmtiles_needs_dem_halo(None));
        assert!(!pmtiles_needs_dem_halo(Some("")));
        assert!(!pmtiles_needs_dem_halo(Some("not_an_algorithm")));

        // DEM neighborhood / terrain algorithms need a 3x3 halo.
        for alg in [
            "hillshade",
            "multidirectional_hillshade",
            "shaded_relief",
            "slope",
            "aspect",
            "curvature",
            "tri",
            "roughness",
            "tpi",
            "svf",
            "openness",
            "shadows",
        ] {
            assert!(
                pmtiles_needs_dem_halo(Some(alg)),
                "expected DEM halo for '{alg}'"
            );
        }

        // Explicitly excluded DEM encodings & contours do not request a DEM halo.
        for alg in ["terrarium", "terrainrgb", "terrain-rgb", "mapbox", "contours"] {
            assert!(
                !pmtiles_needs_dem_halo(Some(alg)),
                "expected no DEM halo for '{alg}'"
            );
        }

        // Non-DEM algorithms (BandMath, Windowed, Vector) do not request a DEM halo.
        for alg in [
            "cast",
            "ceil",
            "floor",
            "grayscale",
            "normalizedIndex",
            "lee",
            "gamma_map",
            "isobands",
            "polygonize",
        ] {
            assert!(
                !pmtiles_needs_dem_halo(Some(alg)),
                "expected no DEM halo for non-DEM algorithm '{alg}'"
            );
        }
    }

    #[test]
    fn pmtiles_needs_expr_halo_detects_spatial_ops_and_handles_edge_cases() {
        assert!(!pmtiles_needs_expr_halo(None));
        assert!(!pmtiles_needs_expr_halo(Some("")));
        assert!(!pmtiles_needs_expr_halo(Some("   ;  ; ")));

        // Pure point-wise expressions have zero halo.
        assert!(!pmtiles_needs_expr_halo(Some("b1 * 2.0 + 1.0")));
        assert!(!pmtiles_needs_expr_halo(Some("(b1 - b2) / (b1 + b2)")));
        assert!(!pmtiles_needs_expr_halo(Some("b1 * 2; b2 + 1; b3")));

        // Spatial focal / gradient expressions require a halo.
        assert!(pmtiles_needs_expr_halo(Some("focal_max(b1, 2)")));
        assert!(pmtiles_needs_expr_halo(Some("grad(b1)")));
        assert!(pmtiles_needs_expr_halo(Some(
            "b1 * 2; ; focal_min(b1, 1); b2"
        )));

        // Invalid syntax does not panic and returns false unless another part needs a halo.
        assert!(!pmtiles_needs_expr_halo(Some("??? invalid syntax")));
        assert!(pmtiles_needs_expr_halo(Some(
            "??? invalid; focal_max(b1, 1)"
        )));
    }

    #[test]
    fn resolve_pmtiles_tile_size_precedence_and_bounds() {
        // Explicit scale takes precedence over requested_tile_size.
        assert_eq!(
            resolve_pmtiles_tile_size(256, Some(2), true, 128, 1024).unwrap(),
            512
        );
        assert_eq!(
            resolve_pmtiles_tile_size(256, Some(1), false, 0, 1024).unwrap(),
            256
        );
        // Scale 0 or overflowing saturating_mul rejected.
        assert!(matches!(
            resolve_pmtiles_tile_size(256, Some(0), false, 0, 1024),
            Err(TilerError::BadRequest(_))
        ));
        assert!(matches!(
            resolve_pmtiles_tile_size(256, Some(u32::MAX), false, 0, 4096),
            Err(TilerError::BadRequest(_))
        ));

        // Explicit tile_size used when scale_opt is None.
        assert_eq!(
            resolve_pmtiles_tile_size(256, None, true, 512, 1024).unwrap(),
            512
        );
        assert!(matches!(
            resolve_pmtiles_tile_size(256, None, true, 0, 1024),
            Err(TilerError::BadRequest(_))
        ));
        assert!(matches!(
            resolve_pmtiles_tile_size(256, None, true, 1025, 1024),
            Err(TilerError::BadRequest(_))
        ));

        // Falls back to native tile_px when neither scale nor explicit ts is set.
        assert_eq!(
            resolve_pmtiles_tile_size(256, None, false, 9999, 1024).unwrap(),
            256
        );
        assert!(matches!(
            resolve_pmtiles_tile_size(0, None, false, 256, 1024),
            Err(TilerError::BadRequest(_))
        ));

        // Exact lower and upper boundaries.
        assert_eq!(resolve_pmtiles_tile_size(1, None, false, 0, 1).unwrap(), 1);
        assert_eq!(
            resolve_pmtiles_tile_size(256, None, true, 1024, 1024).unwrap(),
            1024
        );
    }

    #[test]
    fn build_pmtiles_coord_plan_identity_halo_scaling_and_clamping() {
        // 1:1 identity mapping over a single 4x4 tile.
        let plan = build_pmtiles_coord_plan::<4>(4, 4, 0.0, 0, 0, 1, 1);
        let CoordPlan::Separable1D {
            u,
            v,
            src_min_col,
            src_max_col,
            src_min_row,
            src_max_row,
            all_in_bounds,
        } = plan
        else {
            panic!("expected Separable1D");
        };
        assert_eq!(*u, [0.0, 1.0, 2.0, 3.0]);
        assert_eq!(*v, [0.0, 1.0, 2.0, 3.0]);
        assert_eq!((src_min_col, src_max_col, src_min_row, src_max_row), (0, 3, 0, 3));
        assert!(all_in_bounds);

        // Center tile inside a 3x3 halo grid with 1px buffer: stays strictly in bounds.
        let halo_plan = build_pmtiles_coord_plan::<6>(4, 4, 1.0, 4, 4, 3, 3);
        let CoordPlan::Separable1D {
            u,
            v,
            src_min_col,
            src_max_col,
            src_min_row,
            src_max_row,
            all_in_bounds,
        } = halo_plan
        else {
            panic!("expected Separable1D");
        };
        assert_eq!(*u, [3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        assert_eq!(*v, [3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        assert_eq!((src_min_col, src_max_col, src_min_row, src_max_row), (3, 8, 3, 8));
        assert!(all_in_bounds);

        // Buffered single tile extends past [0, 3]: clamped to [0, 3] and all_in_bounds = false.
        let oob_plan = build_pmtiles_coord_plan::<6>(4, 4, 1.0, 0, 0, 1, 1);
        let CoordPlan::Separable1D {
            u,
            src_min_col,
            src_max_col,
            all_in_bounds,
            ..
        } = oob_plan
        else {
            panic!("expected Separable1D");
        };
        assert_eq!(u[0], -1.0);
        assert_eq!(u[5], 4.0);
        assert_eq!((src_min_col, src_max_col), (0, 3));
        assert!(!all_in_bounds);

        // 2x upscaling (tile_px=4, tile_size=8 => step=0.5): edge pixel centers fall outside [0, 3].
        let up_plan = build_pmtiles_coord_plan::<8>(4, 8, 0.0, 0, 0, 1, 1);
        let CoordPlan::Separable1D {
            u,
            src_min_col,
            src_max_col,
            all_in_bounds,
            ..
        } = up_plan
        else {
            panic!("expected Separable1D");
        };
        assert!((u[0] - (-0.25)).abs() < 1e-6);
        assert!((u[7] - 3.25).abs() < 1e-6);
        assert_eq!((src_min_col, src_max_col), (0, 3));
        assert!(!all_in_bounds);

        // 2x downscaling (tile_px=8, tile_size=4 => step=2.0) with asymmetric offsets & grid.
        let down_plan = build_pmtiles_coord_plan::<4>(8, 4, 0.0, 2, 5, 2, 3);
        let CoordPlan::Separable1D {
            u,
            v,
            src_min_col,
            src_max_col,
            src_min_row,
            src_max_row,
            all_in_bounds,
        } = down_plan
        else {
            panic!("expected Separable1D");
        };
        assert_eq!(*u, [2.5, 4.5, 6.5, 8.5]);
        assert_eq!(*v, [5.5, 7.5, 9.5, 11.5]);
        assert_eq!((src_min_col, src_max_col), (2, 9));
        assert_eq!((src_min_row, src_max_row), (5, 12));
        assert!(all_in_bounds);

        // Zero tile_size is clamped via tile_size.max(1) and produces finite coordinates.
        let zero_ts = build_pmtiles_coord_plan::<2>(4, 0, 0.0, 0, 0, 2, 2);
        let CoordPlan::Separable1D { u, v, .. } = zero_ts else {
            panic!("expected Separable1D");
        };
        assert!(u.iter().all(|x| x.is_finite()));
        assert!(v.iter().all(|y| y.is_finite()));
    }

    #[test]
    fn apply_expr_to_band_finite_mixed_nodata_and_non_f32_inputs() {
        // 1. All-finite F32 band.
        let prog = ExprProgram::compile("b1 * 2.0 + 10.0").unwrap();
        let band = make_f32_band(2, 2, &[-5.0, 0.0, 3.5, 10.0]);
        let out = apply_expr_to_band(&band, &prog);
        assert_eq!((out.width, out.height), (2, 2));
        let BandData::F32(ref slab) = out.data else {
            panic!("expected BandData::F32");
        };
        assert_eq!(slab.as_slice(), &[0.0, 10.0, 17.0, 30.0]);
        assert!(!out.stats.all_nodata);
        assert!(out.stats.no_nodata);
        assert_eq!(out.stats.min, 0.0);
        assert_eq!(out.stats.max, 30.0);

        // 2. Mixed finite and non-finite inputs (NaN, +inf, -inf -> NaN).
        let mixed = make_f32_band(2, 2, &[f32::NAN, 1.0, f32::INFINITY, f32::NEG_INFINITY]);
        let out_mixed = apply_expr_to_band(&mixed, &prog);
        let BandData::F32(ref slab) = out_mixed.data else {
            panic!("expected BandData::F32");
        };
        assert!(slab.as_slice()[0].is_nan());
        assert_eq!(slab.as_slice()[1], 12.0);
        assert!(slab.as_slice()[2].is_nan());
        assert!(slab.as_slice()[3].is_nan());
        assert!(!out_mixed.stats.all_nodata);
        assert!(!out_mixed.stats.no_nodata);
        assert_eq!(out_mixed.stats.min, 12.0);
        assert_eq!(out_mixed.stats.max, 12.0);

        // 3. All-nodata input -> BlockStats::ALL_NODATA.
        let all_nan = make_f32_band(2, 1, &[f32::NAN, f32::INFINITY]);
        let out_nan = apply_expr_to_band(&all_nan, &prog);
        assert!(out_nan.stats.all_nodata);
        assert!(!out_nan.stats.no_nodata);

        // 4. Expression producing non-finite values from finite inputs (division by zero).
        let div_prog = ExprProgram::compile("1.0 / b1").unwrap();
        let with_zero = make_f32_band(2, 1, &[0.0, 4.0]);
        let out_div = apply_expr_to_band(&with_zero, &div_prog);
        assert!(!out_div.stats.all_nodata);
        assert!(!out_div.stats.no_nodata);
        assert_eq!(out_div.stats.min, 0.25);
        assert_eq!(out_div.stats.max, 0.25);

        let all_zero = make_f32_band(2, 1, &[0.0, 0.0]);
        let out_all_inf = apply_expr_to_band(&all_zero, &div_prog);
        assert!(out_all_inf.stats.all_nodata);
        assert!(!out_all_inf.stats.no_nodata);

        // 5. Non-F32 input (BandData::U8 with nodata) is read via get_f32 into F32 output.
        let u8_band = DecodedBand {
            width: 3,
            height: 1,
            data: BandData::U8 {
                data: Box::new([0, 5, 255]),
                nodata: Some(255),
            },
            stats: BlockStats {
                all_nodata: false,
                no_nodata: false,
                min: 0.0,
                max: 5.0,
            },
        };
        let out_u8 = apply_expr_to_band(&u8_band, &prog);
        let BandData::F32(ref slab) = out_u8.data else {
            panic!("expected BandData::F32");
        };
        assert_eq!(slab.as_slice()[0], 10.0);
        assert_eq!(slab.as_slice()[1], 20.0);
        assert!(slab.as_slice()[2].is_nan());
        assert!(!out_u8.stats.all_nodata);
        assert!(!out_u8.stats.no_nodata);
        assert_eq!(out_u8.stats.min, 10.0);
        assert_eq!(out_u8.stats.max, 20.0);
    }
}
