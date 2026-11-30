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


mod cache;
mod io;
mod routes;
mod render;
mod general;
use self::cache::*;
use self::io::*;
use self::routes::*;
use self::render::*;
use self::general::*;
pub(crate) use self::cache::clear_pmtiles_cache;
pub(super) use self::routes::handle;
