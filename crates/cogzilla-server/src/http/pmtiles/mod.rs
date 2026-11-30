//! `/pmtiles/*` cloud-native Raster & Terrain PMTiles v3 HTTP router.
//!
//! Archive opening, directory caching, tile decoding, 3×3 neighbor halo assembly, and
//! kernel/GPU rendering live in `cogzilla_tiler::pmtiles`. This module handles HTTP routing,
//! query/header parsing, ETag caching, and response encoding.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_io::IoError;
use cogzilla_kernel::{CustomColormap, OutputFormat, ResampleMode, wrap_raw_f32_as_npy_with_mask};
use cogzilla_pmtiles::{TileType, terrain_encoding_name};
use cogzilla_tiler::TilerError;
use cogzilla_tiler::pmtiles::{
    OpenedPmTiles, PmTilesRenderParams, ext_matches_tile_type, fetch_passthrough_tile_with_retry,
    open_pmtiles, pmtiles_archive_cache, render_pmtiles_decoded, sample_pmtiles_point_elevation,
    tile_type_image_hint,
};
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CACHE_CONTROL, CONTENT_TYPE, ETAG, HeaderValue};
use hyper::{Method, Response, StatusCode};
use serde_json::{Value, json};

use crate::engine::{EngineError, TileEngine};
use crate::stats::{build_map_html, build_wmts_capabilities};
use super::html::append_vary_accept;
use super::query::{ParsedQuery, PmTilesParams};
use super::{
    GEOTIFF_CONTENT_TYPE, apply_point_filters, apply_tilejson_overrides, attach_tile_geo_headers,
    build_band_request, cache_control_header, etag_matches, geotiff_render_format, json_error_resp,
    parse_ext_format, parse_point_coord, parse_u8_like, parse_u32_like, parse_y_scale_ext,
    percent_decode, plain_resp, reproject_wgs84_bounds, wrap_geotiff_fmt,
};

pub(crate) use cogzilla_tiler::pmtiles::{
    append_pmtiles_metrics, clear_pmtiles_cache, pmtiles_stats_json,
};

// ============================================================================
// Semantic Error Mapping
// ============================================================================

fn pmtiles_error_to_response(err: &TilerError) -> super::Resp {
    match err {
        TilerError::NoContent => Response::builder()
            .status(StatusCode::NO_CONTENT)
            .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
            .body(super::RespBody::empty())
            .unwrap(),
        TilerError::BadRequest(msg) => json_error_resp(StatusCode::BAD_REQUEST, msg),
        TilerError::NotFound(msg) => json_error_resp(StatusCode::NOT_FOUND, msg),
        TilerError::NotImplemented(msg) => {
            let mut r = json_error_resp(StatusCode::NOT_IMPLEMENTED, msg);
            append_vary_accept(r.headers_mut());
            r
        }
        TilerError::BadGateway(msg) => json_error_resp(StatusCode::BAD_GATEWAY, msg),
        TilerError::Io(io_e) => super::error_to_http_response(&EngineError::Io(
            clone_io_error_for_engine(io_e),
        )),
        TilerError::Shared(inner) => pmtiles_error_to_response(inner),
        other => json_error_resp(StatusCode::BAD_REQUEST, &other.to_string()),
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
        IoError::Fs(fs_e) if fs_e.kind() == std::io::ErrorKind::NotFound => IoError::Fs(
            std::io::Error::new(std::io::ErrorKind::NotFound, fs_e.to_string()),
        ),
        other => IoError::Fs(std::io::Error::other(other.to_string())),
    }
}

fn engine_err_to_tiler_err(err: EngineError) -> TilerError {
    match err {
        EngineError::NoContent => TilerError::NoContent,
        EngineError::BadRequest(m) => TilerError::BadRequest(m),
        EngineError::NotFound(m) => TilerError::NotFound(m),
        EngineError::NotImplemented(m) => TilerError::NotImplemented(m),
        EngineError::BadGateway(m) => TilerError::BadGateway(m),
        EngineError::Io(e) => TilerError::Io(e),
        EngineError::Shared(inner) => match inner.as_ref() {
            EngineError::NoContent => TilerError::NoContent,
            EngineError::BadRequest(m) => TilerError::BadRequest(m.clone()),
            EngineError::NotFound(m) => TilerError::NotFound(m.clone()),
            EngineError::NotImplemented(m) => TilerError::NotImplemented(m.clone()),
            EngineError::BadGateway(m) => TilerError::BadGateway(m.clone()),
            EngineError::Io(e) => TilerError::Io(clone_io_error_for_engine(e)),
            other => TilerError::BadRequest(other.to_string()),
        },
        other => TilerError::BadRequest(other.to_string()),
    }
}

fn finalize_pmtiles_output(
    raw_bytes: Bytes,
    content_type: &'static str,
    eff_fmt: OutputFormat,
    out_dim: u32,
    bbox_3857: [f64; 4],
    return_mask: bool,
    tiff_options: cogzilla_kernel::geotiff::GeoTiffWriteOptions,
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
        tiff_options,
    )
}

mod routes;
pub(super) use self::routes::handle;
