//! `/pmtiles/*` cloud-native Raster & Terrain PMTiles v3 HTTP router.
//!
//! Archive opening, directory caching, tile decoding, 3×3 neighbor halo assembly, and
//! kernel/GPU rendering live in `cogzilla_tiler::pmtiles`. This module handles HTTP routing,
//! query/header parsing, ETag caching, and response encoding.

use bytes::Bytes;
use cogzilla_kernel::{OutputFormat, wrap_raw_f32_as_npy_with_mask};
use cogzilla_tiler::TilerError;
use hyper::StatusCode;

use super::html::append_vary_accept;
use crate::http::format::{GEOTIFF_CONTENT_TYPE, wrap_geotiff_fmt};

pub(crate) use cogzilla_tiler::pmtiles::{
    append_pmtiles_metrics, clear_pmtiles_cache, pmtiles_stats_json,
};

// ============================================================================
// Semantic Error Mapping
// ============================================================================

fn pmtiles_error_to_response(err: &TilerError) -> super::Resp {
    let mut r = crate::http::responses::error_to_http_response(err);
    if r.status() == StatusCode::NOT_IMPLEMENTED {
        append_vary_accept(r.headers_mut());
    }
    r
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
