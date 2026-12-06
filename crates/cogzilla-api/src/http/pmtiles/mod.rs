//! `/pmtiles/*` cloud-native Raster & Terrain PMTiles v3 HTTP router.
//!
//! Archive opening, directory caching, tile decoding, 3×3 neighbor halo assembly, and
//! kernel/GPU rendering live in `cogzilla_tiler::pmtiles`. This module handles HTTP routing,
//! query/header parsing, ETag caching, and response encoding.

use bytes::Bytes;
use cogzilla_tiler::deps::kernel::{OutputFormat, wrap_raw_f32_as_npy_with_mask};
use cogzilla_tiler::TilerError;
use hyper::StatusCode;

use super::html::append_vary_accept;
use crate::http::array_resolve::{finalize_image_output, geotiff_stage_options};
use crate::http::format::GEOTIFF_CONTENT_TYPE;
use crate::http::query::ParsedQuery;

pub(crate) use cogzilla_tiler::pmtiles::pmtiles_stats_json;

// ============================================================================
// Semantic Error Mapping
// ============================================================================

fn pmtiles_error_to_response(err: &TilerError) -> super::Resp {
    let mut r = match err {
        TilerError::Shared(inner) => return pmtiles_error_to_response(inner),
        TilerError::RequestTimeout(msg) => {
            crate::http::responses::json_error_resp(StatusCode::GATEWAY_TIMEOUT, msg)
        }
        _ => crate::http::responses::error_to_http_response(err),
    };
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
    pq: &ParsedQuery,
) -> Bytes {
    if content_type != GEOTIFF_CONTENT_TYPE
        && matches!(eff_fmt, OutputFormat::Npy)
        && !raw_bytes.starts_with(b"\x93NUMPY")
    {
        let n_px = (out_dim as usize).saturating_mul(out_dim as usize).max(1);
        let bands = (raw_bytes.len() / (n_px * 4)).max(1);
        return wrap_raw_f32_as_npy_with_mask(raw_bytes, bands, out_dim, out_dim, pq.return_mask);
    }
    finalize_image_output(
        raw_bytes,
        content_type,
        eff_fmt,
        false,
        out_dim,
        out_dim,
        bbox_3857,
        3857,
        pq.jpeg_quality,
        pq.return_mask,
        geotiff_stage_options(pq, eff_fmt, content_type, false),
    )
    .0
}

mod routes;
pub(super) use self::routes::handle;

#[cfg(test)]
mod tests;
