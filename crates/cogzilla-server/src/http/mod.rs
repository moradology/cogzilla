use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormap, ExprProgram, OutputFormat,
    ResampleMode, SpectralExpr,
};
#[cfg(test)]
use cogzilla_kernel::DemAlgorithm;
use cogzilla_proj::mercator::lonlat_deg_to_mercator;
use cogzilla_proj::{TileCoord, mercator_to_lonlat_deg, tile_bounds_3857};
use http_body_util::{BodyExt, Full};
use hyper::header::{
    ACCESS_CONTROL_ALLOW_ORIGIN, CACHE_CONTROL, CONTENT_TYPE, ETAG, HeaderName, HeaderValue,
    IF_NONE_MATCH,
};
use hyper::{Method, Request, Response, StatusCode};

pub(crate) mod algorithm_math;
mod analytics;
mod cog;
mod contours;
pub mod dataset;
mod algorithm_params;
#[cfg(feature = "pgstac")]
mod pgstac;
pub(crate) mod array_type;
#[cfg(test)]
mod asset_query_pins;
mod metrics;

/// Short 7-character git commit SHA baked into container builds (`COGZILLA_GIT_SHA`), when set.
fn build_git_sha() -> Option<String> {
    let raw = std::env::var("COGZILLA_GIT_SHA").ok()?;
    let trimmed = raw.trim();
    if trimmed.len() >= 7 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(trimmed[..7].to_ascii_lowercase())
    } else {
        None
    }
}
mod mosaic_bitemporal;
mod mosaicjson;
mod paint;
mod pmtiles;
mod html;
pub(crate) mod geo;
pub(crate) mod query;
mod server;
mod stac;
mod statistics;
mod wms;
pub(crate) mod zarr;
#[cfg(feature = "pgstac")]
mod zonal;

use query::{ParsedQuery, RescaleSpec, parse_bool_encoded as parse_bool_param};
#[cfg(test)]
use query::parse_query;

/// Streaming response body wrapper holding an optional AIMD admission permit until completion.
pub struct StreamBody {
    stream: std::pin::Pin<
        Box<dyn futures_util::Stream<Item = Result<Bytes, std::io::Error>> + Send>,
    >,
    permit: Option<crate::aimd::OwnedAimdPermit>,
    ignore_rtt: bool,
}

impl StreamBody {
    pub(super) fn new<S>(stream: S) -> Self
    where
        S: futures_util::Stream<Item = Result<Bytes, std::io::Error>> + Send + 'static,
    {
        Self {
            stream: Box::pin(stream),
            permit: None,
            ignore_rtt: false,
        }
    }

    pub(super) fn with_ignore_rtt(mut self) -> Self {
        self.ignore_rtt = true;
        self
    }

    pub(super) fn attach_permit(&mut self, permit: crate::aimd::OwnedAimdPermit) {
        self.permit = Some(permit);
    }
}

/// Unified HTTP response body supporting buffered payloads (`Full`) and chunked streaming (`Stream`).
pub enum RespBody {
    Full(Full<Bytes>),
    Stream(StreamBody),
}

impl std::fmt::Debug for RespBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Full(full) => f.debug_tuple("RespBody::Full").field(full).finish(),
            Self::Stream(_) => f.write_str("RespBody::Stream(..)"),
        }
    }
}

impl RespBody {
    pub(super) fn empty() -> Self {
        Self::Full(Full::new(Bytes::new()))
    }

    pub(super) fn is_full(&self) -> bool {
        matches!(self, Self::Full(_))
    }
}

impl From<Full<Bytes>> for RespBody {
    fn from(full: Full<Bytes>) -> Self {
        Self::Full(full)
    }
}

impl hyper::body::Body for RespBody {
    type Data = Bytes;
    type Error = std::io::Error;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<hyper::body::Frame<Bytes>, std::io::Error>>> {
        use std::task::Poll;
        match &mut *self {
            Self::Full(full) => match std::pin::Pin::new(full).poll_frame(cx) {
                Poll::Ready(Some(Ok(f))) => Poll::Ready(Some(Ok(f))),
                Poll::Ready(Some(Err(inf))) => match inf {},
                Poll::Ready(None) => Poll::Ready(None),
                Poll::Pending => Poll::Pending,
            },
            Self::Stream(sb) => match sb.stream.as_mut().poll_next(cx) {
                Poll::Ready(Some(Ok(chunk))) => {
                    Poll::Ready(Some(Ok(hyper::body::Frame::data(chunk))))
                }
                Poll::Ready(Some(Err(err))) => {
                    if let Some(mut p) = sb.permit.take() {
                        p.ignore_rtt();
                    }
                    Poll::Ready(Some(Err(err)))
                }
                Poll::Ready(None) => {
                    let _ = sb.permit.take();
                    Poll::Ready(None)
                }
                Poll::Pending => Poll::Pending,
            },
        }
    }

    fn is_end_stream(&self) -> bool {
        match self {
            Self::Full(full) => full.is_end_stream(),
            Self::Stream(_) => false,
        }
    }

    fn size_hint(&self) -> hyper::body::SizeHint {
        match self {
            Self::Full(full) => full.size_hint(),
            Self::Stream(_) => hyper::body::SizeHint::default(),
        }
    }
}

/// Shared HTTP response type returned by every route-family handler.
pub(super) type Resp = Response<RespBody>;

/// Request context shared by all route-family handlers (`/cog`, `/stac`,
/// `/mosaicjson`/`/mosaic`, `/zarr`, `/searches`/`/collections`).
#[derive(Clone, Copy)]
pub(super) struct RequestCtx<'a> {
    pub(super) engine: &'a Arc<TileEngine>,
    pub(super) path: &'a str,
    pub(super) raw_query: &'a str,
    pub(super) host: &'a str,
    pub(super) forwarded_prefix: &'a str,
    pub(super) if_none_match: Option<&'a str>,
}

pub use self::server::{serve, serve_listener, serve_listener_with_shutdown};
pub(crate) use self::geo::parse_coord_crs_with_epsg;
use self::geo::{
    bbox_to_wgs84, cog_native_epsg_and_bounds, coord_to_lonlat,
    dataset_native_crs_and_bounds_with_ortho, native_bbox_dims_in_crs, native_bbox_dims_in_crs_f64,
    normalize_render_bbox, reproject_wgs84_bounds, tile_intersects_cog_with_ortho,
    wgs84_bboxes_intersect,
};
#[cfg(test)]
use self::geo::cog_standard_epsg;
use self::wms::handle_cog_wms;
#[cfg(test)]
use self::wms::{build_wms_capabilities, parse_wms_format};

use cogzilla_catalog::catalog::{MosaicJsonCatalog, SceneCatalog, load_catalog_json_str};
use crate::engine::{BandRequest, EngineError, TileEngine, TileRequest};
use self::paint::Paint;
use cogzilla_catalog::pixel_selection::{Fold, Selected, Selection};
use cogzilla_tiler::mosaic::FoldGpuExt as _;
use crate::stac::{
    StacItem, StacSource, get_colormap_image, get_colormap_json, get_tms_json,
    list_colormaps_json, list_tms_json,
};
use cogzilla_kernel::geotiff::{
    GeoTiffWriteOptions, encode_geotiff_f32_with_options, encode_geotiff_rgba_with_options,
};
use cogzilla_tiler::stac::multi_asset::render_multi_asset_bbox_with_ortho;
use cogzilla_tiler::band_stats::compute_f32_band_stats_with_context;
use cogzilla_tiler::bbox::{
    render_crs_bbox, render_crs_bbox_with_ortho, render_mercator_bbox,
    render_mercator_bbox_with_ortho, render_native_preview, render_native_preview_stats,
    render_wgs84_bbox_stats_with_ortho, render_wgs84_bbox_with_ortho,
};
use cogzilla_tiler::metadata::{
    build_cog_info_geojson_with_ortho, build_cog_info_with_ortho, build_cog_validate,
    build_tilejson_with_ortho,
};
use cogzilla_tiler::statistics::{
    compute_statistics_with_options, compute_statistics_with_options_and_ortho,
};
use crate::stats::{
    PolygonMask, StatsOptions, build_map_html, build_wmts_capabilities,
    build_wmts_capabilities_multi, compute_f32_band_stats, encode_auto_image, encode_rgba_output,
    get_algorithm_json, list_algorithms_json, query_point, query_point_with_ortho,
};


mod parsing;
mod format;
mod array_resolve;
mod band_request;
mod ogc;
mod mosaic_render;
mod stac_helpers;
mod mosaic_composite;
mod request_helpers;
mod router;
mod dispatch;
mod responses;
use self::parsing::*;
use self::format::*;
use self::array_resolve::*;
use self::band_request::*;
use self::ogc::*;
use self::mosaic_render::*;
use self::stac_helpers::*;
use self::mosaic_composite::*;
use self::request_helpers::*;
use self::dispatch::*;
pub use self::router::{handle_bytes_request, handle_request};
#[cfg(test)]
use self::router::*;
pub(crate) use self::responses::HttpErrorClass;
use self::responses::*;
pub(crate) use self::parsing::query_key;
pub(crate) use self::format::target_grid_cog;
pub(crate) use self::band_request::{algorithm_over_expression, default_rescale_for_dtype};

#[cfg(test)]
mod tests;
