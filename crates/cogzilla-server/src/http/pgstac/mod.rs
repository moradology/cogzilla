//! titiler-pgstac's `/searches` and `/collections/{id}` mosaic routes, on the compatibility path,
//! and the item layer in front of the `/stac` handlers for `/collections/{id}/items/{id}`.
//!
//! The items behind a tile come from pgSTAC's own `geojsonsearch`, called with the
//! arguments titiler-pgstac passes, and are rendered by the existing mosaic engine.
//! Responses follow titiler-pgstac's shapes: JSON `{"detail": ...}` errors, `422` for a
//! missing required parameter, `204` for a tile no item covers.

// A rejected request is returned as the finished HTTP response, built once and moved once.
#![allow(clippy::result_large_err)]

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_catalog::pixel_selection::{Selected, Selection};
use cogzilla_catalog::point_expr::Program;
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode};
use cogzilla_pgstac::item_meta::{
    CHECKED_PARAMS as CHECKED, ProjGrid, applies_algorithm, edge_points, item_applies_algorithm,
    item_proj_grid, item_render_json, item_renders, item_route_methods, item_route_needs_assets,
    openapi_paths_json, readable_assets, urlencode_doseq,
};
use cogzilla_pgstac::query_params::{
    ParamError, entry_selections, error_parameter, extract_posted_geometries, is_known_format,
    own_error, own_size_error, parse_feature_or_fc, parse_point_coords, py_number, py_whole,
    query_value, request_expression,
};
use cogzilla_pgstac::search_meta::{
    bbox_polygon, bounding_box, build_collection_search, encoded_query, info_links,
    is_doc_negotiation_param, item_name, layer_queries, list_item_links, quote_plus,
    register_links, render_wmts_xml, search_json, tile_limits, unknown_asset_message,
};
use cogzilla_pgstac::{
    Lookup, MosaicItem, PgStac, PgStacError, SampleGrid, SearchField, SearchLimits, SearchOrder,
    SearchRecord,
};
use cogzilla_proj::mercator::lonlat_deg_to_mercator;
use cogzilla_proj::{CrsModel, TileCoord, mercator_to_lonlat_deg, tile_bounds_3857};
use cogzilla_raster::SampleType;
use cogzilla_tiler::pgstac_ops::{
    AssetSpec, BandAlgorithm, CrsMosaicCallbacks, CrsMosaicParams, Look, MAX_BANDS_PER_ITEM,
    MAX_PART_SIDE, MosaicColormap, PartSize, PlanesTile, StatsPlanesParams,
    WebMercatorTileCallbacks, WebMercatorTileParams, Window, apply_point_asset_math, as_geotiff,
    compute_feature_stats_planes, part_dims, point_expression, polygons_of_collection,
    posted_geojson_3857_to_4326, python_float, render_crs_bbox_mosaic,
    render_web_mercator_mosaic_tile, sample_mosaic_points, warped_resolution,
    warped_resolution_crs,
};
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Method, Request, Response, StatusCode};
use serde_json::{Value, json};

use super::array_type::ArrayRule;
use super::paint::Paint;
use super::query::{looks_like_rfc3339_datetime as looks_like_datetime, parse_bool};
use super::zonal::{self, Bins, StatsOptions};
use super::{
    ParsedQuery, RescaleSpec, Resp, apply_unscale_cogs, build_band_request, build_tile_request,
    parse_bbox4, parse_ext_format, parse_y_scale_ext, percent_decode, read_limited_body,
    to_http_response_cached,
};
use crate::engine::{BandRequest, EngineError, TileEngine};
use crate::stac::{StacItem, stac_item_from_json};
use crate::stats::{PolygonMask, build_map_html, encode_rgba_output_colour};

mod bitemporal;
pub mod catalog_adapter;
mod collections;
mod items;
mod part;
mod point;
mod routes;
mod search;
mod stats;
mod tile;
mod validation;

pub use catalog_adapter::PgStacCatalog;

use self::collections::*;
use self::items::*;
use self::part::*;
use self::point::*;
use self::routes::*;
use self::search::*;
use self::stats::*;
use self::tile::{render_non_mercator_tms_tile, tile};
use self::validation::*;

// Re-exports for `crate::http` (`http.rs`).
pub(super) use self::items::{
    ItemExtent, ItemRoute, check_item_band_math_names, item_asset_options, item_drawn_placed,
    item_fixup, item_passes_over, item_passes_over_error, item_placed, item_preview_by_query,
    item_route, item_tile_auto_format,
};
pub(super) use cogzilla_pgstac::item_meta::{asset_math_asked, item_preview_route};
pub(super) use self::point::point_asset_math_reads;
pub(super) use self::routes::{handle, openapi_paths};
pub(super) use self::validation::{plain_numbers, query_pairs};

/// Most scenes one tile may read. titiler-pgstac's default `items_limit` is 100.
const MAX_SCENES_PER_TILE: usize = 256;
/// The engine composites one to three co-registered assets per scene.
const MAX_ASSETS_PER_SCENE: usize = 3;
/// The most assets of one item a tile or statistics will read, each on its own grid.
const MAX_ASSETS_PER_ITEM: usize = 16;

/// The parts of the request the routes need.
pub(super) struct Ctx<'a> {
    pub engine: &'a Arc<TileEngine>,
    /// `scheme://host[/prefix]`, for links in responses.
    pub host: &'a str,
    pub forwarded_prefix: &'a str,
    pub path: &'a str,
    pub raw_query: &'a str,
    pub if_none_match: Option<&'a str>,
    /// The one item a picture is made of, when the request is for an item and not a
    /// search: the search's routes then draw that item and look nothing up.
    pub only: Option<&'a Arc<Vec<MosaicItem>>>,
}

impl<'a> Ctx<'a> {
    pub(super) fn from_request(req: super::RequestCtx<'a>) -> Self {
        Self {
            engine: req.engine,
            host: req.host,
            forwarded_prefix: req.forwarded_prefix,
            path: req.path,
            raw_query: req.raw_query,
            if_none_match: req.if_none_match,
            only: None,
        }
    }
}

/// The items a picture over `geometry` is made of: the request's own item, or what the
/// search finds there.
#[allow(clippy::too_many_arguments)]
async fn pixel_items(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    geometry: &Value,
    hash: &str,
    limits: SearchLimits,
    names: &[String],
    grid: Option<SampleGrid>,
    lookup: Lookup,
) -> Result<Arc<Vec<MosaicItem>>, cogzilla_pgstac::PgStacError> {
    let catalog = match ctx.only {
        Some(only) => PgStacCatalog::from_items(Arc::clone(only)),
        None => match ctx.engine.pgstac() {
            Some(pg_arc) => PgStacCatalog::new(Arc::clone(pg_arc), hash, limits, lookup)
                .with_geometry_wgs84(geometry.clone())
                .with_assets_hint(names.to_vec()),
            None => return pg.items_for_pixels(geometry, hash, limits, names, grid, lookup).await,
        },
    };
    catalog.query_items_pg([0.0; 4], names, grid).await
}

fn json_resp(status: StatusCode, body: &Value) -> Resp {
    super::plain_resp(status, body.to_string(), "application/json")
}

fn detail(status: StatusCode, msg: impl Into<String>) -> Resp {
    super::json_error_resp(status, &msg.into())
}

/// FastAPI's body for a required query parameter that is absent.
fn missing_query_param(name: &str) -> Resp {
    json_resp(
        StatusCode::UNPROCESSABLE_ENTITY,
        &json!({ "detail": [{ "type": "missing", "loc": ["query", name], "msg": "Field required", "input": null }] }),
    )
}

fn invalid_param(location: &str, name: &str, msg: impl Into<String>) -> Resp {
    json_resp(
        StatusCode::UNPROCESSABLE_ENTITY,
        &json!({ "detail": [{ "type": "value_error", "loc": [location, name], "msg": msg.into() }] }),
    )
}

fn param_error(err: ParamError) -> Resp {
    match err {
        ParamError::Invalid { loc, name, msg } => invalid_param(loc, name, msg),
        ParamError::BadRequest(msg) => detail(StatusCode::BAD_REQUEST, msg),
        ParamError::NotFound => detail(StatusCode::NOT_FOUND, "Not Found"),
    }
}

/// A 405 that says which method the route does take.
fn method_not_allowed(takes: Option<Method>) -> Resp {
    super::method_not_allowed_opt(takes.as_ref().map(Method::as_str))
}

fn no_content() -> Resp {
    super::error_to_http_response(&EngineError::NoContent)
}

fn db_error(err: &PgStacError) -> Resp {
    match err {
        PgStacError::ReadOnly => detail(StatusCode::BAD_REQUEST, err.to_string()),
        PgStacError::Unavailable(_) | PgStacError::Config(_) => {
            tracing::warn!(error = %err, "pgSTAC database unavailable");
            detail(StatusCode::SERVICE_UNAVAILABLE, "pgSTAC database is unavailable")
        }
        // What Postgres raised describes the request (a bad filter, an unknown search).
        // Anything else stays in the log.
        _ => match err.server_message() {
            Some(msg) => {
                tracing::warn!(error = %err, "pgSTAC query failed");
                detail(StatusCode::INTERNAL_SERVER_ERROR, msg)
            }
            None => {
                tracing::warn!(error = %err, "pgSTAC query failed");
                detail(StatusCode::INTERNAL_SERVER_ERROR, "pgSTAC query failed")
            }
        },
    }
}

/// A `400` in titiler-pgstac's error shape.
pub(super) fn bad_request(message: String) -> Resp {
    detail(StatusCode::BAD_REQUEST, message)
}

/// The shared answer to an engine's error, but for a method a route does not take: an
/// item's routes are each for one method, and say so as Starlette does.
pub(super) fn engine_error(err: &EngineError) -> Resp {
    match err {
        EngineError::Shared(inner) => engine_error(inner),
        EngineError::MethodNotAllowed(allow) => {
            method_not_allowed(Some(if allow.contains("GET") { Method::GET } else { Method::POST }))
        }
        other => super::error_to_http_response(other),
    }
}
/// What a cached tile was made from, for its cache key: the hrefs read, in order.
pub(super) fn source_identity<T: std::hash::Hash>(sources: &T) -> u64 {
    use std::hash::Hasher;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    sources.hash(&mut hasher);
    hasher.finish()
}

/// Extension adding TiTiler pydantic parameter validation onto [`BandAlgorithm`].
trait BandAlgorithmParseExt: Sized {
    fn parse(name: &str, params: Option<&str>) -> Result<Option<Self>, String>;
}

impl BandAlgorithmParseExt for BandAlgorithm {
    fn parse(name: &str, params: Option<&str>) -> Result<Option<Self>, String> {
        Self::parse_with_validator(name, params, crate::http::algorithm_params::check)
    }
}

/// A picture's answer with `Content-Bbox` and `Content-Crs` headers, as TiTiler writes them.
pub(super) fn placed(resp: Resp, bounds: [f64; 4], epsg: u16) -> Resp {
    placed_as(resp, bounds, epsg, None)
}

/// [`placed`], with the system named as the request spelled it.
pub(super) fn placed_as(mut resp: Resp, bounds: [f64; 4], epsg: u16, spelled: Option<&str>) -> Resp {
    if resp.status() == StatusCode::OK {
        let bbox = bounds.map(python_float).join(",");
        let crs84 = epsg == 4326 && spelled.is_some_and(|s| s.to_ascii_lowercase().contains("crs84"));
        let crs = if crs84 {
            "<http://www.opengis.net/def/crs/OGC/0/CRS84>".to_string()
        } else {
            format!("<http://www.opengis.net/def/crs/EPSG/0/{epsg}>")
        };
        if let (Ok(bbox), Ok(crs)) = (HeaderValue::from_str(&bbox), HeaderValue::from_str(&crs)) {
            resp.headers_mut().insert("content-bbox", bbox);
            resp.headers_mut().insert("content-crs", crs);
        }
    }
    resp
}

/// A shape's rings, lines and points in the pixels of a grid over `bounds`.
pub(super) fn rings_on_grid(
    mask: &PolygonMask,
    bounds: [f64; 4],
    (width, height): (usize, usize),
    mercator: bool,
) -> zonal::GridShape {
    let (dx, dy) = ((bounds[2] - bounds[0]) / width as f64, (bounds[3] - bounds[1]) / height as f64);
    let on_grid = |&(lon, lat): &(f64, f64)| {
        let (across, up) = if mercator { lonlat_deg_to_mercator(lon, lat) } else { (lon, lat) };
        ((across - bounds[0]) / dx, (bounds[3] - up) / dy)
    };
    zonal::GridShape {
        polygons: mask.polygons.iter().map(|p| p.iter().map(|r| r.iter().map(on_grid).collect()).collect()).collect(),
        lines: mask.lines.iter().map(|l| l.iter().map(on_grid).collect()).collect(),
        points: mask.points.iter().map(on_grid).collect(),
    }
}

/// Burn a WGS84 [`PolygonMask`] onto a grid, returning per-pixel hit counts (`scale = 1`).
pub(super) fn burn_polygon_counts(
    mask: &PolygonMask,
    bounds: [f64; 4],
    out: (usize, usize),
    mercator: bool,
) -> Result<Vec<u32>, String> {
    let shape = rings_on_grid(mask, bounds, out, mercator);
    zonal::shape_cover_counts(&shape, out.0, out.1, 1)
}

/// Burn a WGS84 [`PolygonMask`] onto a grid using GDAL's all-touched rule.
pub(super) fn burn_polygon_mask(
    mask: &PolygonMask,
    bounds: [f64; 4],
    out: (usize, usize),
    mercator: bool,
) -> Result<Vec<bool>, String> {
    Ok(burn_polygon_counts(mask, bounds, out, mercator)?.into_iter().map(|n| n > 0).collect())
}

/// Resolve the NumPy/PNG-16 output sample type for a [`PlanesTile`] using the shared [`ArrayRule`].
pub(super) fn resolve_planes_kind(job: &PlanesTile) -> impl Fn(SampleType, bool) -> SampleType + '_ {
    move |widest, math| {
        let math_of = || {
            job.expression
                .iter()
                .chain(job.assets.iter().filter_map(|a| a.expression.as_ref()))
        };
        ArrayRule::Selection {
            unscale: job.window.unscale(),
            selection: job.selection,
            index: job.index,
        }
        .kind_with_exprs(&[widest], math.then(math_of))
        .unwrap_or(widest)
    }
}


#[cfg(test)]
mod tests;
