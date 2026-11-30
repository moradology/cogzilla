//! titiler-pgstac's `/searches`, `/collections/{id}`, and `/collections/{id}/items/{id}` routes.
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
    own_error, own_size_error, parse_feature_or_fc, parse_point_coords, py_whole, query_value,
};
use cogzilla_pgstac::search_meta::{
    bbox_polygon, build_collection_search, item_name, layer_queries, register_links, tile_limits,
};
use cogzilla_pgstac::{Lookup, MosaicItem, PgStac, PgStacError, SampleGrid, SearchLimits, SearchRecord};
use cogzilla_proj::mercator::lonlat_deg_to_mercator;
use cogzilla_proj::{CrsModel, TileCoord, mercator_to_lonlat_deg, tile_bounds_3857};
use cogzilla_raster::SampleType;
use cogzilla_tiler::pgstac_ops::{
    AssetSpec, BandAlgorithm, CrsMosaicCallbacks, CrsMosaicParams, Look, MAX_BANDS_PER_ITEM,
    MAX_PART_SIDE, MosaicColormap, PartSize, PlanesTile, StatsPlanesParams,
    WebMercatorTileCallbacks, WebMercatorTileParams, Window, apply_point_asset_math, as_geotiff,
    burn_polygon_counts, burn_polygon_mask, compute_band_statistics_from_planes,
    compute_feature_stats_planes, compute_part_planes_dims, coords_in_degrees,
    grid_extent_wgs84_mercator, open_first_scene_cogs, parse_pixel_selection_with_quality,
    parse_tms_tile_addr, planes_read_all_exprs, point_expression, polygons_of_collection,
    posted_geojson_3857_to_4326, python_float, render_crs_bbox_mosaic, render_item_tile_auto_rgba,
    render_web_mercator_mosaic_tile, resolve_item_bbox_placed, resolve_part_bboxes, rings_on_grid,
    sample_mosaic_points, tile_polygon_wgs84, tms_tile_limits, tms_tile_polygon_wgs84,
    tms_tilejson_extent, validate_renderer_assets, wants_planes_mosaic,
};
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Method, Request, Response, StatusCode};
use serde_json::{Value, json};

use super::array_type::ArrayRule;
use super::paint::Paint;
use super::query::{looks_like_rfc3339_datetime as looks_like_datetime, parse_bool};
#[allow(unused_imports)]
use super::zonal::{Bins, GridShape, StatsOptions, band_statistics, shape_cover_counts};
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

use self::{collections::*, part::*, point::*, routes::*, search::*, stats::*, validation::*};
#[cfg(test)]
use self::items::*;
use self::tile::{render_non_mercator_tms_tile, tile};

pub(super) use self::items::{
    ItemExtent, ItemRoute, check_item_band_math_names, item_asset_options, item_drawn_placed,
    item_fixup, item_passes_over, item_passes_over_error, item_placed, item_preview_by_query,
    item_route, item_tile_auto_format,
};
pub(super) use self::point::point_asset_math_reads;
pub(super) use self::routes::{handle, openapi_paths};
pub(super) use self::validation::{plain_numbers, query_pairs};
pub(super) use cogzilla_pgstac::item_meta::{asset_math_asked, item_preview_route};

const MAX_SCENES_PER_TILE: usize = 256;
const MAX_ASSETS_PER_SCENE: usize = 3;
const MAX_ASSETS_PER_ITEM: usize = 16;

pub(super) struct Ctx<'a> {
    pub engine: &'a Arc<TileEngine>,
    pub host: &'a str,
    pub forwarded_prefix: &'a str,
    pub path: &'a str,
    pub raw_query: &'a str,
    pub if_none_match: Option<&'a str>,
    pub only: Option<&'a Arc<Vec<MosaicItem>>>,
}

impl<'a> Ctx<'a> {
    pub(super) fn from_request(req: super::RequestCtx<'a>) -> Self {
        Self {
            engine: req.engine, host: req.host, forwarded_prefix: req.forwarded_prefix,
            path: req.path, raw_query: req.raw_query, if_none_match: req.if_none_match, only: None,
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn pixel_items(
    ctx: &Ctx<'_>, pg: &PgStac, geometry: &Value, hash: &str, limits: SearchLimits,
    names: &[String], grid: Option<SampleGrid>, lookup: Lookup,
) -> Result<Arc<Vec<MosaicItem>>, PgStacError> {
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
fn detail(status: StatusCode, msg: impl Into<String>) -> Resp { super::json_error_resp(status, &msg.into()) }
fn method_not_allowed(takes: Option<Method>) -> Resp { super::method_not_allowed_opt(takes.as_ref().map(Method::as_str)) }
fn no_content() -> Resp { super::error_to_http_response(&EngineError::NoContent) }
pub(super) fn bad_request(message: String) -> Resp { detail(StatusCode::BAD_REQUEST, message) }

fn missing_query_param(name: &str) -> Resp {
    json_resp(StatusCode::UNPROCESSABLE_ENTITY, &json!({ "detail": [{ "type": "missing", "loc": ["query", name], "msg": "Field required", "input": null }] }))
}

fn invalid_param(location: &str, name: &str, msg: impl Into<String>) -> Resp {
    json_resp(StatusCode::UNPROCESSABLE_ENTITY, &json!({ "detail": [{ "type": "value_error", "loc": [location, name], "msg": msg.into() }] }))
}

fn param_error(err: ParamError) -> Resp {
    match err {
        ParamError::Missing(name) => missing_query_param(name),
        ParamError::Invalid { loc, name, msg } => invalid_param(loc, name, msg),
        ParamError::Literal { loc, name, msg, input, expected } => {
            let mut entry = json!({ "type": "literal_error", "loc": [loc, name], "msg": msg, "input": input });
            if let Some(exp) = expected { entry["ctx"] = json!({ "expected": exp }); }
            json_resp(StatusCode::UNPROCESSABLE_ENTITY, &json!({ "detail": [entry] }))
        }
        ParamError::BadRequest(msg) => detail(StatusCode::BAD_REQUEST, msg),
        ParamError::NotFound => detail(StatusCode::NOT_FOUND, "Not Found"),
        ParamError::NotFoundMsg(msg) => detail(StatusCode::NOT_FOUND, msg),
    }
}

fn db_error(err: &PgStacError) -> Resp {
    match err {
        PgStacError::ReadOnly => detail(StatusCode::BAD_REQUEST, err.to_string()),
        PgStacError::Unavailable(_) | PgStacError::Config(_) => {
            tracing::warn!(error = %err, "pgSTAC database unavailable");
            detail(StatusCode::SERVICE_UNAVAILABLE, "pgSTAC database is unavailable")
        }
        _ => {
            tracing::warn!(error = %err, "pgSTAC query failed");
            detail(StatusCode::INTERNAL_SERVER_ERROR, err.server_message().unwrap_or("pgSTAC query failed"))
        }
    }
}

pub(super) fn engine_error(err: &EngineError) -> Resp {
    match err {
        EngineError::Shared(inner) => engine_error(inner),
        EngineError::MethodNotAllowed(allow) => {
            method_not_allowed(Some(if allow.contains("GET") { Method::GET } else { Method::POST }))
        }
        other => super::error_to_http_response(other),
    }
}

pub(super) fn source_identity<T: std::hash::Hash>(sources: &T) -> u64 {
    use std::hash::Hasher;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    sources.hash(&mut hasher);
    hasher.finish()
}

trait BandAlgorithmParseExt: Sized {
    fn parse(name: &str, params: Option<&str>) -> Result<Option<Self>, String>;
}
impl BandAlgorithmParseExt for BandAlgorithm {
    fn parse(name: &str, params: Option<&str>) -> Result<Option<Self>, String> {
        Self::parse_with_validator(name, params, crate::http::algorithm_params::check)
    }
}

pub(super) fn placed(resp: Resp, bounds: [f64; 4], epsg: u16) -> Resp { placed_as(resp, bounds, epsg, None) }

pub(super) fn placed_as(mut resp: Resp, bounds: [f64; 4], epsg: u16, spelled: Option<&str>) -> Resp {
    if resp.status() == StatusCode::OK {
        let bbox = bounds.map(python_float).join(",");
        let crs84 = epsg == 4326 && spelled.is_some_and(|s| s.to_ascii_lowercase().contains("crs84"));
        let crs = if crs84 { "<http://www.opengis.net/def/crs/OGC/0/CRS84>".into() } else { format!("<http://www.opengis.net/def/crs/EPSG/0/{epsg}>") };
        if let (Ok(bbox), Ok(crs)) = (HeaderValue::from_str(&bbox), HeaderValue::from_str(&crs)) {
            resp.headers_mut().insert("content-bbox", bbox);
            resp.headers_mut().insert("content-crs", crs);
        }
    }
    resp
}

pub(super) fn resolve_planes_kind(job: &PlanesTile) -> impl Fn(SampleType, bool) -> SampleType + '_ {
    move |widest, math| {
        let math_of = || job.expression.iter().chain(job.assets.iter().filter_map(|a| a.expression.as_ref()));
        ArrayRule::Selection { unscale: job.window.unscale(), selection: job.selection, index: job.index }
            .kind_with_exprs(&[widest], math.then(math_of))
            .unwrap_or(widest)
    }
}

#[cfg(test)]
mod tests;
