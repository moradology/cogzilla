//! titiler-pgstac's `/searches`, `/collections/{id}`, and `/collections/{id}/items/{id}` routes.
#![allow(clippy::result_large_err)]

use std::sync::Arc;

use crate::pgstac_http::query_params::{ParamError, query_value};
use crate::pgstac_http::search_meta::{bbox_polygon, item_name};
use cogzilla_pgstac::{Lookup, MosaicItem, PgStac, PgStacError, SampleGrid, SearchLimits, SearchRecord};
use cogzilla_tiler::deps::raster::SampleType;
use cogzilla_tiler::pgstac_ops::{BandAlgorithm, PlanesTile, python_float};
use hyper::header::HeaderValue;
use hyper::{Method, StatusCode};
use serde_json::{Value, json};

use super::Resp;
use super::array_type::ArrayRule;
use crate::engine::{EngineError, TileEngine};
use crate::http::parsing::parse_bbox4;

#[cfg(test)]
use cogzilla_tiler::deps::kernel::ColormapName;
#[cfg(test)]
use cogzilla_tiler::deps::kernel::pixel_selection::Selected;
#[cfg(test)]
use crate::pgstac_http::item_meta::{
    ProjGrid, item_proj_grid, item_render_json, item_renders, item_route_needs_assets,
    readable_assets, urlencode_doseq,
};
#[cfg(test)]
use crate::pgstac_http::query_params::{error_parameter, own_error, own_size_error};
#[cfg(test)]
use crate::pgstac_http::search_meta::{layer_queries, tile_limits};
#[cfg(test)]
use cogzilla_tiler::pgstac_ops::{AssetSpec, MosaicColormap, PartSize, as_geotiff, point_expression};
#[cfg(test)]
use hyper::header::CONTENT_TYPE;
#[cfg(test)]
use hyper::Response;
#[cfg(test)]
use super::paint::Paint;
#[cfg(test)]
use cogzilla_tiler::zonal_grid::{Bins, StatsOptions};

mod bitemporal;
mod collections;
mod items;
mod part;
mod point;
mod routes;
mod search;
mod stats;
mod tile;
mod validation;

pub(super) use self::items::{
    ItemExtent, ItemRoute, check_item_band_math_names, item_asset_options, item_drawn_placed,
    item_fixup, item_passes_over, item_passes_over_error, item_placed, item_preview_by_query,
    item_route,
};
pub(super) use self::point::point_asset_math_reads;
pub(super) use self::routes::{handle, openapi_paths};
pub(super) use self::validation::{plain_numbers, query_pairs};
pub(super) use crate::pgstac_http::item_meta::{asset_math_asked, item_preview_route};

const MAX_SCENES_PER_TILE: usize = 256;
const MAX_SCENES_PER_POINT: usize = 16;
const MAX_ASSETS_PER_SCENE: usize = 3;
const MAX_ASSETS_PER_ITEM: usize = 16;

/// Divide a total scene budget evenly across `window_count` temporal windows so multi-window
/// requests cannot multiply the scene cap by 4×.
pub(super) fn per_window_scene_cap(total_budget: usize, window_count: usize) -> usize {
    (total_budget / window_count.max(1)).max(1)
}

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

/// Whether a mosaic route's [`SearchRecord`] is persisted in `pgstac.searches` (`/searches/{id}`)
/// or compiled read-only in memory (`/collections/{id}`).
#[derive(Debug, Clone, Copy)]
pub(super) enum MosaicSource<'a> {
    Registered(&'a SearchRecord),
    Ephemeral(&'a SearchRecord),
}

impl<'a> MosaicSource<'a> {
    pub(super) fn record(self) -> &'a SearchRecord {
        match self {
            Self::Registered(rec) | Self::Ephemeral(rec) => rec,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PixelItemsQuery<'a> {
    pub(super) geometry: &'a Value,
    pub(super) source: MosaicSource<'a>,
    pub(super) limits: SearchLimits,
    pub(super) names: &'a [String],
    pub(super) grid: Option<SampleGrid>,
    pub(super) lookup: Lookup,
}

async fn pixel_items(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    q: &PixelItemsQuery<'_>,
) -> Result<Arc<Vec<MosaicItem>>, PgStacError> {
    if let Some(only) = ctx.only {
        return Ok(Arc::clone(only));
    }
    match q.source {
        MosaicSource::Registered(rec) => {
            pg.items_for_pixels(q.geometry, &rec.hash, q.limits, q.names, q.grid, q.lookup).await
        }
        MosaicSource::Ephemeral(rec) => {
            pg.items_for_search_pixels(q.geometry, rec, q.limits, q.names, q.grid, q.lookup).await
        }
    }
}

pub(super) async fn geometry_items(
    pg: &PgStac,
    source: MosaicSource<'_>,
    geometry: &Value,
    limits: SearchLimits,
) -> Result<Arc<Vec<MosaicItem>>, PgStacError> {
    match source {
        MosaicSource::Registered(rec) => pg.items_for_geometry(geometry, &rec.hash, limits).await,
        MosaicSource::Ephemeral(rec) => pg.items_for_search_geometry(geometry, rec, limits).await,
    }
}

fn json_resp(status: StatusCode, body: &Value) -> Resp {
    crate::http::request_helpers::plain_resp(status, body.to_string(), "application/json")
}
fn detail(status: StatusCode, msg: impl Into<String>) -> Resp { crate::http::responses::json_error_resp(status, &msg.into()) }
fn method_not_allowed(takes: Option<Method>) -> Resp { crate::http::ogc::method_not_allowed_opt(takes.as_ref().map(Method::as_str)) }
fn no_content() -> Resp { crate::http::responses::error_to_http_response(&EngineError::NoContent) }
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
        ParamError::Forbidden(msg) => detail(StatusCode::FORBIDDEN, msg),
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
        other => crate::http::responses::error_to_http_response(other),
    }
}

pub(super) fn source_identity<T: std::hash::Hash>(sources: &T) -> u64 {
    use std::hash::Hasher;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    sources.hash(&mut hasher);
    hasher.finish()
}

trait BandAlgorithmParseExt: Sized {
    fn parse(name: &str, params: Option<&str>) -> Result<Option<Self>, EngineError>;
}
impl BandAlgorithmParseExt for BandAlgorithm {
    fn parse(name: &str, params: Option<&str>) -> Result<Option<Self>, EngineError> {
        Self::parse_with_validator(name, params, |alg, map| {
            crate::http::algorithm_params::check(alg, map).map_err(EngineError::BadRequest)
        })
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
