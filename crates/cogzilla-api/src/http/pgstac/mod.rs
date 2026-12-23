//! titiler-pgstac's `/searches`, `/collections/{id}`, and `/collections/{id}/items/{id}` routes.
#![allow(clippy::result_large_err)]

use std::sync::Arc;

use crate::pgstac_http::query_params::{ParamError, query_value};
use crate::pgstac_http::search_meta::{bbox_polygon, item_name};
use crate::pgstac_http::track_pgstac_wait;
use cogzilla_pgstac::{
    Lookup, MosaicItem, PgStac, PgStacError, SampleGrid, SearchLimits, SearchRecord,
};
use cogzilla_tiler::pgstac_ops::BandAlgorithm;
use hyper::{Method, StatusCode};
use serde_json::{Value, json};

use super::Resp;
use crate::engine::TileEngine;
use crate::http::parsing::parse_bbox4;
use crate::http::responses::fastapi_detail_resp;
use cogzilla_tiler::TilerError;

#[cfg(test)]
use super::paint::Paint;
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
use cogzilla_tiler::ColormapName;
#[cfg(test)]
use cogzilla_tiler::Selected;
#[cfg(test)]
use cogzilla_tiler::pgstac_ops::{AssetSpec, MosaicColormap, PartSize, point_expression};
#[cfg(test)]
use cogzilla_tiler::zonal_grid::{Bins, StatsOptions};
#[cfg(test)]
use hyper::Response;
#[cfg(test)]
use hyper::header::CONTENT_TYPE;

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
    ItemExtent, ItemRoute, check_item_band_math_names, item_drawn_placed, item_fixup,
    item_passes_over, item_passes_over_error, item_placed, item_preview_by_query, item_route,
    prepare_item_assets,
};
pub(super) use self::point::point_asset_math_reads;
pub(super) use self::routes::{handle, openapi_paths};
#[cfg(test)]
pub(super) fn query_pairs(raw_query: &str) -> Vec<(String, String)> {
    crate::http::query::parse_searches_request(raw_query).pairs
}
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
    pub query_pairs: &'a [(String, String)],
    pub if_none_match: Option<&'a str>,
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
            query_pairs: req.query_pairs,
            if_none_match: req.if_none_match,
            only: None,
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
    q.fetch(pg).await
}

impl PixelItemsQuery<'_> {
    async fn fetch(&self, pg: &PgStac) -> Result<Arc<Vec<MosaicItem>>, PgStacError> {
        match self.source {
            MosaicSource::Registered(rec) => {
                track_pgstac_wait(pg.items_for_pixels(
                    self.geometry,
                    &rec.hash,
                    self.limits,
                    self.names,
                    self.grid,
                    self.lookup,
                ))
                .await
            }
            MosaicSource::Ephemeral(rec) => {
                track_pgstac_wait(pg.items_for_search_pixels(
                    self.geometry,
                    rec,
                    self.limits,
                    self.names,
                    self.grid,
                    self.lookup,
                ))
                .await
            }
        }
    }
}

fn json_resp(status: StatusCode, body: &Value) -> Resp {
    crate::http::request_helpers::plain_resp(status, body.to_string(), "application/json")
}
fn detail(status: StatusCode, msg: impl Into<String>) -> Resp {
    crate::http::responses::json_error_resp(status, &msg.into())
}
fn method_not_allowed(takes: Option<Method>) -> Resp {
    crate::http::ogc::method_not_allowed_opt(takes.as_ref().map(Method::as_str))
}
fn no_content() -> Resp {
    crate::http::responses::error_to_http_response(&TilerError::Empty)
}
pub(super) fn bad_request(message: String) -> Resp {
    detail(StatusCode::BAD_REQUEST, message)
}

fn missing_query_param(name: &str) -> Resp {
    fastapi_detail_resp(
        "missing",
        &["query", name],
        "Field required",
        Some(Value::Null),
        None,
    )
}

fn invalid_param(location: &str, name: &str, msg: impl Into<String>) -> Resp {
    fastapi_detail_resp("value_error", &[location, name], &msg.into(), None, None)
}

fn param_error(err: ParamError) -> Resp {
    match err {
        ParamError::Missing(name) => missing_query_param(name),
        ParamError::Invalid { loc, name, msg } => invalid_param(loc, name, msg),
        ParamError::Literal {
            loc,
            name,
            msg,
            input,
            expected,
        } => fastapi_detail_resp(
            "literal_error",
            &[loc, name],
            &msg,
            Some(input.into()),
            expected.map(|exp| json!({ "expected": exp })),
        ),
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
            detail(
                StatusCode::SERVICE_UNAVAILABLE,
                "pgSTAC database is unavailable",
            )
        }
        _ => {
            tracing::warn!(error = %err, "pgSTAC query failed");
            detail(
                StatusCode::INTERNAL_SERVER_ERROR,
                err.server_message().unwrap_or("pgSTAC query failed"),
            )
        }
    }
}

pub(super) use crate::http::responses::error_to_http_response as engine_error;

pub(super) fn source_identity<T: std::hash::Hash>(sources: &T) -> u64 {
    use std::hash::Hasher;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    sources.hash(&mut hasher);
    hasher.finish()
}

trait BandAlgorithmParseExt: Sized {
    fn parse(name: &str, params: Option<&str>) -> Result<Option<Self>, TilerError>;
}
impl BandAlgorithmParseExt for BandAlgorithm {
    fn parse(name: &str, params: Option<&str>) -> Result<Option<Self>, TilerError> {
        Self::parse_with_validator(name, params, |alg, map| {
            crate::http::algorithm_params::check(alg, map).map_err(TilerError::BadRequest)
        })
    }
}

struct CrsMosaicTarget<'a> {
    scenes: &'a [Vec<String>],
    bbox: [f64; 4],
    dst_crs: &'a cogzilla_tiler::CrsModel,
    dst_epsg: u16,
    fixed_dims: Option<(usize, usize)>,
    size: cogzilla_tiler::pgstac_ops::PartSize,
    mask: Option<&'a crate::stats::PolygonMask>,
    custom_lut: Option<&'a cogzilla_tiler::CustomColormapLookup>,
    want_array: bool,
    tiff: bool,
    has_expr: bool,
    format: Option<(cogzilla_tiler::OutputFormat, &'static str)>,
    explicit_jpg: bool,
    tiff_raw_values: bool,
    output_dtype: Option<cogzilla_tiler::SampleType>,
    array_expr: Option<&'a str>,
}

fn build_crs_mosaic_params<'a>(
    pq: &'a crate::http::query::ParsedQuery,
    query: &'a crate::http::pgstac::validation::MosaicQuery,
    target: CrsMosaicTarget<'a>,
) -> cogzilla_tiler::pgstac_ops::CrsMosaicParams<'a> {
    cogzilla_tiler::pgstac_ops::CrsMosaicParams {
        scenes: target.scenes,
        bbox: target.bbox,
        dst_crs: target.dst_crs,
        dst_epsg: target.dst_epsg,
        fixed_dims: target.fixed_dims,
        size: target.size,
        mask: target.mask,
        asset_as_band: query.asset_as_band,
        resampling: query.resampling,
        reproject: query.reproject,
        selection: query.selection,
        quality_expr: query.quality_expr.as_deref(),
        nodata: pq.nodata,
        unscale: pq.unscale,
        colormap_explicit: pq.colormap_explicit,
        custom_lut: target.custom_lut,
        color_formula: pq.color_formula.as_deref(),
        has_rescale: !pq.rescale.is_empty(),
        want_array: target.want_array,
        tiff: target.tiff,
        has_expr: target.has_expr,
        has_algorithm: pq.algorithm.is_some(),
        format: target.format,
        explicit_jpg: target.explicit_jpg,
        jpeg_quality: pq.jpeg_quality,
        return_mask: pq.return_mask,
        geotiff_opts: pq.geotiff_write_options(),
        tiff_raw_values: target.tiff_raw_values,
        style: crate::http::band_request::to_style_inputs(pq),
        output_dtype: target.output_dtype,
        array_rule: crate::http::array_type::ArrayRule::of(pq),
        array_expr: target.array_expr,
    }
}

pub(super) fn placed(resp: Resp, bounds: [f64; 4], epsg: u16) -> Resp {
    placed_as(resp, bounds, epsg, None)
}

pub(super) fn placed_as(
    mut resp: Resp,
    bounds: [f64; 4],
    epsg: u16,
    spelled: Option<&str>,
) -> Resp {
    let crs84 = epsg == 4326 && spelled.is_some_and(|s| s.to_ascii_lowercase().contains("crs84"));
    crate::http::responses::attach_geo_headers_formatted(
        &mut resp,
        bounds,
        Some(epsg),
        crs84,
        true,
    );
    resp
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod tests_mod;
