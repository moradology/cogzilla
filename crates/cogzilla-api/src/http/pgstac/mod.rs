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
            engine: req.engine, host: req.host, forwarded_prefix: req.forwarded_prefix,
            path: req.path, raw_query: req.raw_query, query_pairs: req.query_pairs,
            if_none_match: req.if_none_match, only: None,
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

#[cfg(test)]
mod tests_mod {
    use super::*;
    use cogzilla_tiler::deps::kernel::ResampleMode;
    use cogzilla_tiler::deps::kernel::pixel_selection::Selection;
    use cogzilla_tiler::pgstac_ops::Window;
    use http_body_util::BodyExt;

    async fn read_body_json(resp: Resp) -> (StatusCode, hyper::HeaderMap, Value) {
        let status = resp.status();
        let headers = resp.headers().clone();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let val = if bytes.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&bytes).unwrap()
        };
        (status, headers, val)
    }

    fn sample_search_record(hash: &str) -> SearchRecord {
        SearchRecord {
            hash: hash.to_string(),
            search: json!({ "collections": ["sentinel-2-l2a"] }),
            where_clause: None,
            orderby: None,
            lastused: None,
            usecount: Some(1),
            metadata: json!({ "type": "mosaic" }),
        }
    }

    #[test]
    fn per_window_scene_cap_handles_zero_and_clamps_to_at_least_one() {
        assert_eq!(per_window_scene_cap(256, 0), 256);
        assert_eq!(per_window_scene_cap(256, 1), 256);
        assert_eq!(per_window_scene_cap(256, 4), 64);
        assert_eq!(per_window_scene_cap(16, 4), 4);
        assert_eq!(per_window_scene_cap(2, 10), 1);
        assert_eq!(per_window_scene_cap(0, 0), 1);
        assert_eq!(per_window_scene_cap(0, 3), 1);
    }

    #[test]
    fn mosaic_source_record_returns_underlying_reference_for_both_variants() {
        let rec = sample_search_record("abc123");
        let reg = MosaicSource::Registered(&rec);
        let eph = MosaicSource::Ephemeral(&rec);
        assert!(std::ptr::eq(reg.record(), &rec));
        assert!(std::ptr::eq(eph.record(), &rec));
        assert_eq!(reg.record().hash, "abc123");
        assert_eq!(eph.record().hash, "abc123");
    }

    #[tokio::test]
    async fn param_error_maps_every_variant_to_expected_status_and_shape() {
        // Missing -> 422 Pydantic missing error
        let (st, _, doc) = read_body_json(param_error(ParamError::Missing("assets"))).await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(
            doc,
            json!({ "detail": [{ "type": "missing", "loc": ["query", "assets"], "msg": "Field required", "input": null }] })
        );

        // Invalid -> 422 Pydantic value_error
        let (st, _, doc) = read_body_json(param_error(ParamError::Invalid {
            loc: "path",
            name: "z",
            msg: "must be non-negative".into(),
        }))
        .await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(
            doc,
            json!({ "detail": [{ "type": "value_error", "loc": ["path", "z"], "msg": "must be non-negative" }] })
        );

        // Literal with expected -> includes ctx.expected
        let (st, _, doc) = read_body_json(param_error(ParamError::Literal {
            loc: "query",
            name: "pixel_selection",
            msg: "Input should be 'first' or 'highest'".into(),
            input: "bogus".into(),
            expected: Some("'first' or 'highest'"),
        }))
        .await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(doc["detail"][0]["type"], json!("literal_error"));
        assert_eq!(doc["detail"][0]["ctx"]["expected"], json!("'first' or 'highest'"));

        // Literal without expected -> omits ctx
        let (st, _, doc) = read_body_json(param_error(ParamError::Literal {
            loc: "query",
            name: "format",
            msg: "bad format".into(),
            input: "bmp".into(),
            expected: None,
        }))
        .await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
        assert!(doc["detail"][0].get("ctx").is_none());

        // BadRequest -> 400
        let (st, _, doc) = read_body_json(param_error(ParamError::BadRequest("bad bbox".into()))).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(doc["detail"], json!("bad bbox"));

        // Forbidden -> 403
        let (st, _, doc) = read_body_json(param_error(ParamError::Forbidden("local href denied".into()))).await;
        assert_eq!(st, StatusCode::FORBIDDEN);
        assert_eq!(doc["detail"], json!("local href denied"));

        // NotFound -> 404 default message
        let (st, _, doc) = read_body_json(param_error(ParamError::NotFound)).await;
        assert_eq!(st, StatusCode::NOT_FOUND);
        assert_eq!(doc["detail"], json!("Not Found"));

        // NotFoundMsg -> 404 custom message
        let (st, _, doc) = read_body_json(param_error(ParamError::NotFoundMsg("search missing".into()))).await;
        assert_eq!(st, StatusCode::NOT_FOUND);
        assert_eq!(doc["detail"], json!("search missing"));
    }

    #[tokio::test]
    async fn db_error_maps_readonly_unavailable_config_and_fallback_variants() {
        let (st, _, doc) = read_body_json(db_error(&PgStacError::ReadOnly)).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert!(doc["detail"].as_str().unwrap().contains("read-only"));

        // Unavailable and Config must both return 503 with the sanitized message (no internal leakage).
        for err in [
            PgStacError::Unavailable("connection refused to secret-host:5432".into()),
            PgStacError::Config("bad dsn postgresql://u:pw@host/db".into()),
        ] {
            let (st, _, doc) = read_body_json(db_error(&err)).await;
            assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(doc["detail"], json!("pgSTAC database is unavailable"));
        }

        // Other variants fall back to 500 with generic message when server_message() is None.
        let (st, _, doc) = read_body_json(db_error(&PgStacError::Shape("bad row".into()))).await;
        assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(doc["detail"], json!("pgSTAC query failed"));
    }

    #[tokio::test]
    async fn engine_error_and_response_helpers() {
        // MethodNotAllowed with GET -> 405 Allow: GET
        let (st, hdrs, _) = read_body_json(engine_error(&EngineError::MethodNotAllowed("GET, HEAD"))).await;
        assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(hdrs.get("allow").and_then(|v| v.to_str().ok()), Some("GET"));

        // MethodNotAllowed with POST -> 405 Allow: POST
        let (st, hdrs, _) = read_body_json(engine_error(&EngineError::MethodNotAllowed("POST"))).await;
        assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(hdrs.get("allow").and_then(|v| v.to_str().ok()), Some("POST"));

        // EngineError::Shared unwraps recursively
        let shared = EngineError::Shared(Arc::new(EngineError::MethodNotAllowed("GET")));
        let (st, hdrs, _) = read_body_json(engine_error(&shared)).await;
        assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(hdrs.get("allow").and_then(|v| v.to_str().ok()), Some("GET"));

        // no_content -> 204
        assert_eq!(no_content().status(), StatusCode::NO_CONTENT);

        // bad_request -> 400 with JSON detail
        let (st, _, doc) = read_body_json(bad_request("invalid tile".into())).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(doc["detail"], json!("invalid tile"));

        // method_not_allowed(None) -> 405 without Allow header
        let resp = method_not_allowed(None);
        assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert!(resp.headers().get("allow").is_none());
    }

    #[test]
    fn placed_and_placed_as_set_ogc_bbox_and_crs_headers_only_on_200_ok() {
        let ok_resp = || {
            Response::builder()
                .status(StatusCode::OK)
                .body(super::super::RespBody::empty())
                .unwrap()
        };

        // Default EPSG URI on 200 OK
        let resp = placed(ok_resp(), [-180.0, -85.0, 180.0, 85.0], 3857);
        assert_eq!(
            resp.headers().get("content-bbox").and_then(|v| v.to_str().ok()),
            Some("-180.0,-85.0,180.0,85.0"),
        );
        assert_eq!(
            resp.headers().get("content-crs").and_then(|v| v.to_str().ok()),
            Some("<http://www.opengis.net/def/crs/EPSG/0/3857>"),
        );

        // EPSG:4326 with CRS84 spelling -> OGC CRS84 URI (case-insensitive)
        let resp = placed_as(ok_resp(), [0.0, 10.0, 20.0, 30.0], 4326, Some("OGC:CRS84"));
        assert_eq!(
            resp.headers().get("content-crs").and_then(|v| v.to_str().ok()),
            Some("<http://www.opengis.net/def/crs/OGC/0/CRS84>"),
        );

        // Non-4326 EPSG ignores CRS84 spelling and keeps EPSG URI
        let resp = placed_as(ok_resp(), [0.0, 10.0, 20.0, 30.0], 3857, Some("OGC:CRS84"));
        assert_eq!(
            resp.headers().get("content-crs").and_then(|v| v.to_str().ok()),
            Some("<http://www.opengis.net/def/crs/EPSG/0/3857>"),
        );

        // Non-200 responses must not receive content-bbox or content-crs headers
        let not_found = Response::builder()
            .status(StatusCode::NOT_FOUND)
            .body(super::super::RespBody::empty())
            .unwrap();
        let resp = placed(not_found, [0.0, 0.0, 1.0, 1.0], 4326);
        assert!(resp.headers().get("content-bbox").is_none());
        assert!(resp.headers().get("content-crs").is_none());
    }

    #[test]
    fn source_identity_is_deterministic_and_distinguishes_inputs() {
        let a1 = source_identity(&("collection-a", 1u32));
        let a2 = source_identity(&("collection-a", 1u32));
        let b = source_identity(&("collection-b", 1u32));
        assert_eq!(a1, a2);
        assert_ne!(a1, b);
    }

    #[test]
    fn resolve_planes_kind_respects_math_expressions_and_unscale() {
        let make_job = |expr: Option<&str>, unscale: bool| PlanesTile {
            assets: vec![AssetSpec {
                name: "red".into(),
                indexes: None,
                expression: None,
            }],
            as_band: false,
            expression: expr.map(str::to_string),
            selection: Selection::First,
            quality_expr: None,
            resampling: ResampleMode::Nearest,
            reproject: ResampleMode::Nearest,
            window: Window::Part {
                bbox: [0.0, 0.0, 1.0, 1.0],
                mercator: false,
                width: 8,
                height: 8,
                size: PartSize::Exact(8, 8),
                mask: None,
                burn_mask: |_, _, _, _| Ok(Vec::new()),
                unscale,
            },
            nodata: None,
            array: false,
            pool: false,
            index: false,
        };

        // Without math or unscale, preserves widest integer sample type.
        let plain = make_job(None, false);
        assert_eq!(resolve_planes_kind(&plain)(SampleType::Uint16, false), SampleType::Uint16);

        // With unscale, promotes integer to Float32.
        let unscaled = make_job(None, true);
        assert_eq!(resolve_planes_kind(&unscaled)(SampleType::Uint16, false), SampleType::Float32);

        // With division expression and math=true, promotes to float.
        let with_expr = make_job(Some("b1/2"), false);
        let kind_with_math = resolve_planes_kind(&with_expr)(SampleType::Uint8, true);
        assert_eq!(kind_with_math, SampleType::Float64);
        // When math=false, expression is ignored and widest is kept.
        assert_eq!(resolve_planes_kind(&with_expr)(SampleType::Uint8, false), SampleType::Uint8);
    }

    #[test]
    fn band_algorithm_parse_ext_validates_params() {
        // Unknown algorithm returns Ok(None).
        assert!(BandAlgorithm::parse("definitely_not_a_real_alg", None).unwrap().is_none());

        // Known algorithm with valid params parses cleanly.
        let parsed = BandAlgorithm::parse("hillshade", Some(r#"{"azimuth": 315}"#)).unwrap();
        assert!(parsed.is_some());

        // Known algorithm with malformed/invalid params fails with BadRequest.
        let err = BandAlgorithm::parse("hillshade", Some(r#"{"azimuth": "not_a_number"}"#)).unwrap_err();
        assert!(matches!(err, EngineError::BadRequest(_)));
    }
}
