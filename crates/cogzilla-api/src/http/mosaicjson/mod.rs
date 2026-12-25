//! Thin `/mosaicjson/*` and `/mosaic/*` HTTP router delegating catalog/scene operations to
//! [`cogzilla_tiler::mosaic::catalog_ops`].

use crate::engine::TileEngine;
use crate::http::analytics;
use crate::http::ogc::method_not_allowed_resp;
use crate::http::parsing::{parse_u8_like, parse_u32_like, parse_y_scale_ext};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{load_mosaicjson, load_mosaicjson_with_hash, read_limited_body};
use crate::http::responses::{error_to_http_response, json_error_resp, to_http_response};
use crate::http::{RequestCtx, Resp};
use cogzilla_tiler::SceneCatalog;
use cogzilla_tiler::TilerError;
use hyper::{Method, Request, StatusCode};
use std::sync::Arc;
mod routes;
mod tiles;

use cogzilla_tiler::CatalogScene;
use cogzilla_tiler::mosaic::catalog_ops::{
    ResolvedMosaic, query_scenes_3857 as tiler_query_3857, query_scenes_wgs84 as tiler_query_wgs84,
    resolve_geoparquet_catalog_cached,
};

use super::mosaic_render::filter_params_from_pq;
use super::responses::{MosaicResponseMeta, finish_mosaic_response};

fn mosaic_query_from_pq(pq: &ParsedQuery) -> cogzilla_tiler::MosaicQuery {
    cogzilla_tiler::MosaicQuery {
        cql2_filter: pq.filter.clone(),
        cql2_filter_lang: pq.filter_lang.clone(),
        datetime: pq.datetime.clone(),
        collections: pq.collections.clone(),
        assets: pq.assets.clone(),
        pixel_selection: pq.pixel_selection,
        quality_expr: pq.quality_expr.clone(),
        scan_limit: pq.scan_limit,
        sort_by_datetime: pq.sort_by_datetime,
        ..cogzilla_tiler::MosaicQuery::default()
    }
}

fn mosaic_reader(
    engine: &TileEngine,
    mosaic: &ResolvedMosaic,
    pq: &ParsedQuery,
) -> cogzilla_tiler::MosaicReader<cogzilla_tiler::CogStore> {
    cogzilla_tiler::MosaicReader::new(
        Arc::clone(&engine.tiler),
        mosaic.as_catalog(),
        mosaic_query_from_pq(pq),
    )
    .with_bounds_wgs84(mosaic.effective_bounds_wgs84())
    .with_zoom_range(mosaic.minzoom(), mosaic.maxzoom())
}

#[derive(Clone)]
enum MosaicEndpoint {
    MosaicJson { url: Option<String> },
    NamedCatalog { name: String },
    StatelessGeoParquet { url: String },
}

impl MosaicEndpoint {
    fn prefix(&self) -> String {
        match self {
            Self::MosaicJson { .. } => "mosaicjson".into(),
            Self::NamedCatalog { name } => format!("mosaic/{name}"),
            Self::StatelessGeoParquet { .. } => "mosaic".into(),
        }
    }
    fn empty_tile_as_200(&self) -> bool {
        !matches!(self, Self::MosaicJson { .. })
    }
    fn wmts_title(&self) -> &str {
        match self {
            Self::MosaicJson { .. } => "MosaicJSON",
            Self::NamedCatalog { name } => name.as_str(),
            Self::StatelessGeoParquet { .. } => "GeoParquet Mosaic",
        }
    }
    /// Resolve the mosaic backend together with its tile-cache source identity suffix so a
    /// concurrent MosaicJSON reload or catalog swap can never pair revision A's scenes with
    /// revision B's cache key (#1631).
    async fn resolve_with_source_id(
        &self,
        engine: &TileEngine,
    ) -> Result<(ResolvedMosaic, String, Option<cogzilla_tiler::SampleType>), TilerError> {
        match self {
            Self::MosaicJson { url } => {
                let u = url
                    .as_deref()
                    .ok_or_else(|| TilerError::BadRequest("missing ?url=".into()))?;
                let (cat, hash) = load_mosaicjson_with_hash(engine, u).await?;
                Ok((
                    ResolvedMosaic::MosaicJson(cat),
                    format!("#mj={hash:016x}"),
                    None,
                ))
            }
            Self::NamedCatalog { name } => {
                let (catalog, output_dtype, reg_gen) = engine
                    .resolve_catalog_with_meta(name)
                    .await?
                    .ok_or_else(|| TilerError::NotFound(format!("mosaic catalog '{name}'")))?;
                let source_id =
                    format!("#cat={name}:r{reg_gen:x}:g{:x}", catalog.cache_generation());
                Ok((ResolvedMosaic::Catalog { catalog }, source_id, output_dtype))
            }
            Self::StatelessGeoParquet { url } => {
                let catalog: Arc<dyn SceneCatalog> = resolve_geoparquet_catalog(
                    engine,
                    url,
                    cogzilla_tiler::GeoparquetOptions::default(),
                )
                .await?;
                let source_id = format!(
                    "#cat={:x}:g{:x}",
                    Arc::as_ptr(&catalog) as *const () as usize,
                    catalog.cache_generation()
                );
                Ok((ResolvedMosaic::Catalog { catalog }, source_id, None))
            }
        }
    }
    async fn resolve(&self, engine: &TileEngine) -> Result<ResolvedMosaic, TilerError> {
        self.resolve_with_source_id(engine).await.map(|(m, _, _)| m)
    }
    async fn resolve_optional(
        &self,
        engine: &TileEngine,
    ) -> Result<Option<ResolvedMosaic>, TilerError> {
        match self {
            Self::MosaicJson { url: None } => Ok(None),
            Self::MosaicJson { url: Some(u) } => Ok(crate::engine::tolerate_asset_failure(
                load_mosaicjson(engine, u).await,
            )?
            .map(ResolvedMosaic::MosaicJson)),
            _ => self.resolve(engine).await.map(Some),
        }
    }
}

async fn query_scenes_wgs84(
    mosaic: &ResolvedMosaic,
    wgs_bbox: [f64; 4],
    pq: &ParsedQuery,
    grid: Option<cogzilla_tiler::SampleGrid>,
) -> Result<(Vec<CatalogScene>, Vec<Vec<String>>), TilerError> {
    tiler_query_wgs84(mosaic, wgs_bbox, &filter_params_from_pq(pq), grid).await
}

async fn query_scenes_3857(
    mosaic: &ResolvedMosaic,
    bbox_3857: [f64; 4],
    pq: &ParsedQuery,
    grid: Option<cogzilla_tiler::SampleGrid>,
) -> Result<(Vec<CatalogScene>, Vec<Vec<String>>), TilerError> {
    tiler_query_3857(mosaic, bbox_3857, &filter_params_from_pq(pq), grid).await
}

/// Add the scenes that a `pixel_selection=count` algorithm's halo reaches beside `bbox`, so that
/// pictures of neighbouring areas meet without a seam. `scenes` found under `bbox` come first,
/// and an area without any stays empty.
async fn add_count_halo_scenes(
    mosaic: &ResolvedMosaic,
    pq: &ParsedQuery,
    scenes: &mut Vec<Vec<String>>,
    bbox: [f64; 4],
    crs: &cogzilla_tiler::CrsModel,
    (width, height): (u32, u32),
) -> Result<(), TilerError> {
    if scenes.is_empty() {
        return Ok(());
    }
    let Some(halo) = super::mosaic_render::count_algorithm(pq)?
        .and_then(|algorithm| algorithm.halo_bbox(bbox, crs, width, height))
    else {
        return Ok(());
    };
    // A halo past the edge of the CRS holds no more scenes.
    let Ok(wgs) = super::geo::bbox_to_wgs84(halo, Some(crs)) else {
        return Ok(());
    };
    // Longitudes may run past 180 degrees: the lookup goes on at the other side.
    let (_, around) = query_scenes_wgs84(mosaic, wgs, pq, None).await?;
    for scene in around {
        if !scenes.contains(&scene) {
            scenes.push(scene);
        }
    }
    Ok(())
}

fn is_temporal_mosaic_route(method: &Method, segs: &[&str]) -> bool {
    let sub: &[&str] = match segs {
        ["mosaicjson", rest @ ..] => rest,
        ["mosaic", "tiles", ..] => &segs[1..],
        ["mosaic", cat_name, rest @ ..] if *cat_name != "register" && *cat_name != "tiles" => rest,
        _ => return false,
    };
    let valid_tile = matches!(sub, ["tiles", _, zs, xs, ys] | ["tiles", zs, xs, ys]
        if parse_u8_like(zs).is_some() && parse_u32_like(xs).is_some() && parse_y_scale_ext(ys).is_some());
    cogzilla_tiler::mosaic::catalog_ops::is_temporal_mosaic_subroute(
        *method == Method::GET,
        *method == Method::POST,
        sub,
        valid_tile,
    )
}

async fn handle_temporal_mosaic<B>(
    ctx: RequestCtx<'_>,
    method: Method,
    segs: &[&str],
    pq: ParsedQuery,
    req: Request<B>,
) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let RequestCtx {
        engine,
        path,
        raw_query,
        if_none_match,
        ..
    } = ctx;
    if let Err(e) = super::mosaic_bitemporal::parse_window_specs(&pq) {
        return to_http_response(engine, Err(e), if_none_match);
    }
    let (cat_res, sub): (Result<Arc<dyn SceneCatalog>, TilerError>, &[&str]) = match segs {
        ["mosaicjson", rest @ ..] => (
            match pq.urls.first() {
                Some(u) => {
                    super::mosaic_bitemporal::resolve_mosaic_catalog_for_url(engine, u, &pq).await
                }
                None => Err(TilerError::BadRequest("missing ?url=".into())),
            },
            rest,
        ),
        ["mosaic", "tiles", ..] => (
            if pq.urls.len() == 1 {
                super::mosaic_bitemporal::resolve_mosaic_catalog_for_url(engine, &pq.urls[0], &pq)
                    .await
            } else {
                Err(TilerError::BadRequest(
                    "temporal mosaic differencing requires a single ?url= catalog".into(),
                ))
            },
            &segs[1..],
        ),
        ["mosaic", cat_name, rest @ ..] => (
            engine.resolve_catalog(cat_name).await.and_then(|opt| {
                opt.ok_or_else(|| {
                    TilerError::NotFound(format!("unknown mosaic catalog '{cat_name}'"))
                })
            }),
            rest,
        ),
        _ => unreachable!(),
    };
    let catalog = match cat_res {
        Ok(c) => c,
        Err(e) => return to_http_response(engine, Err(e), if_none_match),
    };
    if method == Method::GET
        && let Some((tms, zs, xs, ys)) = match sub {
            ["tiles", tms, zs, xs, ys] => Some((*tms, zs, xs, ys)),
            ["tiles", zs, xs, ys] => Some(("WebMercatorQuad", zs, xs, ys)),
            _ => None,
        }
    {
        let (Some(z), Some(x), Some((y, sc, ext))) =
            (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys))
        else {
            return to_http_response(
                engine,
                Err(TilerError::BadRequest("invalid mosaic tile coord".into())),
                if_none_match,
            );
        };
        return super::mosaic_bitemporal::render_temporal_mosaic_tile(
            engine,
            catalog,
            &super::mosaic_bitemporal::TemporalTileReq {
                tms,
                z,
                x,
                y,
                sc,
                ext,
                path,
                raw_query,
                if_none_match,
            },
            &pq,
        )
        .await;
    }
    super::mosaic_bitemporal::handle_catalog_subroute(ctx, catalog, method, sub, pq, req).await
}

pub(super) async fn handle<B>(
    ctx: RequestCtx<'_>,
    method: Method,
    segs: &[&str],
    pq: ParsedQuery,
    req: Request<B>,
) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let RequestCtx {
        engine,
        path,
        raw_query,
        forwarded_prefix,
        if_none_match,
        ..
    } = ctx;
    let engine = Arc::clone(engine);
    if pq.has_percentile_rescale() {
        return error_to_http_response(&TilerError::BadRequest("rescale=auto / percentile rescale is not supported on multi-scene /mosaicjson or /mosaic routes; supply numeric min,max".into()));
    }
    if pq.has_temporal_windows() && is_temporal_mosaic_route(&method, segs) {
        return Box::pin(handle_temporal_mosaic(ctx, method, segs, pq, req)).await;
    }
    if method == Method::POST && path == "/mosaic/register" {
        return routes::handle_register(&engine, forwarded_prefix, req).await;
    }
    if method == Method::DELETE
        && let ["mosaic", cat_name] = segs
        && *cat_name != "register"
        && *cat_name != "tiles"
    {
        return routes::handle_delete(&engine, cat_name, req.headers());
    }
    if method == Method::GET && segs.first() == Some(&"mosaic") && segs.get(1) == Some(&"tiles") {
        return routes::handle_dynamic_mosaic_tiles(
            &engine,
            segs,
            &pq,
            path,
            raw_query,
            if_none_match,
        )
        .await;
    }

    let (endpoint, sub): (MosaicEndpoint, &[&str]) = match segs {
        ["mosaicjson", rest @ ..] => (
            MosaicEndpoint::MosaicJson {
                url: pq.urls.first().cloned(),
            },
            rest,
        ),
        ["mosaic", cat_name, rest @ ..] if *cat_name != "tiles" && *cat_name != "register" => (
            MosaicEndpoint::NamedCatalog {
                name: (*cat_name).to_string(),
            },
            rest,
        ),
        _ => return json_error_resp(StatusCode::NOT_FOUND, path),
    };

    if matches!(sub, ["statistics"]) && matches!(method, Method::GET | Method::POST) {
        return tiles::handle_mosaic_statistics(&engine, &endpoint, &method, pq, req)
            .await
            .unwrap_or_else(|e| error_to_http_response(&e));
    }

    if method == Method::POST {
        let mut meta = MosaicResponseMeta::default();
        let res = match sub {
            ["validate"] => routes::handle_validate(req).await,
            ["points"] => {
                async {
                    let (mosaic, body) = (
                        endpoint.resolve(&engine).await?,
                        read_limited_body(req.into_body()).await?,
                    );
                    analytics::handle_mosaic_catalog_points(
                        &engine,
                        mosaic.as_catalog().as_ref(),
                        &pq,
                        &body,
                    )
                    .await
                }
                .await
            }
            ["profile"] => {
                async {
                    let (mosaic, body) = (
                        endpoint.resolve(&engine).await?,
                        read_limited_body(req.into_body()).await?,
                    );
                    analytics::handle_mosaic_catalog_profile(
                        &engine,
                        mosaic.as_catalog().as_ref(),
                        &pq,
                        raw_query,
                        &body,
                    )
                    .await
                }
                .await
            }
            [f] if *f == "feature" || f.starts_with("feature.") => {
                routes::handle_mosaic_feature(
                    &engine,
                    &endpoint,
                    &pq,
                    &routes::MosaicFeaturePath {
                        dims_ext_opt: None,
                        feat_ext_opt: f.strip_prefix("feature."),
                        last_seg: segs.last().copied(),
                    },
                    req,
                    &mut meta,
                )
                .await
            }
            ["feature", dims_ext] => {
                routes::handle_mosaic_feature(
                    &engine,
                    &endpoint,
                    &pq,
                    &routes::MosaicFeaturePath {
                        dims_ext_opt: Some(dims_ext),
                        feat_ext_opt: None,
                        last_seg: segs.last().copied(),
                    },
                    req,
                    &mut meta,
                )
                .await
            }
            _ => return method_not_allowed_for_sub(&endpoint, sub),
        };
        return finish_mosaic_response(&engine, res, if_none_match, meta);
    }

    if method == Method::GET
        && !matches!(
            sub,
            [
                "validate" | "statistics" | "feature" | "points" | "profile",
                ..
            ]
        )
    {
        if let ["tiles", tms, zs, xs, ys] = sub
            && *ys != "assets"
        {
            return tiles::render_mosaic_endpoint_tile(
                &engine,
                &endpoint,
                &tiles::MosaicTileReq {
                    tms,
                    zs,
                    xs,
                    ys,
                    path,
                    raw_query,
                    last_seg: segs.last().copied(),
                    if_none_match,
                },
                &pq,
            )
            .await;
        }
        if let ["tiles", zs, xs, ys] = sub {
            return tiles::render_mosaic_endpoint_tile(
                &engine,
                &endpoint,
                &tiles::MosaicTileReq {
                    tms: "WebMercatorQuad",
                    zs,
                    xs,
                    ys,
                    path,
                    raw_query,
                    last_seg: segs.last().copied(),
                    if_none_match,
                },
                &pq,
            )
            .await;
        }
        let mut meta = MosaicResponseMeta::default();
        let res =
            routes::handle_mosaic_get(ctx, &endpoint, sub, &pq, segs.last().copied(), &mut meta)
                .await;
        return finish_mosaic_response(&engine, res, if_none_match, meta);
    }
    method_not_allowed_for_sub(&endpoint, sub)
}

fn method_not_allowed_for_sub(endpoint: &MosaicEndpoint, sub: &[&str]) -> Resp {
    method_not_allowed_resp(
        if matches!(sub, ["validate" | "feature" | "points" | "profile", ..]) {
            "POST"
        } else if matches!(sub, ["statistics"]) {
            "GET, POST, HEAD"
        } else if sub.is_empty() && matches!(endpoint, MosaicEndpoint::NamedCatalog { .. }) {
            "GET, HEAD, DELETE"
        } else {
            "GET, HEAD"
        },
    )
}

async fn resolve_geoparquet_catalog(
    engine: &TileEngine,
    url: &str,
    opts: cogzilla_tiler::GeoparquetOptions,
) -> Result<Arc<cogzilla_tiler::GeoparquetCatalog>, TilerError> {
    resolve_geoparquet_catalog_cached(&engine.geoparquet_cache, &engine.store, url, opts).await
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod dtype_tests;

#[cfg(test)]
mod count_algorithm_tests;
#[cfg(test)]
mod sizing_nodata_tests;
