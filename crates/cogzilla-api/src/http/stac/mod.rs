//! Thin `/stac/*` route family dispatcher, modularized into `metadata`, `render`, `point`, `stats`, and `tiles`.

use crate::http::array_resolve::{ArrayAsked, array_asked, attach_x_assets};
use crate::http::parsing::{parse_tile_path, parse_wxh_ext};
#[cfg(feature = "pgstac")]
use crate::http::pgstac;
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::read_limited_body;
#[cfg(feature = "pgstac")]
use crate::http::responses::pgstac_cacheable;
use crate::http::responses::{attach_geo_headers, error_to_http_response, to_http_response};
use crate::http::{RequestCtx, Resp};
use crate::http::{analytics, contours};
use crate::stac::{StacItem, StacSource};
use bytes::Bytes;
use cogzilla_tiler::TilerError;
pub(super) use cogzilla_tiler::stac::server_helpers::StacRouteMode;
use hyper::{Method, Request};
use std::sync::Arc;
pub(in crate::http) mod helpers;
mod metadata;
mod point;
mod render;
mod stats;
mod stats_input;
mod stats_post;
mod tiles;

use cogzilla_tiler::stac::route_ops::resolve_stac_header_assets;

pub(super) struct StacContext<'a> {
    pub(super) route_mode: StacRouteMode<'a>,
    pub(super) pgstac_item: Option<Arc<StacItem>>,
    #[cfg(feature = "pgstac")]
    pub(super) pgstac_item_extent: Option<pgstac::ItemExtent>,
}

pub(super) async fn handle<B>(
    ctx: RequestCtx<'_>,
    method: Method,
    sub: &[&str],
    mut pq: ParsedQuery,
    stac: StacContext<'_>,
    req: Request<B>,
) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    #[cfg(feature = "pgstac")]
    let RequestCtx {
        engine,
        path,
        raw_query,
        query_pairs,
        host,
        forwarded_prefix,
        if_none_match,
    } = ctx;
    #[cfg(not(feature = "pgstac"))]
    let RequestCtx {
        engine,
        path,
        raw_query,
        host,
        forwarded_prefix,
        if_none_match,
    } = ctx;
    let engine = Arc::clone(engine);
    let StacContext {
        route_mode,
        pgstac_item,
        #[cfg(feature = "pgstac")]
        pgstac_item_extent,
    } = stac;
    let mut stac_source = match pgstac_item.clone() {
        Some(item) => StacSource::Item(item),
        None => match StacSource::from_urls(pq.urls.clone()) {
            Ok(src) => src,
            Err(e) => return error_to_http_response(&e),
        },
    };

    // Safe raster coordinate/grid preflight ahead of STAC document loading (#3402),
    // preserving missing-URL 400 precedence when `url=` was omitted.
    if method == Method::GET
        && !matches!(&stac_source, StacSource::Urls(urls) if urls.is_empty())
        && matches!(sub, ["tiles", _, _, _, _] | ["tiles", _, _, _])
    {
        let (tms, zs, xs, ys) = match sub {
            ["tiles", tms, zs, xs, ys] => (*tms, *zs, *xs, *ys),
            ["tiles", zs, xs, ys] => ("WebMercatorQuad", *zs, *xs, *ys),
            _ => unreachable!(),
        };
        let parsed_xyz = parse_tile_path(zs, xs, ys);
        let is_vector = parsed_xyz
            .and_then(|(_, _, _, _, ext)| ext)
            .and_then(cogzilla_tiler::vector::VectorTileFormat::from_ext)
            .is_some();
        if !is_vector {
            let Some((z, x, y, sc, ext)) = parsed_xyz else {
                let err = TilerError::BadRequest("invalid z/x/y tile coord".into());
                #[cfg(feature = "pgstac")]
                if route_mode.is_pgstac_item() {
                    return pgstac::engine_error(&err);
                }
                return error_to_http_response(&err);
            };
            if let Err(err) = crate::http::ogc::prevalidate_tile_grid_for_tms(
                &pq,
                cogzilla_tiler::TileCoord::new(z, x, y),
                sc,
                ext,
                tms,
            ) {
                #[cfg(feature = "pgstac")]
                if route_mode.is_pgstac_item() {
                    return pgstac::engine_error(&err);
                }
                return error_to_http_response(&err);
            }
        }
    }

    // Multi-epoch requests bind names separately in each epoch's planner.
    if !stac_source.is_multi_epoch() && pq.asset_entries.iter().any(|e| e.band_names.is_some()) {
        let item = match stac_source.load(&engine).await {
            Ok(item) => item,
            Err(e) => return error_to_http_response(&e),
        };
        if let Err(e) = helpers::bind_stac_band_names(&mut pq, &item) {
            return error_to_http_response(&e);
        }
        stac_source = StacSource::Item(item);
    }
    #[cfg(feature = "pgstac")]
    let point_inputs = if route_mode.is_pgstac_item()
        && matches!(sub, ["point", _])
        && pgstac::asset_math_asked(query_pairs)
    {
        match pgstac::point_asset_math_reads(&mut pq, query_pairs) {
            Ok(inputs) => inputs,
            Err(resp) => return resp,
        }
    } else {
        Vec::new()
    };
    #[cfg(not(feature = "pgstac"))]
    let point_inputs = Vec::new();
    let stac_array = array_asked(&pq, sub.last());
    let stac_has_typed_retype = matches!(stac_array, Some(ArrayAsked::Typed(..)));

    if method == Method::GET && matches!(sub, ["tiles", _, _, _, _] | ["tiles", _, _, _]) {
        let (tms, zs, xs, ys) = match sub {
            ["tiles", tms, zs, xs, ys] => (*tms, *zs, *xs, *ys),
            ["tiles", zs, xs, ys] => ("WebMercatorQuad", *zs, *xs, *ys),
            _ => unreachable!(),
        };
        return tiles::handle_tile(
            &engine,
            stac_source,
            pq,
            &tiles::StacTileReq {
                route_mode,
                sub,
                tms,
                zs,
                xs,
                ys,
                path,
                raw_query,
                if_none_match,
                stac_has_typed_retype,
            },
            stac_array,
        )
        .await;
    }

    #[cfg(feature = "pgstac")]
    let stac_x_assets = pq.assets.clone();
    let (stac_urls_hdr, stac_item_hdr) = (pq.urls.clone(), pgstac_item.clone());
    let stac_specs = crate::stac::asset_specs(&pq.asset_entries);
    let (stac_req_assets, stac_req_bidx_by_name, stac_req_bidx, stac_req_expr) = (
        pq.assets.clone(),
        pq.asset_bidx_by_name.clone(),
        pq.bidx.clone(),
        pq.expr_raw.clone(),
    );

    let attach_resolved_stac_assets = |resp: &mut super::Resp| {
        if resp.status().is_success()
            && let Some(names) = resolve_stac_header_assets(
                &engine.stac_cache,
                stac_item_hdr.as_ref(),
                &stac_urls_hdr,
                &stac_req_assets,
                &stac_specs,
                &stac_req_bidx_by_name,
                &stac_req_bidx,
                stac_req_expr.as_deref(),
            )
        {
            attach_x_assets(resp, &names);
        }
    };

    if (method == Method::POST && sub == ["statistics"])
        || (method == Method::GET && sub == ["statistics"] && pq.zones_url.is_some())
    {
        let mut resp =
            stats_post::handle_post_statistics(&engine, &method, stac_source, route_mode, pq, req)
                .await
                .unwrap_or_else(|e| error_to_http_response(&e));
        attach_resolved_stac_assets(&mut resp);
        return resp;
    }

    let mut geo_meta: Option<([f64; 4], Option<u16>, bool)> = None;
    let mut resolved_assets: Option<Vec<String>> = None;
    let res: Result<(Bytes, &'static str), TilerError> = match (method.clone(), sub) {
        (Method::GET, ["assets"]) => metadata::handle_assets(&engine, &stac_source).await,
        (Method::GET, ["bounds"]) => metadata::handle_bounds(&engine, &stac_source, &pq).await,
        (Method::GET, ["info"]) => metadata::handle_info(&engine, &stac_source, &pq, false).await,
        (Method::GET, ["info.geojson"]) => {
            metadata::handle_info(&engine, &stac_source, &pq, true).await
        }
        (Method::GET, ["asset_statistics"]) => {
            stats::handle_asset_statistics(&engine, &stac_source, &pq).await
        }
        (Method::GET, ["statistics"]) => {
            stats::handle_get_statistics(&engine, stac_source, route_mode, pq).await
        }
        (Method::GET, ["tiles"]) => {
            metadata::handle_tiles_list(
                &engine,
                &stac_source,
                &pq,
                host,
                forwarded_prefix,
                raw_query,
            )
            .await
        }
        (Method::GET, ["tiles", tms]) => {
            metadata::handle_tileset(
                &engine,
                &stac_source,
                &pq,
                host,
                forwarded_prefix,
                tms,
                raw_query,
            )
            .await
        }
        (Method::GET, [_, "tilejson.json"]) | (Method::GET, ["tilejson.json"]) => {
            metadata::handle_tilejson(
                &engine,
                &stac_source,
                &pq,
                host,
                route_mode.as_prefix(),
                if sub.len() == 2 {
                    sub[0]
                } else {
                    "WebMercatorQuad"
                },
                raw_query,
            )
            .await
        }
        (Method::GET, ["viewer"]) if route_mode.is_pgstac_item() => {
            Err(TilerError::NotFound("Not Found".into()))
        }
        (Method::GET, [_, "map.html"])
        | (Method::GET, ["map.html"])
        | (Method::GET, ["viewer"]) => {
            let tms = if sub.len() == 2 {
                sub[0]
            } else {
                "WebMercatorQuad"
            };
            crate::http::ogc::map_viewer(forwarded_prefix, route_mode.as_prefix(), tms, raw_query)
        }
        (Method::GET, ["renders"]) => {
            metadata::handle_renders(&engine, stac_source, host, forwarded_prefix, None).await
        }
        (Method::GET, ["renders", render_id]) => {
            metadata::handle_renders(
                &engine,
                stac_source,
                host,
                forwarded_prefix,
                Some(render_id),
            )
            .await
        }
        (Method::GET, ["map"]) => {
            render::handle_map(
                &engine,
                &stac_source,
                route_mode,
                pq,
                stac_array,
                &mut geo_meta,
                &mut resolved_assets,
            )
            .await
        }
        (Method::GET, [_, "WMTSCapabilities.xml"]) | (Method::GET, ["WMTSCapabilities.xml"]) => {
            metadata::handle_wmts(
                &engine,
                &stac_source,
                &pq,
                host,
                (sub.len() == 2).then_some(sub[0]),
                raw_query,
            )
            .await
        }
        (Method::GET, ["contours"]) => {
            contours::handle_stac_contours(&engine, stac_source, &pq).await
        }
        (Method::POST, ["points"]) => {
            async {
                let body = read_limited_body(req.into_body()).await?;
                analytics::handle_stac_points(
                    &engine,
                    stac_source,
                    route_mode.as_prefix(),
                    &pq,
                    &body,
                )
                .await
            }
            .await
        }
        (Method::POST, ["profile"]) => {
            async {
                let body = read_limited_body(req.into_body()).await?;
                analytics::handle_stac_profile(
                    &engine,
                    stac_source,
                    route_mode.as_prefix(),
                    &pq,
                    raw_query,
                    &body,
                )
                .await
            }
            .await
        }
        (Method::GET, ["point", coord]) => {
            point::handle_point(
                &engine,
                &stac_source,
                route_mode.as_prefix(),
                &pq,
                coord,
                &point_inputs,
            )
            .await
        }
        (Method::GET, [p]) if *p == "preview" || p.starts_with("preview.") => {
            let rctx = render::StacRenderCtx {
                engine: &engine,
                stac_source: &stac_source,
                route_mode,
                stac_array,
            };
            render::handle_preview(
                &rctx,
                pq,
                None,
                p.strip_prefix("preview."),
                &mut geo_meta,
                &mut resolved_assets,
            )
            .await
        }
        (Method::GET, ["preview", dims_ext]) => match parse_wxh_ext(dims_ext) {
            Ok((w, h, ext_opt)) => {
                let rctx = render::StacRenderCtx {
                    engine: &engine,
                    stac_source: &stac_source,
                    route_mode,
                    stac_array,
                };
                render::handle_preview(
                    &rctx,
                    pq,
                    Some((w, h)),
                    ext_opt,
                    &mut geo_meta,
                    &mut resolved_assets,
                )
                .await
            }
            Err(e) => Err(TilerError::BadRequest(e.to_string())),
        },
        (Method::GET, ["bbox", bbox_seg]) => {
            let rctx = render::StacRenderCtx {
                engine: &engine,
                stac_source: &stac_source,
                route_mode,
                stac_array,
            };
            render::handle_bbox(
                &rctx,
                pq,
                bbox_seg,
                None,
                &mut geo_meta,
                &mut resolved_assets,
            )
            .await
        }
        (Method::GET, ["bbox", bbox_seg, dims_ext]) => {
            let rctx = render::StacRenderCtx {
                engine: &engine,
                stac_source: &stac_source,
                route_mode,
                stac_array,
            };
            render::handle_bbox(
                &rctx,
                pq,
                bbox_seg,
                Some(dims_ext),
                &mut geo_meta,
                &mut resolved_assets,
            )
            .await
        }
        (Method::POST, ["feature", dims_ext]) => {
            let rctx = render::StacRenderCtx {
                engine: &engine,
                stac_source: &stac_source,
                route_mode,
                stac_array,
            };
            render::handle_feature(
                &rctx,
                pq,
                Some(dims_ext),
                None,
                req,
                &mut geo_meta,
                &mut resolved_assets,
            )
            .await
        }
        (Method::POST, [f]) if *f == "feature" || f.starts_with("feature.") => {
            let rctx = render::StacRenderCtx {
                engine: &engine,
                stac_source: &stac_source,
                route_mode,
                stac_array,
            };
            render::handle_feature(
                &rctx,
                pq,
                None,
                f.strip_prefix("feature."),
                req,
                &mut geo_meta,
                &mut resolved_assets,
            )
            .await
        }
        _ => match stac_allowed_methods(sub) {
            Some(allow) => return crate::http::ogc::method_not_allowed_resp(allow),
            None => Err(TilerError::NotFound(path.to_string())),
        },
    };

    #[cfg(feature = "pgstac")]
    if route_mode.is_pgstac_item() {
        return match res {
            Err(e) => pgstac::engine_error(&e),
            Ok((body, ct)) => {
                match pgstac::item_fixup(sub, pgstac_item_extent.as_ref(), query_pairs, body, ct) {
                    Ok(fixed) => {
                        let mut resp = to_http_response(&engine, Ok(fixed), if_none_match);
                        attach_x_assets(&mut resp, &stac_x_assets);
                        let resp = if method == Method::GET {
                            pgstac::item_placed(resp, sub, raw_query)
                        } else {
                            resp
                        };
                        pgstac_cacheable(pgstac::item_drawn_placed(resp, sub, geo_meta), &method)
                    }
                    Err(resp) => resp,
                }
            }
        };
    }

    let mut resp = to_http_response(&engine, res, if_none_match);
    if let Some(names) = resolved_assets {
        if resp.status().is_success() {
            attach_x_assets(&mut resp, &names);
        }
    } else if !matches!(
        sub,
        ["assets"]
            | ["tiles"]
            | ["tiles", _]
            | [_, "map.html"]
            | ["map.html"]
            | ["viewer"]
            | ["renders"]
            | ["renders", _]
    ) {
        attach_resolved_stac_assets(&mut resp);
    }
    if let Some((bbox, epsg, is_crs84)) = geo_meta {
        attach_geo_headers(&mut resp, bbox, epsg, is_crs84);
    }
    resp
}

/// Return the HTTP `Allow` header value for a known `/stac/*` sub-route invoked with an
/// unsupported method, or `None` if the sub-route is unknown (`404 Not Found`).
fn stac_allowed_methods(sub: &[&str]) -> Option<&'static str> {
    match sub {
        ["statistics"] => Some("GET, POST, HEAD"),
        [f] if *f == "feature" || f.starts_with("feature.") => Some("POST"),
        ["feature", _] | ["points"] | ["profile"] => Some("POST"),
        ["info"]
        | ["info.geojson"]
        | ["bounds"]
        | ["assets"]
        | ["asset_statistics"]
        | ["tiles"]
        | ["tiles", ..]
        | ["contours"]
        | ["point", _]
        | ["preview", ..]
        | ["bbox", ..]
        | ["map"]
        | ["viewer"]
        | ["renders"]
        | ["renders", _]
        | ["tilejson.json"]
        | [_, "tilejson.json"]
        | ["map.html"]
        | [_, "map.html"]
        | ["WMTSCapabilities.xml"]
        | [_, "WMTSCapabilities.xml"] => Some("GET, HEAD"),
        _ => None,
    }
}

#[cfg(test)]
mod tests;
