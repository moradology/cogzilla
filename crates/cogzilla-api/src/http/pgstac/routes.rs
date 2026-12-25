use crate::http::Resp;
use crate::http::parsing::{parse_bbox4, parse_y_scale_ext};
use crate::http::pgstac::collections::{
    WmtsSource, collection_mosaic, mosaic_extent, tilejson, tileset, tilesets, wmts,
};
use crate::http::pgstac::part::{PartImageSpec, feature_image, part_image};
use crate::http::pgstac::point::point_values;
use crate::http::pgstac::search::{
    find_search, geometry_assets, list, register, tile_assets_geom, tile_polygon, tms_tile_polygon,
};
use crate::http::pgstac::stats::mosaic_statistics;
use crate::http::pgstac::tile::{PgTileReq, render_non_mercator_tms_tile, tile};
use crate::http::pgstac::validation::{
    check_tms, format_error, in_degrees, parse_limits, parse_tms_addr, parse_zxy,
    part_size_from_query, path_size, point_coords, render_query_error, tile_bounds_error,
    tileset_format_error,
};
use crate::http::pgstac::{
    Ctx, MosaicSource, bitemporal, detail, engine_error, invalid_param, json_resp,
    method_not_allowed, missing_query_param, no_content, param_error,
};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::read_limited_body;
use crate::pgstac_http::item_meta::{
    applies_algorithm, item_applies_algorithm, item_route_methods,
};
use crate::pgstac_http::mosaic_meta::{build_info_doc, validate_item_path_errors};
use crate::pgstac_http::query_params::{
    is_known_format, parse_part_size_from_query, py_whole, query_value, sample_grid_for_part,
};
use crate::pgstac_http::search_meta::{bbox_polygon, layer_queries};
use crate::stats::build_map_html;
use bytes::Bytes;
use cogzilla_pgstac::PgStac;
use cogzilla_tiler::mercator_to_lonlat_deg;
use cogzilla_tiler::pgstac_ops::{PartSize, posted_geojson_3857_to_4326};
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Method, Request, Response, StatusCode};
use serde_json::{Value, json};

pub(in crate::http) fn openapi_paths() -> Value {
    crate::openapi::pgstac_paths()
}

pub(in crate::http) async fn handle<B>(
    ctx: crate::http::RequestCtx<'_>,
    method: Method,
    segs: &[&str],
    pq: ParsedQuery,
    req: Request<B>,
) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let ctx = Ctx::from_request(ctx);
    let Some(pg) = ctx.engine.pgstac() else {
        return detail(
            StatusCode::SERVICE_UNAVAILABLE,
            "pgSTAC is not configured: set DATABASE_URL, or PGHOST and the other PG* variables",
        );
    };
    let (pg, pairs, get) = (pg as &PgStac, ctx.query_pairs, method == Method::GET);
    let not_found = || detail(StatusCode::NOT_FOUND, "Not Found");

    match segs {
        ["searches", "register"] if method == Method::POST => register(&ctx, pg, req).await,
        ["searches"] | ["searches", ""] | ["searches", "list"] if get => {
            list(&ctx, pg, pairs).await
        }
        ["collections", _, "items", ..] => not_found(),
        ["searches" | "collections", _, rest @ ..]
            if route_method(rest).is_some_and(|takes| takes != method) =>
        {
            method_not_allowed(route_method(rest))
        }
        [family @ ("searches" | "collections"), id, rest @ ..]
            if (get || method == Method::POST) && !rest.is_empty() =>
        {
            let tms = match rest {
                [tms, "tilejson.json" | "map.html"] | ["tiles", tms, ..] => Some(*tms),
                _ => None,
            };
            if let Some(Err(r)) = tms.map(check_tms) {
                return r;
            }
            if matches!(rest, ["tiles", _, _, _, _])
                && let Some(err) = tile_bounds_error(pairs)
            {
                return err;
            }
            let rec = match if *family == "searches" {
                find_search(pg, id).await
            } else {
                collection_mosaic(pg, id, pairs).await
            } {
                Ok(rec) => rec,
                Err(r) => return r,
            };
            let source = if *family == "searches" {
                MosaicSource::Registered(&rec)
            } else {
                MosaicSource::Ephemeral(&rec)
            };
            let body = if get {
                None
            } else {
                match read_limited_body(req.into_body()).await {
                    Ok(bytes) => Some(bytes),
                    Err(e) => return engine_error(&e),
                }
            };
            let base = format!("/{family}/{id}");
            Box::pin(mosaic_route(
                &ctx,
                pg,
                &MosaicRouteReq {
                    base: &base,
                    source,
                    rest,
                    body: body.as_ref(),
                },
                pq,
                pairs,
            ))
            .await
        }
        _ => not_found(),
    }
}

fn check_algorithm_params(rest: &[&str], pq: &ParsedQuery) -> Option<Resp> {
    if let Some(input) = &pq.algorithm_params_unread {
        if rest == ["WMTSCapabilities.xml"] {
            return Some(detail(
                StatusCode::BAD_REQUEST,
                "invalid JSON content in algorithm_params",
            ));
        }
        return Some(crate::http::query::invalid_algorithm_params_422(input));
    }
    pq.algorithm_error
        .as_ref()
        .map(|msg| detail(StatusCode::BAD_REQUEST, msg.clone()))
}

fn wmts_query_error(pairs: &[(String, String)]) -> Option<Resp> {
    let without_ts: Vec<_> = pairs
        .iter()
        .filter(|(k, _)| k != "tilesize")
        .cloned()
        .collect();
    render_query_error(&without_ts).map(|_| {
        detail(
            StatusCode::BAD_REQUEST,
            "a parameter of the tiles this document describes is not valid",
        )
    })
}

pub(super) fn item_path_error(
    method: &Method,
    rest: &[&str],
    pq: &ParsedQuery,
    pairs: &[(String, String)],
) -> Option<Resp> {
    let (get, post) = item_route_methods(rest)?;
    if !(*method == Method::GET && get || *method == Method::POST && post) {
        return Some(method_not_allowed(Some(if get {
            Method::GET
        } else {
            Method::POST
        })));
    }
    if let Some(err) = validate_item_path_errors(*method == Method::POST, rest, pairs, &pq.errors) {
        return Some(param_error(err));
    }
    if rest == ["WMTSCapabilities.xml"]
        && let Some(err) = wmts_query_error(pairs)
    {
        return Some(err);
    }
    let picture = match rest {
        ["tiles", _, _, _, _] | ["bbox" | "preview" | "feature", ..] => true,
        [one] => one.starts_with("preview.") || one.starts_with("feature."),
        _ => false,
    };
    if picture {
        if let Err(err) = super::validation::read_resampling(pairs) {
            return Some(err);
        }
        if let Some(err) = pq.errors.iter().find(|e| e.param_name() == Some("rescale")) {
            return Some(param_error(
                crate::pgstac_http::query_params::classify_parse_error(err),
            ));
        }
        if pq.has_percentile_rescale() {
            return Some(detail(
                StatusCode::BAD_REQUEST,
                "pgSTAC item pictures require numeric min,max rescale ranges",
            ));
        }
    }
    item_applies_algorithm(rest)
        .then(|| check_algorithm_params(rest, pq))
        .flatten()
}

fn route_method(rest: &[&str]) -> Option<Method> {
    match rest {
        ["statistics"] => Some(Method::POST),
        [first, ..] if *first == "feature" || first.starts_with("feature.") => Some(Method::POST),
        ["info"] | ["WMTSCapabilities.xml"] | [_, "tilejson.json" | "map.html"] => {
            Some(Method::GET)
        }
        ["tiles"] | ["tiles", _] | ["tiles", _, _, _, _] | ["tiles", _, _, _, _, "assets"] => {
            Some(Method::GET)
        }
        ["point", _] | ["point", _, "assets"] | ["bbox", _] | ["bbox", _, _] => Some(Method::GET),
        _ => None,
    }
}

pub(super) fn is_temporal_mosaic_route(rest: &[&str]) -> bool {
    matches!(
        rest,
        ["tiles", _, _, _, _]
            | ["bbox", _]
            | ["point", _]
            | ["statistics"]
            | ["feature"]
            | ["feature", _]
    ) || matches!(rest, ["bbox", _, dims] if *dims != "assets")
        || matches!(rest, [one] if one.starts_with("feature."))
}

fn posted_in_degrees(body: &Bytes) -> Option<Bytes> {
    posted_geojson_3857_to_4326(body).map(Bytes::from)
}

pub(super) struct MosaicRouteReq<'a> {
    pub(super) base: &'a str,
    pub(super) source: MosaicSource<'a>,
    pub(super) rest: &'a [&'a str],
    pub(super) body: Option<&'a Bytes>,
}

pub(super) async fn mosaic_route(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    req: &MosaicRouteReq<'_>,
    mut pq: ParsedQuery,
    pairs: &[(String, String)],
) -> Resp {
    let MosaicRouteReq {
        base,
        source,
        rest,
        body,
    } = *req;
    let rec = source.record();
    let not_found = || detail(StatusCode::NOT_FOUND, "Not Found");
    if body.is_some() != (route_method(rest) == Some(Method::POST)) {
        return if body.is_some() && route_method(rest).is_none() {
            not_found()
        } else {
            method_not_allowed(route_method(rest))
        };
    }
    if applies_algorithm(rest)
        && let Some(resp) = check_algorithm_params(rest, &pq)
    {
        return resp;
    }
    let in_metres = pq
        .coord_crs_3857
        .then(|| body.and_then(posted_in_degrees))
        .flatten();
    let own_pairs: Vec<(String, String)>;
    let as_posted = body.filter(|_| in_metres.is_some());
    let (body, pairs) = match &in_metres {
        Some(turned) => {
            (pq.coord_crs_3857, pq.coord_crs, pq.coord_crs_epsg) = (false, None, None);
            let mut kept: Vec<(String, String)> = pairs
                .iter()
                .filter(|(k, _)| k != "coord_crs")
                .cloned()
                .collect();
            if query_value(pairs, "dst_crs").is_none() {
                kept.push(("dst_crs".into(), "epsg:3857".into()));
            }
            own_pairs = kept;
            (Some(turned), own_pairs.as_slice())
        }
        None => (body, pairs),
    };
    if pq.has_temporal_windows() && ctx.only.is_none() && is_temporal_mosaic_route(rest) {
        return Box::pin(bitemporal::handle_pgstac_temporal_mosaic(
            ctx,
            pg,
            &bitemporal::PgTemporalMosaicReq {
                base,
                rec,
                rest,
                body,
                as_posted,
            },
            pq,
            pairs,
        ))
        .await;
    }
    match rest {
        ["info"] => json_resp(StatusCode::OK, &build_info_doc(ctx.host, base, rec)),
        [tms, "tilejson.json"] => {
            if let Some(err) = render_query_error(pairs) {
                return err;
            }
            if query_value(pairs, "tile_format").is_some_and(|f| !is_known_format(f)) {
                return invalid_param("query", "tile_format", "Input should be an image format");
            }
            tilejson(ctx, base, rec, tms, pairs)
        }
        [tms, "map.html"] => {
            if let Some(err) = render_query_error(pairs) {
                return err;
            }
            if query_value(pairs, "tile_format").is_some_and(|f| !is_known_format(f)) {
                return invalid_param("query", "tile_format", "Input should be an image format");
            }
            if query_value(pairs, "assets").is_none() {
                return missing_query_param("assets");
            }
            if let Some(name) = invalid_map_integer(pairs) {
                return invalid_param("query", name, "Input should be a valid integer");
            }
            let url = format!(
                "{}{base}/{tms}/tilejson.json?{}",
                ctx.forwarded_prefix, ctx.raw_query
            );
            let mut resp = Response::new(crate::http::RespBody::Full(Full::new(Bytes::from(
                build_map_html(&url),
            ))));
            resp.headers_mut().insert(
                CONTENT_TYPE,
                HeaderValue::from_static("text/html; charset=utf-8"),
            );
            resp.headers_mut()
                .insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
            resp
        }
        ["WMTSCapabilities.xml"] => {
            if let Some(err) = wmts_query_error(pairs) {
                return err;
            }
            match mosaic_extent(&rec.search, &rec.metadata, &[]) {
                Ok((minzoom, maxzoom, bounds)) => wmts(
                    ctx,
                    base,
                    WmtsSource {
                        title: &rec.hash,
                        bounds,
                        minzoom,
                        maxzoom,
                        default_layers: layer_queries(&rec.metadata, true),
                    },
                    pairs,
                ),
                Err(r) => r,
            }
        }
        ["tiles"] | ["tiles", _] if tileset_format_error(pairs).is_some() => {
            tileset_format_error(pairs).unwrap_or_else(not_found)
        }
        ["tiles"] => tilesets(ctx, base, &rec.search, &rec.metadata, pairs),
        ["tiles", tms] => tileset(ctx, base, &rec.search, &rec.metadata, tms, pairs),
        ["tiles", tms, zs, xs, ys, "assets"] => {
            let Some(tms_def) = cogzilla_tiler::lookup_tms(tms) else {
                return invalid_param(
                    "path",
                    "tileMatrixSetId",
                    "Input should be a supported TileMatrixSet",
                );
            };
            let Ok(y) = ys.parse::<u32>() else {
                return detail(StatusCode::BAD_REQUEST, "invalid z/x/y tile coordinate");
            };
            if tms_def.id == "WebMercatorQuad" {
                match parse_zxy(zs, xs, y) {
                    Err(r) => r,
                    Ok(None) => json_resp(StatusCode::OK, &json!([])),
                    Ok(Some(t)) => {
                        tile_assets_geom(pg, source, &tile_polygon(t), true, pairs).await
                    }
                }
            } else {
                match parse_tms_addr(tms_def, zs, xs, y) {
                    Err(r) => r,
                    Ok(Some(addr)) => match tms_tile_polygon(tms_def, addr) {
                        Some(geom) => tile_assets_geom(pg, source, &geom, false, pairs).await,
                        None => json_resp(StatusCode::OK, &json!([])),
                    },
                    Ok(None) => json_resp(StatusCode::OK, &json!([])),
                }
            }
        }
        ["tiles", tms, zs, xs, ys] => {
            let Some(tms_def) = cogzilla_tiler::lookup_tms(tms) else {
                return invalid_param(
                    "path",
                    "tileMatrixSetId",
                    "Input should be a supported TileMatrixSet",
                );
            };
            let Some((y, scale, ext)) = parse_y_scale_ext(ys) else {
                return invalid_param("path", "y", "Input should be a valid integer");
            };
            let ext = if ys.contains('.') {
                ext.unwrap_or("")
            } else {
                ""
            };
            if tms_def.id == "WebMercatorQuad" {
                match parse_zxy(zs, xs, y) {
                    Err(r) => r,
                    Ok(_) if format_error(Some(ext)).is_some() => {
                        format_error(Some(ext)).unwrap_or_else(not_found)
                    }
                    Ok(None) if pq.assets.is_empty() => missing_query_param("assets"),
                    Ok(None) => no_content(),
                    Ok(Some(coord)) => {
                        tile(ctx, pg, coord, &PgTileReq { source, scale, ext }, pq, pairs).await
                    }
                }
            } else {
                match parse_tms_addr(tms_def, zs, xs, y) {
                    Err(r) => r,
                    Ok(_) if format_error(Some(ext)).is_some() => {
                        format_error(Some(ext)).unwrap_or_else(not_found)
                    }
                    Ok(None) if pq.assets.is_empty() => missing_query_param("assets"),
                    Ok(None) => no_content(),
                    Ok(Some(addr)) => {
                        render_non_mercator_tms_tile(
                            ctx,
                            pg,
                            tms_def,
                            addr,
                            &PgTileReq { source, scale, ext },
                            pq,
                            pairs,
                        )
                        .await
                    }
                }
            }
        }
        [first, ..] if *first == "feature" || first.starts_with("feature.") => {
            feature_image(ctx, pg, source, rest, body, pq, pairs).await
        }
        ["bbox", seg] => {
            let Some((bbox, ext)) = parse_bbox4(seg) else {
                return match seg.rsplit_once('.') {
                    Some((numbers, ext)) if parse_bbox4(numbers).is_some() => {
                        format_error(Some(ext)).unwrap_or_else(not_found)
                    }
                    _ => not_found(),
                };
            };
            let Some(ext) = ext else {
                return invalid_param(
                    "path",
                    "format",
                    "Input should be 'png', 'npy', 'tif', 'tiff', 'jpeg', 'jpg', 'jp2', 'webp' or 'pngraw'",
                );
            };
            let size = match part_size_from_query(pairs) {
                Ok(s) => s,
                Err(r) => return r,
            };
            let geom = bbox_polygon(bbox);
            part_image(
                ctx,
                pg,
                &PartImageSpec {
                    source,
                    geometry: &geom,
                    searched: None,
                    bbox,
                    mask: None,
                    size,
                    ext: Some(ext),
                },
                pq,
                pairs,
            )
            .await
        }
        ["bbox", bbox, "assets"] => {
            let Some(([w, s, e, n], None)) = parse_bbox4(bbox) else {
                return not_found();
            };
            let wgs84_box = if pq.coord_crs_3857 {
                let ((w2, s2), (e2, n2)) =
                    (mercator_to_lonlat_deg(w, s), mercator_to_lonlat_deg(e, n));
                Ok([w2, s2, e2, n2])
            } else if let Some(ref crs) = pq.coord_crs {
                crate::http::geo::bbox_to_wgs84([w, s, e, n], Some(crs))
                    .map_err(|err| engine_error(&err))
            } else if let Some(raw) = query_value(pairs, "coord_crs") {
                match crate::http::parse_coord_crs_with_epsg(raw) {
                    Ok((_, 4326)) => Ok([w, s, e, n]),
                    Ok((crs, _)) => crate::http::geo::bbox_to_wgs84([w, s, e, n], Some(&crs))
                        .map_err(|err| engine_error(&err)),
                    Err(_) => Err(invalid_param(
                        "query",
                        "coord_crs",
                        format!("Invalid CRS: '{raw}'"),
                    )),
                }
            } else {
                Ok([w, s, e, n])
            };
            let (box4, limits) = match (wgs84_box, parse_limits(pairs)) {
                (Err(r), _) | (_, Err(r)) => return r,
                (Ok(b), Ok(l)) => (b, l),
            };
            let size = match parse_part_size_from_query(pairs) {
                Ok(PartSize::Query {
                    max_size: None,
                    width: None,
                    height: None,
                })
                | Err(_) => PartSize::Query {
                    max_size: Some(1024),
                    width: None,
                    height: None,
                },
                Ok(size) => size,
            };
            let grid = sample_grid_for_part(size, box4);
            geometry_assets(pg, source, bbox_polygon(box4), limits, pairs, grid).await
        }
        ["bbox", seg, dims] => {
            let Some((bbox, None)) = parse_bbox4(seg) else {
                return not_found();
            };
            let (size, ext) = match path_size(dims, pairs) {
                Ok(p) => p,
                Err(r) => return r,
            };
            let geom = bbox_polygon(bbox);
            part_image(
                ctx,
                pg,
                &PartImageSpec {
                    source,
                    geometry: &geom,
                    searched: None,
                    bbox,
                    mask: None,
                    size,
                    ext,
                },
                pq,
                pairs,
            )
            .await
        }
        ["statistics"] => mosaic_statistics(ctx, pg, source, body, as_posted, pq, pairs).await,
        ["point", lonlat] => point_values(ctx, pg, source, lonlat, &pq, pairs).await,
        ["point", lonlat, "assets"] => {
            let (lon, lat) = match point_coords(lonlat) {
                Ok(at) => at,
                Err(r) => return r,
            };
            let ((lon, lat), mut limits) =
                match (in_degrees(&pq, pairs, lon, lat), parse_limits(pairs)) {
                    (Err(r), _) | (_, Err(r)) => return r,
                    (Ok(at), Ok(l)) => (at, l),
                };
            (limits.exitwhenfull, limits.skipcovered) = (false, false);
            geometry_assets(
                pg,
                source,
                json!({ "type": "Point", "coordinates": [lon, lat] }),
                limits,
                pairs,
                None,
            )
            .await
        }
        _ => not_found(),
    }
}

fn invalid_map_integer(pairs: &[(String, String)]) -> Option<&'static str> {
    ["tilesize", "minzoom", "maxzoom"]
        .into_iter()
        .find(|k| query_value(pairs, k).is_some_and(|v| !py_whole(v)))
}

#[test]
fn map_integer_validation_names_the_first_invalid_parameter() {
    for key in ["tilesize", "minzoom", "maxzoom"] {
        assert_eq!(
            invalid_map_integer(&[(key.into(), "1.5".into())]),
            Some(key)
        );
        assert_eq!(invalid_map_integer(&[(key.into(), "1".into())]), None);
    }
    assert_eq!(
        invalid_map_integer(&[
            ("maxzoom".into(), "x".into()),
            ("minzoom".into(), "y".into())
        ]),
        Some("minzoom")
    );
}

#[cfg(test)]
mod tests;
