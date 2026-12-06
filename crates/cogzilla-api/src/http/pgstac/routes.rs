use bytes::Bytes;
use cogzilla_pgstac::PgStac;
use crate::pgstac_http::item_meta::{applies_algorithm, item_applies_algorithm, item_route_methods};
use crate::pgstac_http::query_params::{is_known_format, py_whole, query_value};
use crate::pgstac_http::search_meta::{bbox_polygon, layer_queries};
use cogzilla_tiler::deps::proj::mercator_to_lonlat_deg;
use cogzilla_tiler::pgstac_ops::{PartSize, posted_geojson_3857_to_4326};
use crate::http::Resp;
use crate::http::parsing::{parse_bbox4, parse_y_scale_ext};
use crate::http::pgstac::{Ctx, MosaicSource, bitemporal, detail, engine_error, invalid_param, json_resp, method_not_allowed, missing_query_param, no_content, param_error};
use crate::http::pgstac::collections::{WmtsSource, collection_mosaic, mosaic_extent, tilejson, tileset, tilesets, wmts};
use crate::http::pgstac::part::{PartImageSpec, feature_image, part_image};
use crate::http::pgstac::point::point_values;
use crate::http::pgstac::search::{find_search, geometry_assets, list, register, tile_assets_geom, tile_polygon, tms_tile_polygon};
use crate::http::pgstac::stats::mosaic_statistics;
use crate::http::pgstac::tile::{PgTileReq, render_non_mercator_tms_tile, tile};
use crate::http::pgstac::validation::{check_tms, format_error, in_degrees, parse_limits, parse_tms_addr, parse_zxy, part_grid, part_size_from_query, path_size, point_coords, render_query_error, tile_bounds_error, tileset_format_error};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::read_limited_body;
use crate::stats::build_map_html;
use http_body_util::Full;
use hyper::{Method, Request, Response, StatusCode};
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use serde_json::{Value, json};
use crate::pgstac_http::mosaic_meta::{build_info_doc, validate_item_path_errors};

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
        return detail(StatusCode::SERVICE_UNAVAILABLE, "pgSTAC is not configured: set DATABASE_URL, or PGHOST and the other PG* variables");
    };
    let (pg, pairs, get) = (pg as &PgStac, ctx.query_pairs, method == Method::GET);
    let not_found = || detail(StatusCode::NOT_FOUND, "Not Found");

    match segs {
        ["searches", "register"] if method == Method::POST => register(&ctx, pg, req).await,
        ["searches"] | ["searches", ""] | ["searches", "list"] if get => list(&ctx, pg, pairs).await,
        ["collections", _, "items", ..] => not_found(),
        ["searches" | "collections", _, rest @ ..] if route_method(rest).is_some_and(|takes| takes != method) => {
            method_not_allowed(route_method(rest))
        }
        [family @ ("searches" | "collections"), id, rest @ ..] if (get || method == Method::POST) && !rest.is_empty() => {
            let tms = match rest {
                [tms, "tilejson.json" | "map.html"] | ["tiles", tms, ..] => Some(*tms),
                _ => None,
            };
            if let Some(Err(r)) = tms.map(check_tms) { return r; }
            let rec = match if *family == "searches" { find_search(pg, id).await } else { collection_mosaic(pg, id, pairs).await } {
                Ok(rec) => rec,
                Err(r) => return r,
            };
            let source = if *family == "searches" {
                MosaicSource::Registered(&rec)
            } else {
                MosaicSource::Ephemeral(&rec)
            };
            let body = if get { None } else {
                match read_limited_body(req.into_body()).await {
                    Ok(bytes) => Some(bytes),
                    Err(e) => return engine_error(&e),
                }
            };
            let base = format!("/{family}/{id}");
            Box::pin(mosaic_route(&ctx, pg, &MosaicRouteReq { base: &base, source, rest, body: body.as_ref() }, pq, pairs)).await
        }
        _ => not_found(),
    }
}

fn check_algorithm_params(rest: &[&str], pq: &ParsedQuery) -> Option<Resp> {
    if let Some(input) = &pq.algorithm_params_unread {
        if rest == ["WMTSCapabilities.xml"] {
            return Some(detail(StatusCode::BAD_REQUEST, "invalid JSON content in algorithm_params"));
        }
        return Some(crate::http::query::invalid_algorithm_params_422(input));
    }
    pq.algorithm_error.as_ref().map(|msg| detail(StatusCode::BAD_REQUEST, msg.clone()))
}

fn wmts_query_error(pairs: &[(String, String)]) -> Option<Resp> {
    let without_ts: Vec<_> = pairs.iter().filter(|(k, _)| k != "tilesize").cloned().collect();
    render_query_error(&without_ts).map(|_| detail(StatusCode::BAD_REQUEST, "a parameter of the tiles this document describes is not valid"))
}

pub(super) fn item_path_error(method: &Method, rest: &[&str], pq: &ParsedQuery, pairs: &[(String, String)]) -> Option<Resp> {
    let (get, post) = item_route_methods(rest)?;
    if !(*method == Method::GET && get || *method == Method::POST && post) {
        return Some(method_not_allowed(Some(if get { Method::GET } else { Method::POST })));
    }
    if let Some(err) = validate_item_path_errors(
        *method == Method::POST,
        rest,
        pairs,
        &pq.errors,
        |tms| cogzilla_tiler::deps::tms::lookup_tms(tms).is_some(),
        |ys| parse_y_scale_ext(ys).map(|(y, _, ext)| (y, ext)),
        crate::http::parsing::percent_decode,
    ) {
        return Some(param_error(err));
    }
    if rest == ["WMTSCapabilities.xml"] && let Some(err) = wmts_query_error(pairs) {
        return Some(err);
    }
    let picture = match rest {
        ["tiles", _, _, _, _] | ["bbox" | "preview" | "feature", ..] => true,
        [one] => one.starts_with("preview.") || one.starts_with("feature."),
        _ => false,
    };
    if picture {
        if let Err(err) = super::validation::read_resampling(pairs) { return Some(err); }
        if let Some(err) = pq.errors.iter().find(|e| e.param_name() == Some("rescale")) {
            return Some(param_error(crate::pgstac_http::query_params::classify_parse_error(err)));
        }
        if pq.has_percentile_rescale() {
            return Some(detail(StatusCode::BAD_REQUEST, "pgSTAC item pictures require numeric min,max rescale ranges"));
        }
    }
    item_applies_algorithm(rest).then(|| check_algorithm_params(rest, pq)).flatten()
}

fn route_method(rest: &[&str]) -> Option<Method> {
    match rest {
        ["statistics"] => Some(Method::POST),
        [first, ..] if *first == "feature" || first.starts_with("feature.") => Some(Method::POST),
        ["info"] | ["WMTSCapabilities.xml"] | [_, "tilejson.json" | "map.html"] => Some(Method::GET),
        ["tiles"] | ["tiles", _] | ["tiles", _, _, _, _] | ["tiles", _, _, _, _, "assets"] => Some(Method::GET),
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
    let MosaicRouteReq { base, source, rest, body } = *req;
    let rec = source.record();
    let not_found = || detail(StatusCode::NOT_FOUND, "Not Found");
    if body.is_some() != (route_method(rest) == Some(Method::POST)) {
        return if body.is_some() && route_method(rest).is_none() { not_found() } else { method_not_allowed(route_method(rest)) };
    }
    if applies_algorithm(rest) && let Some(resp) = check_algorithm_params(rest, &pq) {
        return resp;
    }
    let in_metres = pq.coord_crs_3857.then(|| body.and_then(posted_in_degrees)).flatten();
    let own_pairs: Vec<(String, String)>;
    let as_posted = body.filter(|_| in_metres.is_some());
    let (body, pairs) = match &in_metres {
        Some(turned) => {
            (pq.coord_crs_3857, pq.coord_crs, pq.coord_crs_epsg) = (false, None, None);
            let mut kept: Vec<(String, String)> = pairs.iter().filter(|(k, _)| k != "coord_crs").cloned().collect();
            if query_value(pairs, "dst_crs").is_none() { kept.push(("dst_crs".into(), "epsg:3857".into())); }
            own_pairs = kept;
            (Some(turned), own_pairs.as_slice())
        }
        None => (body, pairs),
    };
    if pq.has_temporal_windows() && ctx.only.is_none() && is_temporal_mosaic_route(rest) {
        return Box::pin(bitemporal::handle_pgstac_temporal_mosaic(
            ctx,
            pg,
            &bitemporal::PgTemporalMosaicReq { base, rec, rest, body, as_posted },
            pq,
            pairs,
        )).await;
    }
    match rest {
        ["info"] => json_resp(StatusCode::OK, &build_info_doc(ctx.host, base, rec)),
        [tms, "tilejson.json"] => {
            if let Some(err) = render_query_error(pairs) { return err; }
            if query_value(pairs, "tile_format").is_some_and(|f| !is_known_format(f)) {
                return invalid_param("query", "tile_format", "Input should be an image format");
            }
            tilejson(ctx, base, rec, tms, pairs)
        }
        [tms, "map.html"] => {
            if let Some(err) = render_query_error(pairs) { return err; }
            if query_value(pairs, "tile_format").is_some_and(|f| !is_known_format(f)) {
                return invalid_param("query", "tile_format", "Input should be an image format");
            }
            if query_value(pairs, "assets").is_none() { return missing_query_param("assets"); }
            if ["tilesize", "minzoom", "maxzoom"].iter().any(|k| query_value(pairs, k).is_some_and(|v| !py_whole(v))) {
                return invalid_param("query", "tilesize", "Input should be a valid integer");
            }
            let url = format!("{}{base}/{tms}/tilejson.json?{}", ctx.forwarded_prefix, ctx.raw_query);
            let mut resp = Response::new(crate::http::RespBody::Full(Full::new(Bytes::from(build_map_html(&url)))));
            resp.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8"));
            resp.headers_mut().insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
            resp
        }
        ["WMTSCapabilities.xml"] => {
            if let Some(err) = wmts_query_error(pairs) { return err; }
            match mosaic_extent(&rec.metadata, &[]) {
                Ok((minzoom, maxzoom, bounds)) => wmts(ctx, base, WmtsSource { title: &rec.hash, bounds, minzoom, maxzoom, default_layers: layer_queries(&rec.metadata, true) }, pairs),
                Err(r) => r,
            }
        }
        ["tiles"] | ["tiles", _] if tileset_format_error(pairs).is_some() => tileset_format_error(pairs).unwrap_or_else(not_found),
        ["tiles"] => tilesets(ctx, base, &rec.metadata, pairs),
        ["tiles", tms] => tileset(ctx, base, &rec.metadata, tms, pairs),
        ["tiles", tms, zs, xs, ys, "assets"] => {
            let Some(tms_def) = cogzilla_tiler::deps::tms::lookup_tms(tms) else { return invalid_param("path", "tileMatrixSetId", "Input should be a supported TileMatrixSet"); };
            let Ok(y) = ys.parse::<u32>() else { return detail(StatusCode::BAD_REQUEST, "invalid z/x/y tile coordinate"); };
            if tms_def.id == "WebMercatorQuad" {
                match parse_zxy(zs, xs, y) {
                    Err(r) => r,
                    Ok(None) => json_resp(StatusCode::OK, &json!([])),
                    Ok(Some(t)) => tile_assets_geom(pg, source, &tile_polygon(t), true, pairs).await,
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
        ["tiles", _, _, _, _] if tile_bounds_error(pairs).is_some() => tile_bounds_error(pairs).unwrap_or_else(not_found),
        ["tiles", tms, zs, xs, ys] => {
            let Some(tms_def) = cogzilla_tiler::deps::tms::lookup_tms(tms) else { return invalid_param("path", "tileMatrixSetId", "Input should be a supported TileMatrixSet"); };
            let Some((y, scale, ext)) = parse_y_scale_ext(ys) else { return invalid_param("path", "y", "Input should be a valid integer"); };
            let ext = if ys.contains('.') { ext.unwrap_or("") } else { "" };
            if tms_def.id == "WebMercatorQuad" {
                match parse_zxy(zs, xs, y) {
                    Err(r) => r,
                    Ok(_) if format_error(Some(ext)).is_some() => format_error(Some(ext)).unwrap_or_else(not_found),
                    Ok(None) if pq.assets.is_empty() => missing_query_param("assets"),
                    Ok(None) => no_content(),
                    Ok(Some(coord)) => tile(ctx, pg, coord, &PgTileReq { source, scale, ext }, pq, pairs).await,
                }
            } else {
                match parse_tms_addr(tms_def, zs, xs, y) {
                    Err(r) => r,
                    Ok(_) if format_error(Some(ext)).is_some() => format_error(Some(ext)).unwrap_or_else(not_found),
                    Ok(None) if pq.assets.is_empty() => missing_query_param("assets"),
                    Ok(None) => no_content(),
                    Ok(Some(addr)) => render_non_mercator_tms_tile(ctx, pg, tms_def, addr, &PgTileReq { source, scale, ext }, pq, pairs).await,
                }
            }
        }
        [first, ..] if *first == "feature" || first.starts_with("feature.") => feature_image(ctx, pg, source, rest, body, pq, pairs).await,
        ["bbox", seg] => {
            let Some((bbox, ext)) = parse_bbox4(seg) else {
                return match seg.rsplit_once('.') {
                    Some((numbers, ext)) if parse_bbox4(numbers).is_some() => format_error(Some(ext)).unwrap_or_else(not_found),
                    _ => not_found(),
                };
            };
            let Some(ext) = ext else { return invalid_param("path", "format", "Input should be 'png', 'npy', 'tif', 'tiff', 'jpeg', 'jpg', 'jp2', 'webp' or 'pngraw'"); };
            let size = match part_size_from_query(pairs) { Ok(s) => s, Err(r) => return r };
            let geom = bbox_polygon(bbox);
            part_image(ctx, pg, &PartImageSpec { source, geometry: &geom, searched: None, bbox, mask: None, size, ext: Some(ext) }, pq, pairs).await
        }
        ["bbox", bbox, "assets"] => {
            let Some(([w, s, e, n], None)) = parse_bbox4(bbox) else { return not_found(); };
            let wgs84_box = if pq.coord_crs_3857 {
                let ((w2, s2), (e2, n2)) = (mercator_to_lonlat_deg(w, s), mercator_to_lonlat_deg(e, n));
                Ok([w2, s2, e2, n2])
            } else if let Some(ref crs) = pq.coord_crs {
                crate::http::geo::bbox_to_wgs84([w, s, e, n], Some(crs)).map_err(|err| engine_error(&err))
            } else if let Some(raw) = query_value(pairs, "coord_crs") {
                match crate::http::parse_coord_crs_with_epsg(raw) {
                    Ok((_, 4326)) => Ok([w, s, e, n]),
                    Ok((crs, _)) => crate::http::geo::bbox_to_wgs84([w, s, e, n], Some(&crs)).map_err(|err| engine_error(&err)),
                    Err(_) => Err(invalid_param("query", "coord_crs", format!("Invalid CRS: '{raw}'"))),
                }
            } else {
                Ok([w, s, e, n])
            };
            let (box4, limits) = match (wgs84_box, parse_limits(pairs)) { (Err(r), _) | (_, Err(r)) => return r, (Ok(b), Ok(l)) => (b, l) };
            let size = match part_size_from_query(pairs) {
                Ok(PartSize::Query { max_size: None, width: None, height: None }) | Err(_) => PartSize::Query { max_size: Some(1024), width: None, height: None },
                Ok(size) => size,
            };
            geometry_assets(pg, source, bbox_polygon(box4), limits, pairs, part_grid(size, box4)).await
        }
        ["bbox", seg, dims] => {
            let Some((bbox, None)) = parse_bbox4(seg) else { return not_found(); };
            let (size, ext) = match path_size(dims, pairs) { Ok(p) => p, Err(r) => return r };
            let geom = bbox_polygon(bbox);
            part_image(ctx, pg, &PartImageSpec { source, geometry: &geom, searched: None, bbox, mask: None, size, ext }, pq, pairs).await
        }
        ["statistics"] => mosaic_statistics(ctx, pg, source, body, as_posted, pq, pairs).await,
        ["point", lonlat] => point_values(ctx, pg, source, lonlat, &pq, pairs).await,
        ["point", lonlat, "assets"] => {
            let (lon, lat) = match point_coords(lonlat) { Ok(at) => at, Err(r) => return r };
            let ((lon, lat), mut limits) = match (in_degrees(&pq, pairs, lon, lat), parse_limits(pairs)) { (Err(r), _) | (_, Err(r)) => return r, (Ok(at), Ok(l)) => (at, l) };
            (limits.exitwhenfull, limits.skipcovered) = (false, false);
            geometry_assets(pg, source, json!({ "type": "Point", "coordinates": [lon, lat] }), limits, pairs, None).await
        }
        _ => not_found(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::query::parse_query;
    use http_body_util::BodyExt;

    async fn resp_json(resp: Resp) -> (StatusCode, Value) {
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let body: Value = serde_json::from_slice(&bytes).expect("response body should be valid JSON");
        (status, body)
    }

    #[test]
    fn item_picture_validation_precedes_renderer_selection() {
        for (method, rest) in [
            (Method::GET, &["tiles", "WebMercatorQuad", "0", "0", "0.png"][..]),
            (Method::GET, &["bbox", "0,0,1,1.jpeg"]),
            (Method::POST, &["feature.webp"]),
            (Method::GET, &["preview", "16x16.tif"]),
            (Method::GET, &["preview.npy"]),
        ] {
            for (raw, expected) in [
                ("resampling=max", Some(StatusCode::UNPROCESSABLE_ENTITY)),
                ("resampling=Bilinear", Some(StatusCode::UNPROCESSABLE_ENTITY)),
                ("rescale=p2,p98", Some(StatusCode::BAD_REQUEST)),
                ("rescale=0,", Some(StatusCode::BAD_REQUEST)),
                ("resampling=bilinear&rescale=0,10;20,30", None),
            ] {
                let q = crate::http::query::parse_searches_request(raw);
                assert_eq!(item_path_error(&method, rest, &q.common, &q.pairs).map(|r| r.status()), expected, "{rest:?} {raw}");
            }
        }
    }

    #[test]
    fn item_wmts_validates_embedded_tile_parameters() {
        for (raw, expected) in [
            ("resampling=bogus", Some(StatusCode::BAD_REQUEST)),
            ("rescale=0,", Some(StatusCode::BAD_REQUEST)),
            ("return_mask=maybe", Some(StatusCode::BAD_REQUEST)),
            ("resampling=bilinear&rescale=0,10&return_mask=false", None),
        ] {
            let q = crate::http::query::parse_searches_request(raw);
            assert_eq!(item_path_error(&Method::GET, &["WMTSCapabilities.xml"], &q.common, &q.pairs).map(|r| r.status()), expected, "{raw}");
        }
    }

    #[test]
    fn openapi_paths_contains_expected_pgstac_endpoints() {
        let paths = openapi_paths();
        let obj = paths.as_object().expect("openapi_paths should return a JSON object");
        assert!(obj.contains_key("/searches/register"));
        assert!(obj.contains_key("/searches/list"));
        assert!(obj.contains_key("/searches/{search_id}/info"));
        assert!(obj.contains_key("/collections/{collection_id}/info"));
    }

    #[test]
    fn route_method_classifies_post_get_and_unknown_routes() {
        for post_route in [
            &["statistics"][..],
            &["feature"][..],
            &["feature", "256x256.png"][..],
            &["feature.png"][..],
            &["feature.tif", "extra"][..],
        ] {
            assert_eq!(route_method(post_route), Some(Method::POST), "expected POST for {post_route:?}");
        }

        for get_route in [
            &["info"][..],
            &["WMTSCapabilities.xml"][..],
            &["WebMercatorQuad", "tilejson.json"][..],
            &["WebMercatorQuad", "map.html"][..],
            &["tiles"][..],
            &["tiles", "WebMercatorQuad"][..],
            &["tiles", "WebMercatorQuad", "0", "0", "0"][..],
            &["tiles", "WebMercatorQuad", "0", "0", "0", "assets"][..],
            &["point", "0,0"][..],
            &["point", "0,0", "assets"][..],
            &["bbox", "0,0,1,1.png"][..],
            &["bbox", "0,0,1,1", "256x256.png"][..],
            &["bbox", "0,0,1,1", "assets"][..],
        ] {
            assert_eq!(route_method(get_route), Some(Method::GET), "expected GET for {get_route:?}");
        }

        for unknown in [
            &[][..],
            &["unknown"][..],
            &["tiles", "WebMercatorQuad", "0"][..],
            &["tiles", "WebMercatorQuad", "0", "0"][..],
            &["tiles", "WebMercatorQuad", "0", "0", "0", "other"][..],
            &["point"][..],
            &["point", "0,0", "other"][..],
            &["bbox"][..],
            &["bbox", "0,0,1,1", "256x256", "extra"][..],
            &["statistics", "extra"][..],
            &["features"][..],
            &["WebMercatorQuad", "other.json"][..],
        ] {
            assert_eq!(route_method(unknown), None, "expected None for {unknown:?}");
        }
    }

    #[test]
    fn is_temporal_mosaic_route_matches_data_routes_and_excludes_metadata_and_assets() {
        for temporal in [
            &["tiles", "WebMercatorQuad", "0", "0", "0"][..],
            &["bbox", "0,0,1,1.png"][..],
            &["bbox", "0,0,1,1", "256x256.png"][..],
            &["point", "0,0"][..],
            &["statistics"][..],
            &["feature"][..],
            &["feature", "256x256.png"][..],
            &["feature.png"][..],
        ] {
            assert!(is_temporal_mosaic_route(temporal), "expected temporal=true for {temporal:?}");
        }

        for non_temporal in [
            &["bbox", "0,0,1,1", "assets"][..],
            &["point", "0,0", "assets"][..],
            &["tiles", "WebMercatorQuad", "0", "0", "0", "assets"][..],
            &["tiles"][..],
            &["tiles", "WebMercatorQuad"][..],
            &["info"][..],
            &["WMTSCapabilities.xml"][..],
            &["WebMercatorQuad", "tilejson.json"][..],
            &["WebMercatorQuad", "map.html"][..],
            &["feature.png", "extra"][..],
            &["features"][..],
        ] {
            assert!(!is_temporal_mosaic_route(non_temporal), "expected temporal=false for {non_temporal:?}");
        }
    }

    #[tokio::test]
    async fn check_algorithm_params_handles_unread_json_and_algorithm_errors() {
        let mut pq = parse_query(None);
        assert!(check_algorithm_params(&["tiles", "WebMercatorQuad", "0", "0", "0"], &pq).is_none());

        // Unread JSON on WMTSCapabilities.xml -> 400 Bad Request
        pq.algorithm_params_unread = Some("{not-json".to_string());
        pq.algorithm_error = Some("should be shadowed".to_string());
        let resp = check_algorithm_params(&["WMTSCapabilities.xml"], &pq)
            .expect("WMTS should reject unread algorithm_params");
        let (status, body) = resp_json(resp).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["detail"], "invalid JSON content in algorithm_params");

        // Unread JSON on other routes -> 422 Unprocessable Entity with structured detail
        let resp = check_algorithm_params(&["tiles", "WebMercatorQuad", "0", "0", "0"], &pq)
            .expect("tile route should reject unread algorithm_params");
        let (status, body) = resp_json(resp).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(body["detail"][0]["type"], "value_error");
        assert_eq!(body["detail"][0]["loc"], json!(["query", "algorithm_params"]));
        assert_eq!(body["detail"][0]["input"], "{not-json");

        // Only algorithm_error set -> 400 Bad Request with error message
        pq.algorithm_params_unread = None;
        pq.algorithm_error = Some("unknown algorithm 'nope'".to_string());
        let resp = check_algorithm_params(&["tiles", "WebMercatorQuad", "0", "0", "0"], &pq)
            .expect("algorithm_error should produce 400");
        let (status, body) = resp_json(resp).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["detail"], "unknown algorithm 'nope'");
    }

    #[tokio::test]
    async fn item_path_error_checks_method_path_validation_and_algorithm_params() {
        let pq = parse_query(None);

        // Unknown item route returns None
        assert!(item_path_error(&Method::GET, &["not-a-route"], &pq, &[]).is_none());

        // Valid GET on info returns None
        assert!(item_path_error(&Method::GET, &["info"], &pq, &[]).is_none());

        // Wrong method on GET-only route -> 405 with Allow: GET
        let resp = item_path_error(&Method::POST, &["info"], &pq, &[])
            .expect("POST on info should be 405");
        assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(resp.headers().get("allow").and_then(|v| v.to_str().ok()), Some("GET"));

        // Wrong method on POST-only route -> 405 with Allow: POST
        let resp = item_path_error(&Method::GET, &["feature"], &pq, &[])
            .expect("GET on feature should be 405");
        assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(resp.headers().get("allow").and_then(|v| v.to_str().ok()), Some("POST"));

        // Invalid TMS in tile path -> 422
        let pairs = vec![("assets".to_string(), "visual".to_string())];
        let resp = item_path_error(&Method::GET, &["tiles", "NotATms", "0", "0", "0"], &pq, &pairs)
            .expect("invalid TMS should return param error");
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);

        // Invalid y coordinate in tile path -> 422
        let resp = item_path_error(&Method::GET, &["tiles", "WebMercatorQuad", "0", "0", "bad_y"], &pq, &pairs)
            .expect("invalid y should return param error");
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);

        // Algorithm params error applies to rendering routes, not metadata routes like info
        let mut pq_bad_alg = parse_query(None);
        pq_bad_alg.algorithm_params_unread = Some("{bad".to_string());
        assert!(item_path_error(&Method::GET, &["info"], &pq_bad_alg, &[]).is_none());

        let resp = item_path_error(
            &Method::GET,
            &["tiles", "WebMercatorQuad", "0", "0", "0"],
            &pq_bad_alg,
            &pairs,
        )
        .expect("tile route should check algorithm params");
        let (status, body) = resp_json(resp).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(body["detail"][0]["loc"], json!(["query", "algorithm_params"]));
    }

    #[test]
    fn posted_in_degrees_reprojects_3857_geojson_and_rejects_invalid_json() {
        let merc_point = Bytes::from_static(br#"{"type":"Point","coordinates":[0.0,0.0]}"#);
        let turned = posted_in_degrees(&merc_point).expect("valid 3857 Point should convert");
        let parsed: Value = serde_json::from_slice(&turned).unwrap();
        assert_eq!(parsed["type"], "Point");
        let coords = parsed["coordinates"].as_array().unwrap();
        assert!(coords[0].as_f64().unwrap().abs() < 1e-6);
        assert!(coords[1].as_f64().unwrap().abs() < 1e-6);

        // ~ (10.0 deg E, 10.0 deg N) in EPSG:3857
        let (mx, my) = cogzilla_tiler::deps::proj::mercator::lonlat_deg_to_mercator(10.0, 10.0);
        let feature = Bytes::from(
            json!({
                "type": "Feature",
                "geometry": { "type": "Point", "coordinates": [mx, my] },
                "properties": {}
            })
            .to_string(),
        );
        let turned = posted_in_degrees(&feature).expect("valid 3857 Feature should convert");
        let parsed: Value = serde_json::from_slice(&turned).unwrap();
        let coords = parsed["geometry"]["coordinates"].as_array().unwrap();
        assert!((coords[0].as_f64().unwrap() - 10.0).abs() < 1e-5);
        assert!((coords[1].as_f64().unwrap() - 10.0).abs() < 1e-5);

        // Invalid JSON returns None
        assert!(posted_in_degrees(&Bytes::from_static(b"not json")).is_none());
    }
}
