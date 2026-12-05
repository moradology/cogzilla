use bytes::Bytes;
use cogzilla_tiler::deps::kernel::point_expr::Program;
use cogzilla_pgstac::SearchRecord;
use crate::pgstac_http::item_meta::{ProjGrid, edge_points, item_proj_grid, item_render_json, item_renders, item_route_needs_assets, readable_assets, urlencode_doseq};
use crate::pgstac_http::query_params::error_parameter;
use cogzilla_tiler::deps::proj::{CrsModel, TileCoord, tile_bounds_3857};
use cogzilla_tiler::deps::proj::mercator::lonlat_deg_to_mercator;
use cogzilla_tiler::pgstac_ops::{MAX_BANDS_PER_ITEM, MAX_PART_SIDE, grid_extent_wgs84_mercator, point_expression, resolve_item_bbox_placed};
use crate::engine::EngineError;
use crate::http::Resp;
use crate::http::parsing::{parse_y_scale_ext, percent_decode};
use crate::http::pgstac::{Ctx, db_error, detail, engine_error, json_resp, param_error, placed, placed_as, source_identity};
use crate::http::pgstac::collections::{WmtsSource, tileset, tilesets, wmts};
use crate::http::pgstac::point::point_asset_math;
use crate::http::pgstac::routes::{MosaicRouteReq, item_path_error, mosaic_route};
use crate::http::pgstac::validation::{check_tms, parse_zxy, point_query_error, tile_bounds_error, tileset_format_error};
use crate::http::query::{ParsedQuery, QueryParseError};
use crate::stac::{StacItem, stac_item_from_json};
use hyper::{Method, StatusCode};
use serde_json::{Value, json};
use std::sync::Arc;
use crate::pgstac_http::item_meta::CHECKED_PARAMS as CHECKED;
use crate::pgstac_http::item_meta::{
    check_item_asset_options, filter_item_search_query, fixup_item_json_doc, item_mosaic_item,
    item_renders_list_doc, item_self_href, parse_preview_zero_dims, parse_respelled_headers,
    validate_item_asset_bidx, validate_item_readable_assets,
};

pub(in crate::http) type AssetBidx = Vec<(String, Vec<u16>)>;

pub(in crate::http) fn item_asset_options(rest: &[&str], pairs: &[(String, String)]) -> Result<Option<(AssetBidx, Vec<u16>)>, Resp> {
    check_item_asset_options(rest, pairs).map_err(param_error)
}

fn item_route_reads(method: &Method, rest: &[&str], name: &str) -> bool {
    crate::pgstac_http::item_meta::item_route_reads(*method == Method::POST, rest, name)
}

pub(in crate::http) fn item_passes_over(method: &Method, rest: &[&str], name: &str) -> bool {
    (CHECKED.contains(&name) || matches!(name, "algorithm" | "algorithm_params")) && !item_route_reads(method, rest, name)
}

pub(in crate::http) fn item_passes_over_error(method: &Method, rest: &[&str], e: &QueryParseError) -> bool {
    error_parameter(e).is_some_and(|name| item_passes_over(method, rest, name))
}

pub(in crate::http) enum ItemRoute {
    Stac(Arc<StacItem>, Option<ItemExtent>),
    Done(Resp),
}

#[derive(Debug, Clone, PartialEq)]
pub(in crate::http) struct ItemExtent {
    pub(super) wgs84: [f64; 4],
    pub(super) mercator: Option<[f64; 4]>,
    pub(super) minzoom: i64,
    pub(super) maxzoom: i64,
}

pub(super) fn grid_extent(crs: &CrsModel, grid: ProjGrid) -> ItemExtent {
    let pts = edge_points(grid.bounds);
    let (wgs84, mercator, minzoom, maxzoom) = grid_extent_wgs84_mercator(crs, grid.bounds, grid.width, grid.height, &pts);
    ItemExtent { wgs84, mercator, minzoom, maxzoom }
}

async fn item_extent(ctx: &Ctx<'_>, doc: &Value, item: &StacItem, readable: &[String], pq: &ParsedQuery) -> Result<ItemExtent, Resp> {
    let Some(grid) = item_proj_grid(doc, readable) else {
        let b = item.bbox.unwrap_or([-180.0, -90.0, 180.0, 90.0]);
        let ((x0, y0), (x1, y1)) = (lonlat_deg_to_mercator(b[0], b[1]), lonlat_deg_to_mercator(b[2], b[3]));
        let mercator = [x0, y0, x1, y1].iter().all(|v| v.is_finite()).then_some([x0, y0, x1, y1]);
        return Ok(ItemExtent { wgs84: b, mercator, minzoom: 0, maxzoom: 24 });
    };
    let wanted = pq.assets.first().map(|a| a.split('|').next().unwrap_or(a).to_string());
    let href = match &wanted {
        Some(name) => item.asset_href(name),
        None => readable.iter().find_map(|name| item.asset_href(name)),
    }.ok_or_else(|| detail(StatusCode::NOT_FOUND, "the item has no readable raster asset"))?;
    let crs = async {
        let cog = ctx.engine.store.open_uri(href).await?;
        ctx.engine.get_or_build_crs(&cog)
    }.await.map_err(|e| engine_error(&e))?;
    Ok(grid_extent(&crs, grid))
}

fn respelled(resp: Resp) -> Resp {
    let read = |name: &str| resp.headers().get(name).and_then(|v| v.to_str().ok()).map(str::to_owned);
    let (Some(bbox), Some(crs)) = (read("content-bbox"), read("content-crs")) else { return resp };
    match parse_respelled_headers(&bbox, &crs) {
        Some((bounds, epsg)) => placed(resp, bounds, epsg),
        None => resp,
    }
}

pub(in crate::http) fn item_placed(resp: Resp, sub: &[&str], raw_query: &str) -> Resp {
    if resp.status() != StatusCode::OK { return resp; }
    let asked = |key: &str| {
        raw_query.split('&').rev().filter_map(|p| p.split_once('='))
            .find(|(k, _)| crate::http::query_key(k) == key).map(|(_, v)| crate::http::parsing::percent_decode(v))
    };
    match sub {
        ["tiles", "WebMercatorQuad", z, x, y] => {
            let (Ok(z), Ok(x), Some((y, _, _))) = (z.parse::<u8>(), x.parse::<u32>(), crate::http::parsing::parse_y_scale_ext(y)) else { return resp };
            if z > 30 || u64::from(x.max(y)) >= 1u64 << z { return resp; }
            if asked("buffer").is_some_and(|b| b.parse::<f64>() != Ok(0.0)) { return respelled(resp); }
            let (w, s, e, n) = tile_bounds_3857(TileCoord { z, x, y });
            placed(resp, [w, s, e, n], 3857)
        }
        ["tiles", ..] => respelled(resp),
        ["bbox", seg] | ["bbox", seg, _] => {
            let Some((bbox, _)) = crate::http::parsing::parse_bbox4(seg) else { return resp };
            let (coord_raw, dst_raw) = (asked("coord_crs"), asked("dst_crs"));
            let Some((bounds, drawn_epsg)) = resolve_item_bbox_placed(
                bbox, coord_raw.as_deref(), dst_raw.as_deref(),
                |s| crate::http::parse_coord_crs_with_epsg(s).ok(),
                |b, c| crate::http::geo::bbox_to_wgs84(b, Some(c)).ok(),
                |b, c| crate::http::geo::reproject_wgs84_bounds(b, c).ok(),
            ) else { return resp };
            placed_as(resp, bounds, drawn_epsg, dst_raw.as_deref().or(coord_raw.as_deref()))
        }
        _ => resp,
    }
}

pub(in crate::http) fn item_drawn_placed(resp: Resp, sub: &[&str], drawn: Option<([f64; 4], Option<u16>, bool)>) -> Resp {
    let picture = match sub {
        ["preview", ..] | ["feature", ..] => true,
        [one] => one.starts_with("preview.") || one.starts_with("feature."),
        _ => false,
    };
    match drawn {
        Some((bounds, Some(epsg), crs84)) if picture && bounds.iter().all(|c| c.is_finite()) => {
            placed_as(resp, bounds, epsg, crs84.then_some("CRS84"))
        }
        _ => resp,
    }
}

pub(in crate::http) fn check_item_band_math_names(expression: &str) -> Result<(), EngineError> {
    Program::parse(expression, MAX_BANDS_PER_ITEM).map(|_| ()).map_err(EngineError::BadRequest)
}

pub(in crate::http) fn item_fixup(
    sub: &[&str], extent: Option<&ItemExtent>, pairs: &[(String, String)], body: Bytes, content_type: &'static str,
) -> Result<(Bytes, &'static str), Resp> {
    if let ["tiles", .., last] = sub && last.ends_with(".jpg") && content_type == "image/jpeg" {
        return Ok((body, "image/jpg"));
    }
    if !matches!(sub, ["info" | "info.geojson"] | ["point", _] | [_, "tilejson.json"]) {
        return Ok((body, content_type));
    }
    let Ok(mut doc) = serde_json::from_slice::<Value>(&body) else { return Ok((body, content_type)); };
    let ext_tuple = extent.map(|e| (e.wgs84, e.minzoom, e.maxzoom));
    fixup_item_json_doc(sub, ext_tuple, pairs, &mut doc, point_asset_math, point_expression)
        .map_err(|err| {
            let msg = match err {
                EngineError::BadRequest(msg) => msg,
                other => other.to_string(),
            };
            detail(StatusCode::BAD_REQUEST, msg)
        })?;
    Ok((Bytes::from(doc.to_string()), content_type))
}

pub(in crate::http) fn item_preview_by_query(rest: &[&str], pq: &mut ParsedQuery) -> Option<String> {
    let (w, h, route) = parse_preview_zero_dims(rest, MAX_PART_SIDE)?;
    (pq.width, pq.height) = (w, h);
    Some(route)
}

pub(in crate::http) async fn item_route(
    ctx: &Ctx<'_>, method: &Method, collection: &str, item_id: &str,
    rest: &[&str], pq: &ParsedQuery, body: Option<Bytes>,
) -> ItemRoute {
    use ItemRoute::Done;
    let Some(pg) = ctx.engine.pgstac() else {
        return Done(detail(StatusCode::SERVICE_UNAVAILABLE, "pgSTAC is not configured: set DATABASE_URL, or PGHOST and the other PG* variables"));
    };
    let pairs = ctx.query_pairs;
    if let Some(resp) = item_path_error(method, rest, pq, pairs) { return Done(resp); }
    let base = format!("/collections/{collection}/items/{item_id}");
    let (collection, item_id) = (percent_decode(collection), percent_decode(item_id));
    let doc = match pg.get_item_cached(&collection, &item_id).await {
        Ok(Some(doc)) => doc,
        Ok(None) => return Done(detail(StatusCode::NOT_FOUND, format!("No item '{item_id}' found in '{collection}' collection"))),
        Err(e) => return Done(db_error(&e)),
    };
    let (readable, self_href) = (readable_assets(&doc), item_self_href(&doc));
    let mut item = stac_item_from_json(&doc, self_href);
    for name in &readable {
        if !item.assets.contains_key(name)
            && let Some(href) = doc["assets"][name]["href"].as_str().filter(|h| !h.is_empty())
        {
            item.assets.insert(name.clone(), crate::stac::StacAssetMeta::cog(crate::stac::resolve_href(self_href, href)));
        }
    }
    if self_href.is_empty() {
        item.assets.retain(|name, _| doc["assets"][name]["href"].as_str().is_some_and(|h| h.contains("://") || h.starts_with('/')));
    }
    if let Err(e) = cogzilla_tiler::stac::validate_stac_item_hrefs(&item, self_href) {
        return Done(engine_error(&EngineError::from(e)));
    }
    let (item, get) = (Arc::new(item), *method == Method::GET);

    match rest {
        ["assets"] if get => return Done(json_resp(StatusCode::OK, &json!(readable))),
        ["renders"] if get => return Done(json_resp(StatusCode::OK, &item_renders_list_doc(ctx.host, &base, &item_id, &doc))),
        ["renders", render_id] if get => {
            let wanted = percent_decode(render_id);
            return Done(match item_renders(&doc).iter().find(|r| r.name == wanted) {
                Some(r) => json_resp(StatusCode::OK, &item_render_json(ctx.host, &base, &item_id, r)),
                None => detail(StatusCode::NOT_FOUND, "Render not found"),
            });
        }
        ["WMTSCapabilities.xml"] if get => {
            let extent = match item_extent(ctx, &doc, &item, &readable, pq).await { Ok(e) => e, Err(r) => return Done(r) };
            let source = WmtsSource {
                title: "TiTiler", bounds: extent.wgs84, minzoom: extent.minzoom, maxzoom: extent.maxzoom,
                default_layers: item_renders(&doc).into_iter().filter(|r| r.valid).map(|r| (r.name, urlencode_doseq(&r.params))).collect(),
            };
            return Done(wmts(ctx, &base, source, pairs));
        }
        ["tiles"] | ["tiles", _] if get => {
            if let ["tiles", tms] = rest && let Err(r) = check_tms(tms) { return Done(r); }
            if let Some(r) = tileset_format_error(pairs) { return Done(r); }
            let extent = match item_extent(ctx, &doc, &item, &readable, pq).await { Ok(e) => e, Err(r) => return Done(r) };
            let metadata = json!({ "bounds": extent.wgs84, "minzoom": extent.minzoom, "maxzoom": extent.maxzoom });
            return Done(match rest {
                ["tiles", tms] => tileset(ctx, &base, &metadata, tms, pairs),
                _ => tilesets(ctx, &base, &metadata, pairs),
            });
        }
        _ => {}
    }

    if let (["tiles", _, _, _, _] | [_, "tilejson.json" | "map.html"], Some(resp)) = (rest, tile_bounds_error(pairs)) { return Done(resp); }
    if let (["point", _], Some(resp)) = (rest, point_query_error(pairs)) { return Done(resp); }
    if item_route_needs_assets(rest) {
        if let Err(e) = validate_item_asset_bidx(pairs, &readable) { return Done(param_error(e)); }
        if let Err(e) = validate_item_readable_assets(&pq.assets, &readable) { return Done(param_error(e)); }
    }
    let extent = if matches!(rest, ["info.geojson"] | ["tiles", _, _, _, _] | [_, "tilejson.json"]) {
        match item_extent(ctx, &doc, &item, &readable, pq).await { Ok(e) => Some(e), Err(r) => return Done(r) }
    } else { None };
    if let (["tiles", "WebMercatorQuad", zs, xs, ys], Some(m)) = (rest, extent.as_ref().and_then(|e| e.mercator))
        && let Some((y, _, _)) = parse_y_scale_ext(ys)
        && let Ok(Some(tile)) = parse_zxy(zs, xs, y)
    {
        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
        if !(min_x < m[2] && max_x > m[0] && max_y > m[1] && min_y < m[3]) {
            return Done(detail(StatusCode::NOT_FOUND, format!("Tile(x={}, y={}, z={}) is outside bounds", tile.x, tile.y, tile.z)));
        }
    }
    if (get && item_picture_by_asset(rest, pairs)) || (*method == Method::POST && rest == ["statistics"]) {
        if let ["tiles", _, zs, xs, ys] = rest
            && let (Ok(z), Ok(x), Some((y, _, _))) = (zs.parse::<u32>(), xs.parse::<u64>(), crate::http::parsing::parse_y_scale_ext(ys))
            && (z > 30 || x >= (1u64 << z) || u64::from(y) >= (1u64 << z))
        {
            return Done(detail(StatusCode::NOT_FOUND, format!("Tile(x={x}, y={y}, z={z}) is outside bounds")));
        }
        let identity = source_identity(&(&collection, &item_id, &item.assets));
        let only = Arc::new(vec![item_mosaic_item(&collection, &item_id, &doc, &readable, self_href)]);
        let rec = SearchRecord {
            hash: format!("item-{identity:016x}"), search: Value::Null,
            where_clause: None, orderby: None, lastused: None, usecount: None, metadata: Value::Null,
        };
        let ctx = Ctx { only: Some(&only), ..*ctx };
        let query = filter_item_search_query(ctx.raw_query, *method == Method::POST, rest, |k| crate::http::query_key(k).into_owned());
        let filtered = crate::http::query::parse_searches_request(&query);
        return Done(Box::pin(mosaic_route(&ctx, pg, &MosaicRouteReq { base: &base, source: crate::http::pgstac::MosaicSource::Ephemeral(&rec), rest, body: body.as_ref() }, filtered.common, &filtered.pairs)).await);
    }
    ItemRoute::Stac(item, extent)
}

#[cfg(test)]
pub(super) fn without_search_options(raw_query: &str) -> String {
    crate::pgstac_http::item_meta::without_search_options(raw_query, |k| crate::http::query_key(k).into_owned())
}

pub(super) fn item_picture_by_asset(rest: &[&str], pairs: &[(String, String)]) -> bool {
    crate::pgstac_http::item_meta::is_item_picture_by_asset(
        rest, pairs,
        |seg| matches!(crate::http::parsing::parse_bbox4(seg), Some((_, Some(_)))),
        |dims| matches!(crate::http::parsing::parse_wxh_ext(dims), Ok((_, _, Some(_)))),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::TileEngine;
    use crate::http::RespBody;
    use crate::http::pgstac::query_pairs;
    use crate::http::query::parse_query;
    use http_body_util::{BodyExt, Full};
    use hyper::Response;
    use hyper::header::HeaderValue;

    fn ok_resp() -> Resp {
        Response::new(RespBody::Full(Full::new(Bytes::from_static(b"ok"))))
    }

    async fn resp_json(resp: Resp) -> (StatusCode, Value) {
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let body: Value = serde_json::from_slice(&bytes).expect("valid JSON error response");
        (status, body)
    }

    #[tokio::test]
    async fn item_asset_options_handles_empty_bidx_and_unsupported_per_asset_expression() {
        // Preview/statistics routes bypass per-asset option parsing.
        assert_eq!(item_asset_options(&["preview"], &query_pairs("assets=red|bidx=1")).unwrap(), None);
        assert_eq!(item_asset_options(&["statistics"], &query_pairs("assets=red|bidx=1")).unwrap(), None);

        // Plain asset list with no per-asset bidx/expression yields None.
        assert_eq!(
            item_asset_options(&["tiles", "WebMercatorQuad", "0", "0", "0"], &query_pairs("assets=red")).unwrap(),
            None
        );

        // Per-asset bidx is extracted alongside top-level bidx.
        let parsed = item_asset_options(
            &["tiles", "WebMercatorQuad", "0", "0", "0"],
            &query_pairs("assets=red|bidx=1,2&bidx=3"),
        )
        .unwrap()
        .expect("expected parsed asset options");
        assert_eq!(parsed.0, vec![("red".to_string(), vec![1, 2])]);
        assert_eq!(parsed.1, vec![3]);

        // Per-asset expression is rejected on non-point routes with 400.
        let err_resp = item_asset_options(
            &["tiles", "WebMercatorQuad", "0", "0", "0"],
            &query_pairs("assets=red|expression=b1*2"),
        )
        .unwrap_err();
        let (status, body) = resp_json(err_resp).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(body["detail"].as_str().unwrap_or("").contains("not supported on this item route"));
    }

    #[test]
    fn item_passes_over_and_passes_over_error_respect_route_param_usage() {
        // Checked / algorithm params are passed over on metadata routes that ignore them.
        assert!(item_passes_over(&Method::GET, &["assets"], "nodata"));
        assert!(item_passes_over(&Method::GET, &["assets"], "buffer"));
        assert!(item_passes_over(&Method::GET, &["assets"], "algorithm"));
        assert!(item_passes_over(&Method::GET, &["assets"], "algorithm_params"));
        // Unchecked params are never passed over.
        assert!(!item_passes_over(&Method::GET, &["assets"], "completely_unknown_param"));
        // Tile routes read nodata, buffer, and algorithm, so they are NOT passed over.
        assert!(!item_passes_over(&Method::GET, &["tiles", "WebMercatorQuad", "0", "0", "0"], "nodata"));
        assert!(!item_passes_over(&Method::GET, &["tiles", "WebMercatorQuad", "0", "0", "0"], "buffer"));
        assert!(!item_passes_over(&Method::GET, &["tiles", "WebMercatorQuad", "0", "0", "0"], "algorithm"));

        // Exercise item_passes_over_error via real QueryParseError produced by parse_query.
        let pq = parse_query(Some("nodata=not_a_number"));
        let err = pq.errors.first().expect("expected parse error for bad nodata");
        assert!(item_passes_over_error(&Method::GET, &["assets"], err));
        assert!(!item_passes_over_error(&Method::GET, &["tiles", "WebMercatorQuad", "0", "0", "0"], err));
    }

    #[test]
    fn grid_extent_computes_wgs84_mercator_and_zoom_bounds() {
        let crs = CrsModel::from_epsg(3857).expect("EPSG:3857 CrsModel");
        let grid = ProjGrid {
            bounds: [-100_000.0, -100_000.0, 100_000.0, 100_000.0],
            width: 512.0,
            height: 512.0,
        };
        let ext = grid_extent(&crs, grid);
        assert!(ext.wgs84[0] < ext.wgs84[2] && ext.wgs84[1] < ext.wgs84[3]);
        assert!(ext.wgs84[0] > -2.0 && ext.wgs84[2] < 2.0);
        let merc = ext.mercator.expect("finite mercator bounds");
        assert!((merc[0] - (-100_000.0)).abs() < 1.0);
        assert!((merc[2] - 100_000.0).abs() < 1.0);
        assert!(ext.minzoom >= 0 && ext.minzoom <= ext.maxzoom);
    }

    #[test]
    fn respelled_rewrites_valid_geo_headers_and_leaves_missing_or_invalid_untouched() {
        // Missing headers -> untouched.
        let plain = respelled(ok_resp());
        assert!(plain.headers().get("content-bbox").is_none());
        assert!(plain.headers().get("content-crs").is_none());

        // Valid headers -> respelled via placed().
        let mut r = ok_resp();
        r.headers_mut().insert("content-bbox", HeaderValue::from_static("0, 1, 2, 3"));
        r.headers_mut().insert(
            "content-crs",
            HeaderValue::from_static("<http://www.opengis.net/def/crs/EPSG/0/4326>"),
        );
        let out = respelled(r);
        assert!(out.headers().get("content-bbox").is_some());
        assert_eq!(
            out.headers().get("content-crs").and_then(|v| v.to_str().ok()),
            Some("<http://www.opengis.net/def/crs/EPSG/0/4326>")
        );

        // Invalid bbox -> returned unchanged.
        let mut bad = ok_resp();
        bad.headers_mut().insert("content-bbox", HeaderValue::from_static("not,a,bbox"));
        bad.headers_mut().insert(
            "content-crs",
            HeaderValue::from_static("<http://www.opengis.net/def/crs/EPSG/0/4326>"),
        );
        let out_bad = respelled(bad);
        assert_eq!(
            out_bad.headers().get("content-bbox").and_then(|v| v.to_str().ok()),
            Some("not,a,bbox")
        );
    }

    #[test]
    fn item_placed_attaches_headers_for_tiles_and_bbox_and_skips_errors() {
        // Non-200 status is returned unchanged.
        let mut not_found = ok_resp();
        *not_found.status_mut() = StatusCode::NOT_FOUND;
        let out = item_placed(not_found, &["tiles", "WebMercatorQuad", "0", "0", "0.png"], "");
        assert!(out.headers().get("content-bbox").is_none());

        // Valid WebMercatorQuad tile -> EPSG:3857 headers.
        let out = item_placed(ok_resp(), &["tiles", "WebMercatorQuad", "0", "0", "0.png"], "");
        assert!(out.headers().get("content-bbox").is_some());
        assert_eq!(
            out.headers().get("content-crs").and_then(|v| v.to_str().ok()),
            Some("<http://www.opengis.net/def/crs/EPSG/0/3857>")
        );

        // buffer=0 still computes exact tile bounds.
        let out_b0 = item_placed(ok_resp(), &["tiles", "WebMercatorQuad", "0", "0", "0.png"], "buffer=0");
        assert!(out_b0.headers().get("content-bbox").is_some());

        // Non-zero buffer delegates to respelled() (which is a no-op when headers are absent).
        let out_b1 = item_placed(ok_resp(), &["tiles", "WebMercatorQuad", "0", "0", "0.png"], "buffer=2");
        assert!(out_b1.headers().get("content-bbox").is_none());

        // Out-of-range zoom or x/y is ignored.
        let out_oob = item_placed(ok_resp(), &["tiles", "WebMercatorQuad", "1", "2", "0.png"], "");
        assert!(out_oob.headers().get("content-bbox").is_none());
        let out_z31 = item_placed(ok_resp(), &["tiles", "WebMercatorQuad", "31", "0", "0.png"], "");
        assert!(out_z31.headers().get("content-bbox").is_none());

        // Non-WebMercatorQuad tiles route delegates to respelled().
        let mut crs84_tile = ok_resp();
        crs84_tile.headers_mut().insert("content-bbox", HeaderValue::from_static("-180,-90,0,90"));
        crs84_tile.headers_mut().insert(
            "content-crs",
            HeaderValue::from_static("<http://www.opengis.net/def/crs/OGC/0/CRS84>"),
        );
        let out_other = item_placed(crs84_tile, &["tiles", "WorldCRS84Quad", "0", "0", "0.png"], "");
        assert!(out_other.headers().get("content-bbox").is_some());

        // Bbox route attaches EPSG:4326 by default and honors dst_crs=EPSG:3857.
        let out_bbox = item_placed(ok_resp(), &["bbox", "-10,-5,10,5.png"], "");
        assert!(out_bbox.headers().get("content-bbox").is_some());
        assert_eq!(
            out_bbox.headers().get("content-crs").and_then(|v| v.to_str().ok()),
            Some("<http://www.opengis.net/def/crs/EPSG/0/4326>")
        );

        let out_bbox_3857 = item_placed(
            ok_resp(),
            &["bbox", "-10,-5,10,5", "128x128.png"],
            "dst_crs=EPSG:3857",
        );
        assert!(out_bbox_3857.headers().get("content-bbox").is_some());
        assert_eq!(
            out_bbox_3857.headers().get("content-crs").and_then(|v| v.to_str().ok()),
            Some("<http://www.opengis.net/def/crs/EPSG/0/3857>")
        );

        // Invalid bbox segment and non-spatial route leave response unchanged.
        assert!(item_placed(ok_resp(), &["bbox", "bad"], "").headers().get("content-bbox").is_none());
        assert!(item_placed(ok_resp(), &["info"], "").headers().get("content-bbox").is_none());
    }

    #[test]
    fn item_drawn_placed_applies_only_to_picture_routes_with_finite_bounds() {
        let valid = Some(([-10.0, -5.0, 10.0, 5.0], Some(4326), false));
        for sub in [
            &["preview"][..],
            &["preview", "256x256.png"][..],
            &["preview.png"][..],
            &["feature"][..],
            &["feature.png"][..],
            &["feature", "256x256.png"][..],
        ] {
            let out = item_drawn_placed(ok_resp(), sub, valid);
            assert!(out.headers().get("content-bbox").is_some(), "expected headers for {sub:?}");
            assert_eq!(
                out.headers().get("content-crs").and_then(|v| v.to_str().ok()),
                Some("<http://www.opengis.net/def/crs/EPSG/0/4326>")
            );
        }

        // crs84=true emits OGC CRS84 URI.
        let out_crs84 = item_drawn_placed(ok_resp(), &["preview.png"], Some(([-1.0, -1.0, 1.0, 1.0], Some(4326), true)));
        assert_eq!(
            out_crs84.headers().get("content-crs").and_then(|v| v.to_str().ok()),
            Some("<http://www.opengis.net/def/crs/OGC/0/CRS84>")
        );

        // Non-picture route, missing epsg, None, or non-finite bounds are untouched.
        assert!(item_drawn_placed(ok_resp(), &["info"], valid).headers().get("content-bbox").is_none());
        assert!(item_drawn_placed(ok_resp(), &["preview"], None).headers().get("content-bbox").is_none());
        assert!(
            item_drawn_placed(ok_resp(), &["preview"], Some(([0.0, 0.0, 1.0, 1.0], None, false)))
                .headers()
                .get("content-bbox")
                .is_none()
        );
        assert!(
            item_drawn_placed(ok_resp(), &["preview"], Some(([f64::NAN, 0.0, 1.0, 1.0], Some(4326), false)))
                .headers()
                .get("content-bbox")
                .is_none()
        );
    }

    #[test]
    fn check_item_band_math_names_accepts_valid_and_rejects_invalid_expressions() {
        assert!(check_item_band_math_names("b1").is_ok());
        assert!(check_item_band_math_names("(b1-b2)/(b1+b2)").is_ok());

        for bad in ["", "b0", "foo+bar", "b1+"] {
            let err = check_item_band_math_names(bad).unwrap_err();
            assert!(
                matches!(err, EngineError::BadRequest(_)),
                "expected BadRequest for {bad:?}, got {err:?}"
            );
        }
    }

    #[tokio::test]
    async fn item_fixup_rewrites_jpg_content_type_tilejson_extent_and_reports_bad_point_expr() {
        // .jpg tile with image/jpeg is respelled to image/jpg.
        let (body, ct) = item_fixup(
            &["tiles", "WebMercatorQuad", "0", "0", "0.jpg"],
            None,
            &[],
            Bytes::from_static(b"jpegbytes"),
            "image/jpeg",
        )
        .unwrap();
        assert_eq!(body, Bytes::from_static(b"jpegbytes"));
        assert_eq!(ct, "image/jpg");

        // .png tile or non-fixup route is untouched.
        let (_, ct_png) = item_fixup(
            &["tiles", "WebMercatorQuad", "0", "0", "0.png"],
            None,
            &[],
            Bytes::from_static(b"pngbytes"),
            "image/png",
        )
        .unwrap();
        assert_eq!(ct_png, "image/png");

        // Invalid JSON on info route is passed through untouched.
        let (raw, ct_raw) = item_fixup(&["info"], None, &[], Bytes::from_static(b"not json"), "application/json").unwrap();
        assert_eq!(raw, Bytes::from_static(b"not json"));
        assert_eq!(ct_raw, "application/json");

        // tilejson.json applies ItemExtent bounds/minzoom/maxzoom.
        let extent = ItemExtent {
            wgs84: [-10.0, -5.0, 10.0, 5.0],
            mercator: None,
            minzoom: 3,
            maxzoom: 12,
        };
        let tj_in = Bytes::from(json!({"tilejson": "2.2.0", "bounds": [0, 0, 1, 1], "minzoom": 0, "maxzoom": 24}).to_string());
        let (tj_out, _) = item_fixup(
            &["WebMercatorQuad", "tilejson.json"],
            Some(&extent),
            &[],
            tj_in,
            "application/json",
        )
        .unwrap();
        let tj_doc: Value = serde_json::from_slice(&tj_out).unwrap();
        assert_eq!(tj_doc["bounds"], json!([-10.0, -5.0, 10.0, 5.0]));
        assert_eq!(tj_doc["minzoom"], json!(3));
        assert_eq!(tj_doc["maxzoom"], json!(12));

        // Invalid expression on point route returns 400 BadRequest Resp.
        let pt_in = Bytes::from(json!({"coordinates": [0.0, 0.0], "values": [1.0], "band_names": ["red_b1"]}).to_string());
        let err_resp = item_fixup(
            &["point", "0,0"],
            None,
            &query_pairs("expression=invalid_syntax+"),
            pt_in,
            "application/json",
        )
        .unwrap_err();
        let (status, _) = resp_json(err_resp).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    #[test]
    fn item_preview_by_query_handles_zero_dims_and_rejects_nonzero_or_oversized() {
        let mut pq = parse_query(None);
        assert_eq!(
            item_preview_by_query(&["preview", "0x256.png"], &mut pq),
            Some("preview.png".to_string())
        );
        assert_eq!(pq.width, None);
        assert_eq!(pq.height, Some(256));

        let mut pq2 = parse_query(None);
        assert_eq!(
            item_preview_by_query(&["preview", "512x0.jpg"], &mut pq2),
            Some("preview.jpg".to_string())
        );
        assert_eq!(pq2.width, Some(512));
        assert_eq!(pq2.height, None);

        // Both non-zero or non-preview route -> None.
        let mut pq3 = parse_query(None);
        assert_eq!(item_preview_by_query(&["preview", "256x256.png"], &mut pq3), None);
        assert_eq!(item_preview_by_query(&["info"], &mut pq3), None);
    }

    #[test]
    fn without_search_options_and_item_picture_by_asset_behave_as_expected() {
        // Strips mosaic search options and orphan algorithm_params when algorithm is absent.
        let stripped = without_search_options(
            "assets=red&pixel_selection=first&items_limit=10&scan_limit=50&time_limit=5&exitwhenfull=false&skipcovered=false&algorithm_params=%7B%7D&rescale=0,255",
        );
        assert!(stripped.contains("assets=red"));
        assert!(stripped.contains("rescale=0,255"));
        assert!(!stripped.contains("pixel_selection="));
        assert!(!stripped.contains("items_limit="));
        assert!(!stripped.contains("scan_limit="));
        assert!(!stripped.contains("time_limit="));
        assert!(!stripped.contains("exitwhenfull="));
        assert!(!stripped.contains("skipcovered="));
        assert!(!stripped.contains("algorithm_params="));

        // Keeps algorithm_params when algorithm= is present.
        let with_algo = without_search_options("algorithm=hillshade&algorithm_params=%7B%7D&scan_limit=10");
        assert!(with_algo.contains("algorithm=hillshade"));
        assert!(with_algo.contains("algorithm_params="));
        assert!(!with_algo.contains("scan_limit="));

        // Picture route with .tif/.npy format or multi-asset per-asset bidx triggers item_picture_by_asset.
        let pairs_multi = query_pairs("assets=red|bidx=1&assets=green");
        assert!(item_picture_by_asset(&["tiles", "WebMercatorQuad", "0", "0", "0.png"], &pairs_multi));
        assert!(item_picture_by_asset(&["tiles", "WebMercatorQuad", "0", "0", "0.tif"], &[]));
        assert!(item_picture_by_asset(&["bbox", "0,0,1,1.npy"], &[]));
        assert!(!item_picture_by_asset(&["tiles", "WebMercatorQuad", "0", "0", "0.png"], &query_pairs("assets=red")));
        assert!(!item_picture_by_asset(&["info"], &pairs_multi));
    }

    #[tokio::test]
    async fn item_route_returns_503_when_pgstac_is_not_configured() {
        let engine = Arc::new(TileEngine::new(1024 * 1024));
        let ctx = Ctx {
            engine: &engine,
            path: "/collections/col/items/item-1/assets",
            host: "http://localhost:8080",
            forwarded_prefix: "",
            raw_query: "",
            query_pairs: &[],
            if_none_match: None,
            only: None,
        };
        let pq = parse_query(None);
        let res = item_route(&ctx, &Method::GET, "col", "item-1", &["assets"], &pq, None).await;
        let ItemRoute::Done(resp) = res else {
            panic!("expected ItemRoute::Done(503) when pgstac is not configured");
        };
        let (status, body) = resp_json(resp).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(body["detail"].as_str().unwrap_or("").contains("pgSTAC is not configured"));
    }
}
