use crate::http::Resp;
use crate::http::parsing::{parse_y_scale_ext, percent_decode};
use crate::http::pgstac::collections::{WmtsSource, tileset, tilesets, wmts};
use crate::http::pgstac::point::point_asset_math;
use crate::http::pgstac::routes::{MosaicRouteReq, item_path_error, mosaic_route};
use crate::http::pgstac::validation::{
    check_tms, parse_zxy, point_query_error, tile_bounds_error, tileset_format_error,
};
use crate::http::pgstac::{
    Ctx, db_error, detail, engine_error, json_resp, param_error, placed, placed_as, source_identity,
};
use crate::http::query::{ParsedQuery, QueryParseError};
use crate::pgstac_http::item_meta::CHECKED_PARAMS as CHECKED;
use crate::pgstac_http::item_meta::{
    ProjGrid, edge_points, item_proj_grid, item_render_json, item_renders, item_route_needs_assets,
    readable_assets, urlencode_doseq,
};
use crate::pgstac_http::item_meta::{
    check_item_asset_options, filter_item_search_query, fixup_item_json_doc, item_mosaic_item,
    item_renders_list_doc, item_self_href, parse_preview_zero_dims, parse_respelled_headers,
    validate_item_asset_bidx, validate_item_readable_assets,
};
use crate::pgstac_http::query_params::error_parameter;
use crate::stac::{StacItem, stac_item_from_json};
use bytes::Bytes;
use cogzilla_pgstac::SearchRecord;
use cogzilla_tiler::PointExprProgram as Program;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::lonlat_deg_to_mercator;
use cogzilla_tiler::pgstac_ops::{
    MAX_BANDS_PER_ITEM, MAX_PART_SIDE, grid_extent_wgs84_mercator, point_expression,
    resolve_item_bbox_placed,
};
use cogzilla_tiler::{CrsModel, TileCoord, tile_bounds_3857};
use hyper::{Method, StatusCode};
use serde_json::{Value, json};
use std::sync::Arc;

pub(in crate::http) type AssetBidx = Vec<(String, Vec<u16>)>;

pub(in crate::http) fn item_asset_options(
    rest: &[&str],
    pairs: &[(String, String)],
) -> Result<Option<(AssetBidx, Vec<u16>)>, Resp> {
    check_item_asset_options(rest, pairs).map_err(param_error)
}

pub(in crate::http) fn prepare_item_assets(
    rest: &[&str],
    pairs: &[(String, String)],
    pq: &mut ParsedQuery,
    item: &StacItem,
) -> Result<(), Resp> {
    if let Some((per_asset, own)) = item_asset_options(rest, pairs)? {
        // Point math needs the individual slots until STAC has bound their names.
        if matches!(rest, ["point", _]) && super::asset_math_asked(pairs) {
            return Ok(());
        }
        pq.bidx = own;
        pq.asset_bidx = per_asset;
        crate::http::stac::helpers::bind_stac_band_names(pq, item).map_err(|e| engine_error(&e))?;
        pq.forget_asset_entries();
    }
    Ok(())
}

fn item_route_reads(method: &Method, rest: &[&str], name: &str) -> bool {
    crate::pgstac_http::item_meta::item_route_reads(*method == Method::POST, rest, name)
}

pub(in crate::http) fn item_passes_over(method: &Method, rest: &[&str], name: &str) -> bool {
    (CHECKED.contains(&name) || matches!(name, "algorithm" | "algorithm_params"))
        && !item_route_reads(method, rest, name)
}

pub(in crate::http) fn item_passes_over_error(
    method: &Method,
    rest: &[&str],
    e: &QueryParseError,
) -> bool {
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
    let (wgs84, mercator, minzoom, maxzoom) =
        grid_extent_wgs84_mercator(crs, grid.bounds, grid.width, grid.height, &pts);
    ItemExtent {
        wgs84,
        mercator,
        minzoom,
        maxzoom,
    }
}

async fn item_extent(
    ctx: &Ctx<'_>,
    doc: &Value,
    item: &StacItem,
    readable: &[String],
    pq: &ParsedQuery,
) -> Result<ItemExtent, Resp> {
    let Some(grid) = item_proj_grid(doc, readable) else {
        let b = item.bbox.unwrap_or([-180.0, -90.0, 180.0, 90.0]);
        let ((x0, y0), (x1, y1)) = (
            lonlat_deg_to_mercator(b[0], b[1]),
            lonlat_deg_to_mercator(b[2], b[3]),
        );
        let mercator = [x0, y0, x1, y1]
            .iter()
            .all(|v| v.is_finite())
            .then_some([x0, y0, x1, y1]);
        return Ok(ItemExtent {
            wgs84: b,
            mercator,
            minzoom: 0,
            maxzoom: 24,
        });
    };
    let wanted = pq
        .assets
        .first()
        .map(|a| a.split('|').next().unwrap_or(a).to_string());
    let href = match &wanted {
        Some(name) => item.asset_href(name),
        None => readable.iter().find_map(|name| item.asset_href(name)),
    }
    .ok_or_else(|| {
        detail(
            StatusCode::NOT_FOUND,
            "the item has no readable raster asset",
        )
    })?;
    let crs = async {
        let cog = ctx.engine.store.open_uri(href).await?;
        ctx.engine.tiler.prepare_grids(&cog).await;
        ctx.engine.get_or_build_crs(&cog)
    }
    .await
    .map_err(|e| engine_error(&e))?;
    Ok(grid_extent(&crs, grid))
}

fn respelled(resp: Resp) -> Resp {
    let read = |name: &str| {
        resp.headers()
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned)
    };
    let (Some(bbox), Some(crs)) = (read("content-bbox"), read("content-crs")) else {
        return resp;
    };
    match parse_respelled_headers(&bbox, &crs) {
        Some((bounds, epsg)) => placed(resp, bounds, epsg),
        None => resp,
    }
}

pub(in crate::http) fn item_placed(resp: Resp, sub: &[&str], raw_query: &str) -> Resp {
    if resp.status() != StatusCode::OK {
        return resp;
    }
    let asked = |key: &str| {
        raw_query
            .split('&')
            .rev()
            .filter_map(|p| p.split_once('='))
            .find(|(k, _)| crate::http::query_key(k) == key)
            .map(|(_, v)| crate::http::parsing::percent_decode(v))
    };
    match sub {
        ["tiles", "WebMercatorQuad", z, x, y] => {
            let (Ok(z), Ok(x), Some((y, _, _))) = (
                z.parse::<u8>(),
                x.parse::<u32>(),
                crate::http::parsing::parse_y_scale_ext(y),
            ) else {
                return resp;
            };
            if z > 30 || u64::from(x.max(y)) >= 1u64 << z {
                return resp;
            }
            if asked("buffer").is_some_and(|b| b.parse::<f64>() != Ok(0.0)) {
                return respelled(resp);
            }
            let [w, s, e, n] = tile_bounds_3857(TileCoord::new(z, x, y)).to_array();
            placed(resp, [w, s, e, n], 3857)
        }
        ["tiles", ..] => respelled(resp),
        ["bbox", seg] | ["bbox", seg, _] => {
            let Some((bbox, _)) = crate::http::parsing::parse_bbox4(seg) else {
                return resp;
            };
            let (coord_raw, dst_raw) = (asked("coord_crs"), asked("dst_crs"));
            let Some((bounds, drawn_epsg)) = resolve_item_bbox_placed(
                bbox,
                coord_raw.as_deref(),
                dst_raw.as_deref(),
                |s| {
                    crate::http::parse_coord_crs_with_epsg(s)
                        .ok()
                        .and_then(|(c, e)| Some((c, u16::try_from(e).ok()?)))
                },
                |b, c| crate::http::geo::bbox_to_wgs84(b, Some(c)).ok(),
                |b, c| crate::http::geo::reproject_wgs84_bounds(b, c).ok(),
            ) else {
                return resp;
            };
            placed_as(
                resp,
                bounds,
                drawn_epsg,
                dst_raw.as_deref().or(coord_raw.as_deref()),
            )
        }
        _ => resp,
    }
}

pub(in crate::http) fn item_drawn_placed(
    resp: Resp,
    sub: &[&str],
    drawn: Option<([f64; 4], Option<u16>, bool)>,
) -> Resp {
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

pub(in crate::http) fn check_item_band_math_names(expression: &str) -> Result<(), TilerError> {
    Program::compile(expression, MAX_BANDS_PER_ITEM)
        .map(|_| ())
        .map_err(|e| TilerError::BadRequest(e.to_string()))
}

pub(in crate::http) fn item_fixup(
    sub: &[&str],
    extent: Option<&ItemExtent>,
    pairs: &[(String, String)],
    body: Bytes,
    content_type: &'static str,
) -> Result<(Bytes, &'static str), Resp> {
    if let ["tiles", .., last] = sub
        && last.ends_with(".jpg")
        && content_type == "image/jpeg"
    {
        return Ok((body, "image/jpg"));
    }
    if !matches!(
        sub,
        ["info" | "info.geojson"] | ["point", _] | [_, "tilejson.json"]
    ) {
        return Ok((body, content_type));
    }
    let Ok(mut doc) = serde_json::from_slice::<Value>(&body) else {
        return Ok((body, content_type));
    };
    let ext_tuple = extent.map(|e| (e.wgs84, e.minzoom, e.maxzoom));
    fixup_item_json_doc(
        sub,
        ext_tuple,
        pairs,
        &mut doc,
        point_asset_math,
        point_expression,
    )
    .map_err(|err| {
        let msg = match err {
            TilerError::BadRequest(msg) => msg,
            other => other.to_string(),
        };
        detail(StatusCode::BAD_REQUEST, msg)
    })?;
    Ok((Bytes::from(doc.to_string()), content_type))
}

pub(in crate::http) fn item_preview_by_query(
    rest: &[&str],
    pq: &mut ParsedQuery,
) -> Option<String> {
    let (w, h, route) = parse_preview_zero_dims(rest, MAX_PART_SIDE)?;
    (pq.width, pq.height) = (w, h);
    Some(route)
}

pub(in crate::http) async fn item_route(
    ctx: &Ctx<'_>,
    method: &Method,
    collection: &str,
    item_id: &str,
    rest: &[&str],
    pq: &ParsedQuery,
    body: Option<Bytes>,
) -> ItemRoute {
    use ItemRoute::Done;
    let Some(pg) = ctx.engine.pgstac() else {
        return Done(detail(
            StatusCode::SERVICE_UNAVAILABLE,
            "pgSTAC is not configured: set DATABASE_URL, or PGHOST and the other PG* variables",
        ));
    };
    let pairs = ctx.query_pairs;
    if let Some(resp) = item_path_error(method, rest, pq, pairs) {
        return Done(resp);
    }
    let base = format!("/collections/{collection}/items/{item_id}");
    let (collection, item_id) = (percent_decode(collection), percent_decode(item_id));
    let doc = match pg.get_item_cached(&collection, &item_id).await {
        Ok(Some(doc)) => doc,
        Ok(None) => {
            return Done(detail(
                StatusCode::NOT_FOUND,
                format!("No item '{item_id}' found in '{collection}' collection"),
            ));
        }
        Err(e) => return Done(db_error(&e)),
    };
    let (readable, self_href) = (readable_assets(&doc), item_self_href(&doc));
    let mut item = stac_item_from_json(&doc, self_href);
    for name in &readable {
        if !item.assets.contains_key(name)
            && let Some(href) = doc["assets"][name]["href"]
                .as_str()
                .filter(|h| !h.is_empty())
        {
            let mut meta =
                crate::stac::StacAssetMeta::cog(crate::stac::resolve_href(self_href, href));
            meta.band_names = cogzilla_tiler::stac::item::asset_band_names(&doc["assets"][name]);
            item.assets.insert(name.clone(), meta);
        }
    }
    if self_href.is_empty() {
        item.assets.retain(|name, _| {
            doc["assets"][name]["href"]
                .as_str()
                .is_some_and(|h| h.contains("://") || h.starts_with('/'))
        });
    }
    if let Err(e) = cogzilla_tiler::stac::validate_stac_item_hrefs(&item, self_href) {
        return Done(engine_error(&e));
    }
    let (item, get) = (Arc::new(item), *method == Method::GET);

    match rest {
        ["assets"] if get => return Done(json_resp(StatusCode::OK, &json!(readable))),
        ["renders"] if get => {
            return Done(json_resp(
                StatusCode::OK,
                &item_renders_list_doc(ctx.host, &base, &item_id, &doc),
            ));
        }
        ["renders", render_id] if get => {
            let wanted = percent_decode(render_id);
            return Done(match item_renders(&doc).iter().find(|r| r.name == wanted) {
                Some(r) => json_resp(
                    StatusCode::OK,
                    &item_render_json(ctx.host, &base, &item_id, r),
                ),
                None => detail(StatusCode::NOT_FOUND, "Render not found"),
            });
        }
        ["WMTSCapabilities.xml"] if get => {
            let extent = match item_extent(ctx, &doc, &item, &readable, pq).await {
                Ok(e) => e,
                Err(r) => return Done(r),
            };
            let source = WmtsSource {
                title: "TiTiler",
                bounds: extent.wgs84,
                minzoom: extent.minzoom,
                maxzoom: extent.maxzoom,
                default_layers: item_renders(&doc)
                    .into_iter()
                    .filter(|r| r.valid)
                    .map(|r| (r.name, urlencode_doseq(&r.params)))
                    .collect(),
            };
            return Done(wmts(ctx, &base, source, pairs));
        }
        ["tiles"] | ["tiles", _] if get => {
            if let ["tiles", tms] = rest
                && let Err(r) = check_tms(tms)
            {
                return Done(r);
            }
            if let Some(r) = tileset_format_error(pairs) {
                return Done(r);
            }
            let extent = match item_extent(ctx, &doc, &item, &readable, pq).await {
                Ok(e) => e,
                Err(r) => return Done(r),
            };
            let metadata = json!({ "bounds": extent.wgs84, "minzoom": extent.minzoom, "maxzoom": extent.maxzoom });
            return Done(match rest {
                ["tiles", tms] => tileset(ctx, &base, &metadata, tms, pairs),
                _ => tilesets(ctx, &base, &metadata, pairs),
            });
        }
        _ => {}
    }

    if let (["tiles", _, _, _, _] | [_, "tilejson.json" | "map.html"], Some(resp)) =
        (rest, tile_bounds_error(pairs))
    {
        return Done(resp);
    }
    if let (["point", _], Some(resp)) = (rest, point_query_error(pairs)) {
        return Done(resp);
    }
    if item_route_needs_assets(rest) {
        if let Err(e) = validate_item_asset_bidx(pairs, &readable) {
            return Done(param_error(e));
        }
        if let Err(e) = validate_item_readable_assets(&pq.assets, &readable) {
            return Done(param_error(e));
        }
    }
    let extent = if matches!(
        rest,
        ["info.geojson"] | ["tiles", _, _, _, _] | [_, "tilejson.json"]
    ) {
        match item_extent(ctx, &doc, &item, &readable, pq).await {
            Ok(e) => Some(e),
            Err(r) => return Done(r),
        }
    } else {
        None
    };
    if let (["tiles", "WebMercatorQuad", zs, xs, ys], Some(m)) =
        (rest, extent.as_ref().and_then(|e| e.mercator))
        && let Some((y, _, _)) = parse_y_scale_ext(ys)
        && let Ok(Some(tile)) = parse_zxy(zs, xs, y)
    {
        let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
        if !(min_x < m[2] && max_x > m[0] && max_y > m[1] && min_y < m[3]) {
            return Done(detail(
                StatusCode::NOT_FOUND,
                format!(
                    "Tile(x={}, y={}, z={}) is outside bounds",
                    tile.x, tile.y, tile.z
                ),
            ));
        }
    }
    if (get && item_picture_by_asset(rest, pairs))
        || (*method == Method::POST && rest == ["statistics"])
    {
        if let ["tiles", _, zs, xs, ys] = rest
            && let (Ok(z), Ok(x), Some((y, _, _))) = (
                zs.parse::<u32>(),
                xs.parse::<u64>(),
                crate::http::parsing::parse_y_scale_ext(ys),
            )
            && (z > 30 || x >= (1u64 << z) || u64::from(y) >= (1u64 << z))
        {
            return Done(detail(
                StatusCode::NOT_FOUND,
                format!("Tile(x={x}, y={y}, z={z}) is outside bounds"),
            ));
        }
        let identity = source_identity(&(&collection, &item_id, &item.assets));
        let only = Arc::new(vec![item_mosaic_item(
            &collection,
            &item_id,
            &doc,
            &readable,
            self_href,
        )]);
        let rec = SearchRecord {
            hash: format!("item-{identity:016x}"),
            search: Value::Null,
            where_clause: None,
            orderby: None,
            lastused: None,
            usecount: None,
            metadata: Value::Null,
        };
        let ctx = Ctx {
            only: Some(&only),
            ..*ctx
        };
        let query = filter_item_search_query(ctx.raw_query, *method == Method::POST, rest, |k| {
            crate::http::query_key(k).into_owned()
        });
        let filtered = crate::http::query::parse_searches_request(&query);
        return Done(
            Box::pin(mosaic_route(
                &ctx,
                pg,
                &MosaicRouteReq {
                    base: &base,
                    source: crate::http::pgstac::MosaicSource::Ephemeral(&rec),
                    rest,
                    body: body.as_ref(),
                },
                filtered.common,
                &filtered.pairs,
            ))
            .await,
        );
    }
    ItemRoute::Stac(item, extent)
}

#[cfg(test)]
pub(super) fn without_search_options(raw_query: &str) -> String {
    crate::pgstac_http::item_meta::without_search_options(raw_query, |k| {
        crate::http::query_key(k).into_owned()
    })
}

pub(super) fn item_picture_by_asset(rest: &[&str], pairs: &[(String, String)]) -> bool {
    crate::pgstac_http::item_meta::is_item_picture_by_asset(
        rest,
        pairs,
        |seg| matches!(crate::http::parsing::parse_bbox4(seg), Some((_, Some(_)))),
        |dims| {
            matches!(
                crate::http::parsing::parse_wxh_ext(dims),
                Ok((_, _, Some(_)))
            )
        },
    )
}

#[cfg(test)]
mod tests;
