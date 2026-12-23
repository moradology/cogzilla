use crate::http::Resp;
use crate::http::pgstac::validation::{TmsTileAddr, parse_assets, parse_limits, parse_lookup};
use crate::http::pgstac::{
    Ctx, MosaicSource, PixelItemsQuery, db_error, detail, engine_error, invalid_param, json_resp,
    param_error,
};
use crate::http::request_helpers::read_limited_body_max;
use crate::pgstac_http::mosaic_meta::resolve_asset_hrefs;
use crate::pgstac_http::query_params::query_value;
use crate::pgstac_http::query_params::{build_list_searches_response, parse_list_searches_query};
use crate::pgstac_http::search_meta::register_links;
use crate::pgstac_http::track_pgstac_wait;
use cogzilla_pgstac::{Lookup, MosaicItem, PgStac, SampleGrid, SearchLimits, SearchRecord};
pub(super) use cogzilla_tiler::pgstac_ops::tile_polygon_wgs84 as tile_polygon;
use cogzilla_tiler::pgstac_ops::tms_tile_polygon_wgs84;
use hyper::{Request, StatusCode};
use serde_json::{Value, json};
use std::sync::Arc;

pub(super) fn split_register_body(body: Value) -> Result<(Value, Value), Resp> {
    crate::pgstac_http::search_meta::split_register_body(body)
        .map_err(|(field, msg)| invalid_param("body", field, msg))
}

pub(super) async fn register<B>(ctx: &Ctx<'_>, pg: &PgStac, req: Request<B>) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    if !ctx.engine.allow_public_search_register()
        && let Some(resp) =
            crate::http::dispatch::check_admin_auth(req.headers(), ctx.engine.admin_token())
    {
        return resp;
    }
    let body = match read_limited_body_max(req.into_body(), ctx.engine.max_search_register_bytes())
        .await
    {
        Ok(b) => b,
        Err(e) => return engine_error(&e),
    };
    let Ok(body) = serde_json::from_slice::<Value>(&body) else {
        return invalid_param("body", "", "JSON decode error");
    };
    let (search, metadata) = match split_register_body(body) {
        Ok(parts) => parts,
        Err(resp) => return resp,
    };
    if let Err(e) = crate::http::mosaic_render::registered_output_dtype(
        metadata.pointer("/cogzilla/output_dtype"),
    ) {
        return engine_error(&e);
    }
    match track_pgstac_wait(pg.register_search(&search, &metadata)).await {
        Ok(rec) => json_resp(
            StatusCode::OK,
            &json!({ "id": rec.hash, "links": register_links(ctx.host, &rec) }),
        ),
        Err(e) => db_error(&e),
    }
}

pub(super) async fn list(ctx: &Ctx<'_>, pg: &PgStac, pairs: &[(String, String)]) -> Resp {
    let (limit, offset, order, wanted) = match parse_list_searches_query(pairs) {
        Ok(v) => v,
        Err(e) => return param_error(e),
    };
    let (searches, matched) =
        match track_pgstac_wait(pg.list_searches(limit, offset, &order, &wanted)).await {
            Ok(page) => page,
            Err(e) => return db_error(&e),
        };
    json_resp(
        StatusCode::OK,
        &build_list_searches_response(ctx.host, pairs, limit, offset, &searches, matched),
    )
}

pub(super) async fn find_search(pg: &PgStac, id: &str) -> Result<Arc<SearchRecord>, Resp> {
    match track_pgstac_wait(pg.get_search_cached(id)).await {
        Ok(Some(rec)) => Ok(rec),
        Ok(None) => Err(detail(
            StatusCode::NOT_FOUND,
            format!("SearchId `{id}` not found"),
        )),
        Err(e) => Err(db_error(&e)),
    }
}

pub(super) async fn geometry_assets(
    pg: &PgStac,
    source: MosaicSource<'_>,
    geometry: Value,
    limits: SearchLimits,
    pairs: &[(String, String)],
    grid: Option<SampleGrid>,
) -> Resp {
    match listed_items(pg, source, &geometry, limits, pairs, grid).await {
        Ok(items) => json_resp(
            StatusCode::OK,
            &Value::Array(items.iter().map(MosaicItem::to_json).collect()),
        ),
        Err(r) => r,
    }
}

async fn listed_items(
    pg: &PgStac,
    source: MosaicSource<'_>,
    geometry: &Value,
    limits: SearchLimits,
    pairs: &[(String, String)],
    grid: Option<SampleGrid>,
) -> Result<Arc<Vec<MosaicItem>>, Resp> {
    let (lookup, names) = if parse_lookup(pairs)? == Lookup::Lean {
        (
            Lookup::Lean,
            parse_assets(pairs)?.into_iter().map(|a| a.name).collect(),
        )
    } else {
        (Lookup::Reference, Vec::new())
    };
    PixelItemsQuery {
        geometry,
        source,
        limits,
        names: &names,
        grid,
        lookup,
    }
    .fetch(pg)
    .await
    .map_err(|e| db_error(&e))
}

pub(super) fn tms_tile_polygon(
    tms_def: &cogzilla_tiler::TmsDef,
    addr: TmsTileAddr,
) -> Option<Value> {
    tms_tile_polygon_wgs84(tms_def, addr.matrix, addr.x, addr.y)
}

pub(super) async fn tile_assets_geom(
    pg: &PgStac,
    source: MosaicSource<'_>,
    geom: &Value,
    mercator_rows: bool,
    pairs: &[(String, String)],
) -> Resp {
    let limits = match parse_limits(pairs) {
        Ok(l) => l,
        Err(r) => return r,
    };
    let side = query_value(pairs, "tilesize")
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(256);
    let grid = SampleGrid::for_image(side, side, mercator_rows);
    match listed_items(pg, source, geom, limits, pairs, grid).await {
        Ok(items) => json_resp(
            StatusCode::OK,
            &Value::Array(items.iter().map(MosaicItem::to_json).collect()),
        ),
        Err(r) => r,
    }
}

pub(super) fn asset_hrefs<'a>(
    item: &MosaicItem,
    names: impl IntoIterator<Item = &'a str>,
) -> Result<Vec<String>, Resp> {
    resolve_asset_hrefs(item, names).map_err(param_error)
}

pub(super) fn collect_scenes(
    items: &[MosaicItem],
    names: &[String],
) -> Result<Vec<Vec<String>>, Resp> {
    items
        .iter()
        .take(super::MAX_SCENES_PER_TILE)
        .map(|item| asset_hrefs(item, names.iter().map(String::as_str)))
        .collect()
}

pub(super) fn collect_named_scenes(
    items: &[MosaicItem],
    names: &[String],
    max_scenes: usize,
) -> Result<Vec<(String, Vec<String>)>, Resp> {
    items
        .iter()
        .take(max_scenes)
        .map(|item| {
            let hrefs = asset_hrefs(item, names.iter().map(String::as_str))?;
            Ok((super::item_name(item), hrefs))
        })
        .collect()
}
