use super::*;

/// The tile's outline in WGS84 as a GeoJSON polygon, which is what `geojsonsearch` takes.
pub(super) fn tile_polygon(tile: TileCoord) -> Value {
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
    let (west, south) = mercator_to_lonlat_deg(min_x, min_y);
    let (east, north) = mercator_to_lonlat_deg(max_x, max_y);
    bbox_polygon([west, south, east, north])
}

/// Split a `POST /searches/register` body into the search pgSTAC stores and its metadata.
pub(super) fn split_register_body(body: Value) -> Result<(Value, Value), Resp> {
    cogzilla_pgstac::search_meta::split_register_body(body)
        .map_err(|(field, msg)| invalid_param("body", field, msg))
}

pub(super) async fn register<B>(ctx: &Ctx<'_>, pg: &PgStac, req: Request<B>) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let body = match read_limited_body(req.into_body()).await {
        Ok(b) => b,
        Err(e) => return engine_error(&e),
    };
    let body: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => return invalid_param("body", "", "JSON decode error"),
    };
    let (search, metadata) = match split_register_body(body) {
        Ok(parts) => parts,
        Err(resp) => return resp,
    };
    match pg.register_search(&search, &metadata).await {
        Ok(rec) => json_resp(
            StatusCode::OK,
            &json!({ "id": rec.hash, "links": register_links(ctx.host, &rec) }),
        ),
        Err(e) => db_error(&e),
    }
}

pub(super) async fn list(ctx: &Ctx<'_>, pg: &PgStac, pairs: &[(String, String)]) -> Resp {
    let limit = match query_value(pairs, "limit").map(str::parse::<i64>) {
        None => 10,
        Some(Ok(n)) if (1..=1000).contains(&n) => n,
        Some(_) => return invalid_param("query", "limit", "Input should be between 1 and 1000"),
    };
    let offset = match query_value(pairs, "offset").map(str::parse::<i64>) {
        None => 0,
        Some(Ok(n)) if n >= 0 => n,
        Some(_) => return invalid_param("query", "offset", "Input should be greater than or equal to 0"),
    };
    let mut order = Vec::new();
    for spec in query_value(pairs, "sortby").unwrap_or("").split(',').map(str::trim_start).filter(|s| !s.is_empty()) {
        let (descending, field) = match spec.as_bytes()[0] {
            b'-' => (true, &spec[1..]),
            b'+' => (false, &spec[1..]),
            _ => (false, spec),
        };
        let field = match field {
            "lastused" => SearchField::LastUsed,
            "usecount" => SearchField::UseCount,
            other => SearchField::Metadata(other.to_string()),
        };
        order.push(SearchOrder { field, descending });
    }
    if order.len() > 64 {
        return invalid_param("query", "sortby", "sortby takes at most 64 fields");
    }
    let mut wanted: Vec<(String, String)> = Vec::new();
    for (k, v) in pairs {
        if matches!(k.to_ascii_lowercase().as_str(), "limit" | "offset" | "properties" | "sortby") {
            continue;
        }
        match wanted.iter_mut().find(|(seen, _)| seen == k) {
            Some(slot) => slot.1 = v.clone(),
            None => wanted.push((k.clone(), v.clone())),
        }
    }
    let (searches, matched) = match pg.list_searches(limit, offset, &order, &wanted).await {
        Ok(page) => page,
        Err(e) => return db_error(&e),
    };
    let page_url = |off: i64| {
        let mut params: Vec<(String, String)> = Vec::with_capacity(pairs.len() + 2);
        for (k, v) in pairs {
            match params.iter_mut().find(|(seen, _)| seen == k) {
                Some(slot) => slot.1 = v.clone(),
                None => params.push((k.clone(), v.clone())),
            }
        }
        for (k, v) in [("limit", limit.to_string()), ("offset", off.to_string())] {
            match params.iter_mut().find(|(seen, _)| seen == k) {
                Some(slot) => slot.1 = v,
                None => params.push((k.to_string(), v)),
            }
        }
        let query: Vec<String> = params
            .iter()
            .map(|(k, v)| format!("{}={}", cogzilla_pgstac::search_meta::quote_plus(k), cogzilla_pgstac::search_meta::quote_plus(v)))
            .collect();
        format!("{}/searches/list?{}", ctx.host, query.join("&"))
    };
    let returned = searches.len() as i64;
    let mut links = vec![json!({ "href": page_url(offset), "rel": "self" })];
    if returned < matched {
        links.push(json!({ "href": page_url(offset + returned), "rel": "next" }));
    }
    if offset > 0 {
        links.push(json!({ "href": page_url((offset - limit).max(0)), "rel": "prev" }));
    }
    let entries: Vec<Value> = searches
        .iter()
        .map(|rec| json!({ "search": search_json(rec), "links": list_item_links(ctx.host, &rec.hash) }))
        .collect();
    json_resp(
        StatusCode::OK,
        &json!({
            "searches": entries,
            "links": links,
            "context": { "returned": searches.len(), "limit": limit, "matched": matched }
        }),
    )
}

pub(super) async fn find_search(pg: &PgStac, id: &str) -> Result<Arc<SearchRecord>, Resp> {
    match pg.get_search_cached(id).await {
        Ok(Some(rec)) => Ok(rec),
        Ok(None) => Err(detail(StatusCode::NOT_FOUND, format!("SearchId `{id}` not found"))),
        Err(e) => Err(db_error(&e)),
    }
}

/// `GET {base}/bbox/{minx},{miny},{maxx},{maxy}/assets` and `GET {base}/point/{lon},{lat}/assets`.
pub(super) async fn geometry_assets(
    pg: &PgStac,
    hash: &str,
    geometry: Value,
    limits: SearchLimits,
    pairs: &[(String, String)],
    grid: Option<SampleGrid>,
) -> Resp {
    match listed_items(pg, hash, &geometry, limits, pairs, grid).await {
        Ok(items) => json_resp(
            StatusCode::OK,
            &Value::Array(items.iter().map(MosaicItem::to_json).collect()),
        ),
        Err(r) => r,
    }
}

pub(super) async fn listed_items(
    pg: &PgStac,
    hash: &str,
    geometry: &Value,
    limits: SearchLimits,
    pairs: &[(String, String)],
    grid: Option<SampleGrid>,
) -> Result<Arc<Vec<MosaicItem>>, Resp> {
    let found = if parse_lookup(pairs)? == Lookup::Lean {
        let names: Vec<String> = parse_assets(pairs)?.into_iter().map(|a| a.name).collect();
        pg.items_for_pixels(geometry, hash, limits, &names, grid, Lookup::Lean).await
    } else {
        pg.items_for_geometry(geometry, hash, limits).await
    };
    found.map_err(|e| db_error(&e))
}

/// WGS84 GeoJSON polygon covering a tile in any built-in TileMatrixSet.
pub(super) fn tms_tile_polygon(tms_def: &cogzilla_tms::TmsDef, addr: TmsTileAddr) -> Option<Value> {
    let [min_x, min_y, max_x, max_y] =
        tms_def.tile_bounds_for_matrix(addr.matrix, addr.x, addr.y, 0.0, 256)?;
    if tms_def.epsg == 4326 {
        return Some(bbox_polygon([
            min_x.clamp(-180.0, 180.0),
            min_y.clamp(-90.0, 90.0),
            max_x.clamp(-180.0, 180.0),
            max_y.clamp(-90.0, 90.0),
        ]));
    }
    let dst_crs = tms_def.crs_model().ok()?;
    let (mut w, mut s, mut e, mut n) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    const STEPS: usize = 8;
    for i in 0..=STEPS {
        let f = i as f64 / STEPS as f64;
        let x = min_x + f * (max_x - min_x);
        let y = min_y + f * (max_y - min_y);
        for (px, py) in [(x, min_y), (x, max_y), (min_x, y), (max_x, y)] {
            let (lon, lat) = dst_crs.to_lonlat_deg(px, py);
            if lon.is_finite() && lat.is_finite() {
                w = w.min(lon);
                e = e.max(lon);
                s = s.min(lat);
                n = n.max(lat);
            }
        }
    }
    for &pole_lat in &[90.0_f64, -90.0_f64] {
        let (px, py) = dst_crs.from_lonlat_deg(0.0, pole_lat);
        if px.is_finite() && py.is_finite() && px >= min_x && px <= max_x && py >= min_y && py <= max_y {
            w = -180.0;
            e = 180.0;
            if pole_lat > 0.0 { n = 90.0; } else { s = -90.0; }
        }
    }
    if !w.is_finite() || !s.is_finite() || !e.is_finite() || !n.is_finite() {
        return None;
    }
    Some(bbox_polygon([w.clamp(-180.0, 180.0), s.clamp(-90.0, 90.0), e.clamp(-180.0, 180.0), n.clamp(-90.0, 90.0)]))
}

pub(super) async fn tile_assets_geom(
    pg: &PgStac,
    id: &str,
    geom: &Value,
    mercator_rows: bool,
    pairs: &[(String, String)],
) -> Resp {
    let limits = match parse_limits(pairs) {
        Ok(l) => l,
        Err(r) => return r,
    };
    let side = query_value(pairs, "tilesize").and_then(|v| v.parse::<u32>().ok()).unwrap_or(256);
    let grid = SampleGrid::for_image(side, side, mercator_rows);
    match listed_items(pg, id, geom, limits, pairs, grid).await {
        Ok(items) => json_resp(StatusCode::OK, &Value::Array(items.iter().map(MosaicItem::to_json).collect())),
        Err(r) => r,
    }
}

pub(super) fn asset_hrefs<'a>(item: &MosaicItem, names: impl IntoIterator<Item = &'a str>) -> Result<Vec<String>, Resp> {
    names
        .into_iter()
        .map(|name| {
            item.asset_href(name)
                .map(|h| h.into_owned())
                .ok_or_else(|| detail(StatusCode::NOT_FOUND, unknown_asset_message(name, item)))
        })
        .collect()
}
