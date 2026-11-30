use super::*;

/// Each asset's own band math (`assets=red|expression=b1*2`) over an item's point response.
pub(super) fn point_asset_math(doc: &mut Value, pairs: &[(String, String)]) -> Result<(), String> {
    if !asset_math_asked(pairs) {
        return Ok(());
    }
    let Ok(specs) = parse_assets(pairs) else { return Ok(()) };
    let chosen = entry_selections(pairs);
    let as_band = query_value(pairs, "asset_as_band").and_then(parse_bool).unwrap_or(false);
    apply_point_asset_math(doc, &specs, chosen, as_band)
}

/// Prepare `pq` for the `/stac` handler to read every band of every asset before [`point_asset_math`].
pub(in crate::http) fn point_asset_math_reads(pq: &mut ParsedQuery, raw_query: &str) {
    let Ok(specs) = parse_assets(&query_pairs(raw_query)) else { return };
    pq.asset_bidx.clear();
    pq.assets = specs.into_iter().map(|s| s.name).collect();
    pq.bidx.clear();
    pq.asset_exprs.clear();
    pq.forget_asset_entries();
    pq.asset_as_band = false;
}

/// How many items of a point query are read at once.
pub(super) const POINT_ITEMS_IN_FLIGHT: usize = 8;

/// `GET {base}/point/{x},{y}`: the pixel values of every item under a point, in search order.
pub(super) async fn point_values(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    hash: &str,
    coord: &str,
    pq: &ParsedQuery,
    pairs: &[(String, String)],
) -> Resp {
    let (x, y) = match point_coords(coord) {
        Ok(xy) => xy,
        Err(resp) => return resp,
    };
    if pq.assets.is_empty() {
        return missing_query_param("assets");
    }
    if let Some(resp) = point_query_error(pairs) {
        return resp;
    }
    if let Some(e) = pq.errors.iter().find(|e| !own_error(e)) {
        return parse_error(e);
    }
    if let Err(resp) = parse_resample(pairs, "reproject") {
        return resp;
    }
    let specs = match parse_assets(pairs) {
        Ok(specs) if specs.is_empty() => return missing_query_param("assets"),
        Ok(specs) => specs,
        Err(r) => return r,
    };
    let as_band = match query_value(pairs, "asset_as_band").map(parse_bool) {
        None => false,
        Some(Some(flag)) => flag,
        Some(None) => return invalid_param("query", "asset_as_band", "Input should be a valid boolean"),
    };
    let expression = query_value(pairs, "expression").map(str::to_string);
    let (lon, lat) = match in_degrees(pq, pairs, x, y) {
        Ok(ll) => ll,
        Err(r) => return r,
    };
    let mut limits = match parse_limits(pairs) {
        Ok(l) => l,
        Err(r) => return r,
    };
    limits.exitwhenfull = false;
    limits.skipcovered = false;
    let point = json!({ "type": "Point", "coordinates": [lon, lat] });
    let lookup = match parse_lookup(pairs) {
        Ok(l) => l,
        Err(r) => return r,
    };
    let names: Vec<String> = specs.iter().map(|s| s.name.clone()).collect();
    let items = match pg.items_for_pixels(&point, hash, limits, &names, None, lookup).await {
        Ok(items) => items,
        Err(e) => return db_error(&e),
    };
    if items.is_empty() {
        return no_content();
    }

    let mut jobs: Vec<(String, Vec<(AssetSpec, String)>)> = Vec::with_capacity(items.len());
    for item in items.iter() {
        let hrefs = match asset_hrefs(item, specs.iter().map(|spec| spec.name.as_str())) {
            Ok(hrefs) => specs.iter().cloned().zip(hrefs).collect(),
            Err(resp) => return resp,
        };
        jobs.push((item_name(item), hrefs));
    }

    let assets = match sample_mosaic_points(
        Arc::clone(&ctx.engine.tiler),
        jobs,
        lon,
        lat,
        as_band,
        expression,
        pq.unscale,
        pq.nodata,
        POINT_ITEMS_IN_FLIGHT,
    )
    .await
    {
        Ok(a) => a,
        Err(e) => return engine_error(&e.into()),
    };
    if assets.is_empty() {
        return no_content();
    }
    json_resp(StatusCode::OK, &json!({ "coordinates": [x, y], "assets": assets }))
}
