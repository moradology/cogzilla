use super::*;

pub(super) fn point_asset_math(doc: &mut Value, pairs: &[(String, String)]) -> Result<(), String> {
    if !asset_math_asked(pairs) {
        return Ok(());
    }
    let Ok(specs) = parse_assets(pairs) else { return Ok(()) };
    let chosen = entry_selections(pairs);
    let as_band = query_value(pairs, "asset_as_band").and_then(parse_bool).unwrap_or(false);
    apply_point_asset_math(doc, &specs, chosen, as_band)
}

pub(in crate::http) fn point_asset_math_reads(pq: &mut ParsedQuery, raw_query: &str) {
    let Ok(specs) = parse_assets(&query_pairs(raw_query)) else { return };
    pq.asset_bidx.clear();
    pq.assets = specs.into_iter().map(|s| s.name).collect();
    pq.bidx.clear();
    pq.asset_exprs.clear();
    pq.forget_asset_entries();
    pq.asset_as_band = false;
}

pub(super) const POINT_ITEMS_IN_FLIGHT: usize = 8;

pub(super) async fn point_values(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    hash: &str,
    coord: &str,
    pq: &ParsedQuery,
    pairs: &[(String, String)],
) -> Resp {
    match point_values_inner(ctx, pg, hash, coord, pq, pairs).await {
        Ok(r) | Err(r) => r,
    }
}

async fn point_values_inner(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    hash: &str,
    coord: &str,
    pq: &ParsedQuery,
    pairs: &[(String, String)],
) -> Result<Resp, Resp> {
    let (x, y) = point_coords(coord)?;
    if pq.assets.is_empty() {
        return Err(missing_query_param("assets"));
    }
    if let Some(resp) = point_query_error(pairs) {
        return Err(resp);
    }
    if let Some(e) = pq.errors.iter().find(|e| !own_error(e)) {
        return Err(parse_error(e));
    }
    parse_resample(pairs, "reproject")?;
    let specs = parse_assets(pairs)?;
    if specs.is_empty() {
        return Err(missing_query_param("assets"));
    }
    let as_band = match query_value(pairs, "asset_as_band").map(parse_bool) {
        None => false,
        Some(Some(flag)) => flag,
        Some(None) => return Err(invalid_param("query", "asset_as_band", "Input should be a valid boolean")),
    };
    let expression = query_value(pairs, "expression").map(str::to_string);
    let (lon, lat) = in_degrees(pq, pairs, x, y)?;
    let mut limits = parse_limits(pairs)?;
    limits.exitwhenfull = false;
    limits.skipcovered = false;
    let point = json!({ "type": "Point", "coordinates": [lon, lat] });
    let lookup = parse_lookup(pairs)?;
    let names: Vec<String> = specs.iter().map(|s| s.name.clone()).collect();
    let items = pg
        .items_for_pixels(&point, hash, limits, &names, None, lookup)
        .await
        .map_err(|e| db_error(&e))?;
    if items.is_empty() {
        return Ok(no_content());
    }
    let mut jobs: Vec<(String, Vec<(AssetSpec, String)>)> = Vec::with_capacity(items.len());
    for item in items.iter() {
        let hrefs = asset_hrefs(item, specs.iter().map(|spec| spec.name.as_str()))?;
        jobs.push((item_name(item), specs.iter().cloned().zip(hrefs).collect()));
    }
    let assets = sample_mosaic_points(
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
    .map_err(|e| engine_error(&e.into()))?;
    if assets.is_empty() {
        return Ok(no_content());
    }
    Ok(json_resp(StatusCode::OK, &json!({ "coordinates": [x, y], "assets": assets })))
}
