use super::*;

/// Turn the stacked band values of a point into the results of `expression`, with the
/// names and descriptions TiTiler gives them.
#[allow(clippy::type_complexity)]
pub(super) fn point_expression(
    expression: &str,
    values: &[Value],
    descriptions: &[String],
) -> Result<(Vec<Value>, Vec<String>, Vec<String>), String> {
    let numbers: Vec<Option<f64>> = values.iter().map(Value::as_f64).collect();
    let (results, described) = cogzilla_catalog::point_expr::apply(expression, &numbers, descriptions)?;
    let names = (1..=results.len()).map(|i| format!("b{i}")).collect();
    let values = results.into_iter().map(|v| v.map_or(Value::Null, |v| json!(v))).collect();
    Ok((values, names, described))
}

/// Each asset's own band math (`assets=red|expression=b1*2`) over an item's point, which the
/// `/stac` handler answers with every band of such an asset: the bands of each asset are
/// the run of values its description names (`{asset}_b{k}`, or the asset under
/// `asset_as_band`), worked out and described as the search routes do (`asset_bands`).
pub(super) fn point_asset_math(doc: &mut Value, pairs: &[(String, String)]) -> Result<(), String> {
    if !asset_math_asked(pairs) {
        return Ok(());
    }
    let Ok(specs) = parse_assets(pairs) else { return Ok(()) };
    if specs.iter().all(|s| s.expression.is_none()) {
        return Ok(());
    }
    let chosen = entry_selections(pairs);
    let as_band = query_value(pairs, "asset_as_band").and_then(parse_bool).unwrap_or(false);
    let values: Vec<f64> =
        doc["values"].as_array().into_iter().flatten().map(|v| v.as_f64().unwrap_or(f64::NAN)).collect();
    let descriptions: Vec<String> =
        doc["band_descriptions"].as_array().into_iter().flatten().map(|d| d.as_str().unwrap_or_default().to_string()).collect();
    if values.len() != descriptions.len() || chosen.len() != specs.len() {
        return Ok(());
    }
    // `{asset}_b{k}`: the band of the asset a description names.
    let band_of = |name: &str, d: &str| -> Option<usize> {
        let k = d.strip_prefix(name)?.strip_prefix("_b")?;
        (!k.is_empty() && k.bytes().all(|b| b.is_ascii_digit())).then(|| k.parse().ok()).flatten()
    };
    let (mut out, mut described) = (Vec::new(), Vec::new());
    let mut at = 0;
    for (spec, chosen) in specs.iter().zip(chosen) {
        if spec.name == ":all:" {
            return Err("':all:' cannot be used with per-asset expressions".into());
        }
        // Every asset is read whole (`point_asset_math_reads`): its run is its bands from the
        // first, so an asset asked for twice is read twice.
        let n = descriptions[at..].iter().enumerate().take_while(|(i, d)| band_of(&spec.name, d) == Some(i + 1)).count();
        if n == 0 {
            return Err(format!("could not match bands for asset '{}' in point response", spec.name));
        }
        let bands = &values[at..at + n];
        at += n;
        // An asset's band math is over all of its bands; a plain asset's choice of bands is
        // taken from what was read.
        let spec = AssetSpec { indexes: if spec.expression.is_some() { None } else { chosen }, ..spec.clone() };
        let (plan, names) = asset_bands(&spec, n, as_band)?;
        let mut results = Vec::new();
        plan.pixel(bands, &mut results);
        out.extend(results);
        described.extend(names);
    }
    if at != values.len() {
        return Err("point response bands did not match requested assets".into());
    }
    doc["values"] = json!(out.iter().map(|v| if v.is_finite() { json!(v) } else { Value::Null }).collect::<Vec<_>>());
    doc["band_names"] = json!((1..=out.len()).map(|i| format!("b{i}")).collect::<Vec<_>>());
    doc["band_descriptions"] = json!(described);
    Ok(())
}

/// What an item's point with an asset's own band math gives the `/stac` handler, which reads
/// the bands for [`point_asset_math`] to work out: every band of every asset, without the
/// request's `bidx`; [`point_asset_math`] applies each entry's own choice of bands (`|bidx=`,
/// `|indexes=`, `asset_bidx=`), and none to an asset with band math, as titiler-pgstac reads
/// it. Only the assets of `assets=` are read, as titiler-pgstac has no `asset_bidx` to add
/// others with.
pub(in crate::http) fn point_asset_math_reads(pq: &mut ParsedQuery, raw_query: &str) {
    let Ok(specs) = parse_assets(&query_pairs(raw_query)) else { return };
    // Every asset is read whole; each entry's choice of bands is applied afterwards, so that
    // an asset asked for twice is read for each time as asked.
    pq.asset_bidx.clear();
    pq.assets = specs.into_iter().map(|s| s.name).collect();
    pq.bidx.clear();
    pq.asset_exprs.clear();
    pq.forget_asset_entries();
    pq.asset_as_band = false;
}

/// How many items of a point query are read at once.
pub(super) const POINT_ITEMS_IN_FLIGHT: usize = 8;

/// `GET {base}/point/{x},{y}`: the pixel values of every item under a point, in the
/// search's order, each as `{name, values, band_names, band_descriptions}`.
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
    // A point is one pixel whatever the method; one that is not a method is still refused.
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
    // A point is never "covered", so every item under it is wanted.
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

    // Resolve every asset before reading anything, so a bad name fails the request at once.
    let mut jobs: Vec<(String, Vec<(AssetSpec, String)>)> = Vec::with_capacity(items.len());
    for item in items.iter() {
        let hrefs = match asset_hrefs(item, specs.iter().map(|spec| spec.name.as_str())) {
            Ok(hrefs) => specs.iter().cloned().zip(hrefs).collect(),
            Err(resp) => return resp,
        };
        jobs.push((item_name(item), hrefs));
    }

    let gate = Arc::new(tokio::sync::Semaphore::new(POINT_ITEMS_IN_FLIGHT));
    let mut set = tokio::task::JoinSet::new();
    let (unscale, nodata) = (pq.unscale, pq.nodata);
    for (idx, (name, hrefs)) in jobs.into_iter().enumerate() {
        let engine = ctx.engine.clone();
        let gate = gate.clone();
        let expression = expression.clone();
        set.spawn(async move {
            let _permit = gate.acquire_owned().await;
            let mut values = Vec::new();
            let mut descriptions = Vec::new();
            for (spec, href) in &hrefs {
                let cog = engine.store.open_uri(href).await.map(|c| engine.store.with_nodata(&c, nodata))?;
                let pt = match query_point(&engine, &cog, lon, lat, unscale, nodata).await {
                    Ok(pt) => pt,
                    // The item's footprint holds the point but this raster does not.
                    Err(EngineError::NotFound(_)) => return Ok((idx, None)),
                    Err(e) => return Err(e),
                };
                // Every band of the asset under the point, then what the asset's options
                // make of them.
                let bands: Vec<f64> = pt["values"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|v| v.as_f64().unwrap_or(f64::NAN))
                    .collect();
                let (plan, described) =
                    asset_bands(spec, bands.len(), as_band).map_err(EngineError::BadRequest)?;
                let mut out = Vec::new();
                plan.pixel(&bands, &mut out);
                values.extend(out.into_iter().map(|v| if v.is_nan() { Value::Null } else { json!(v) }));
                descriptions.extend(described);
            }
            let mut band_names: Vec<String> = (1..=values.len()).map(|i| format!("b{i}")).collect();
            if let Some(expression) = &expression {
                (values, band_names, descriptions) =
                    point_expression(expression, &values, &descriptions)
                        .map_err(EngineError::BadRequest)?;
            }
            let entry = json!({
                "name": name,
                "values": values,
                "band_names": band_names,
                "band_descriptions": descriptions,
            });
            Ok::<_, EngineError>((idx, Some(entry)))
        });
    }
    let mut ordered: Vec<Option<Value>> = vec![None; items.len()];
    while let Some(joined) = set.join_next().await {
        match joined {
            Ok(Ok((idx, entry))) => ordered[idx] = entry,
            Ok(Err(e)) => return engine_error(&e),
            Err(e) => {
                tracing::warn!(error = %e, "pgSTAC point task failed");
                return detail(StatusCode::INTERNAL_SERVER_ERROR, "point query failed");
            }
        }
    }
    let assets: Vec<Value> = ordered.into_iter().flatten().collect();
    if assets.is_empty() {
        return no_content();
    }
    json_resp(StatusCode::OK, &json!({ "coordinates": [x, y], "assets": assets }))
}

