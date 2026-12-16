use crate::http::Resp;
use crate::http::pgstac::search::collect_named_scenes;
use crate::http::pgstac::validation::{
    in_degrees, parse_assets, parse_error, parse_limits, parse_lookup, parse_resample,
    point_coords, point_query_error,
};
use crate::http::pgstac::{
    Ctx, MAX_SCENES_PER_POINT, MosaicSource, PixelItemsQuery, db_error, engine_error,
    invalid_param, json_resp, missing_query_param, no_content, pixel_items,
};
use crate::http::query::{ParsedQuery, parse_bool};
use crate::pgstac_http::item_meta::asset_math_asked;
use crate::pgstac_http::query_params::{entry_selections, own_error, query_value};
use cogzilla_pgstac::{MosaicItem, PgStac};
use cogzilla_tiler::pgstac_ops::{AssetSpec, apply_point_asset_math, sample_mosaic_points};
use hyper::StatusCode;
use serde_json::{Value, json};
use std::sync::Arc;
pub(super) fn point_asset_math(
    doc: &mut Value,
    pairs: &[(String, String)],
) -> Result<(), cogzilla_tiler::TilerError> {
    if !asset_math_asked(pairs) {
        return Ok(());
    }
    let Ok(specs) = parse_assets(pairs) else {
        return Ok(());
    };
    let chosen = entry_selections(pairs);
    let as_band = query_value(pairs, "asset_as_band")
        .and_then(parse_bool)
        .unwrap_or(false);
    apply_point_asset_math(doc, &specs, chosen, as_band)
}

pub(in crate::http) fn point_asset_math_reads(
    pq: &mut ParsedQuery,
    pairs: &[(String, String)],
) -> Result<Vec<Option<Vec<u16>>>, Resp> {
    let Ok(specs) = parse_assets(pairs) else {
        return Ok(Vec::new());
    };
    let mut inputs = Vec::new();
    let entries: Vec<_> = pq.asset_entries.iter().filter(|e| e.listed).collect();
    for (slot, _) in crate::pgstac_http::query_params::named_band_selections(pairs) {
        let Some(bands) = entries.get(slot).and_then(|e| e.bands.as_ref()) else {
            return Err(super::bad_request("missing resolved point bands".into()));
        };
        inputs.resize(slot + 1, None);
        inputs[slot] = Some(bands.clone());
    }
    pq.asset_bidx.clear();
    pq.assets = specs.into_iter().map(|s| s.name).collect();
    pq.bidx.clear();
    pq.asset_exprs.clear();
    pq.forget_asset_entries();
    pq.asset_as_band = false;
    Ok(inputs)
}

const POINT_ITEMS_IN_FLIGHT: usize = 8;

pub(super) type PointJob = (String, Vec<(AssetSpec, String)>);

pub(super) fn collect_point_jobs(
    items: &[MosaicItem],
    specs: &[AssetSpec],
    selectors: &[(usize, String)],
) -> Result<Vec<PointJob>, Resp> {
    let names: Vec<String> = specs.iter().map(|spec| spec.name.clone()).collect();
    let named = collect_named_scenes(items, &names, MAX_SCENES_PER_POINT)?;
    named
        .into_iter()
        .zip(items)
        .map(|((name, hrefs), item)| {
            let mut resolved = specs.to_vec();
            super::validation::bind_named_bands(&mut resolved, selectors, std::iter::once(item))
                .map_err(|e| engine_error(&e))?;
            Ok((name, resolved.into_iter().zip(hrefs).collect()))
        })
        .collect()
}

pub(super) async fn point_values(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    source: MosaicSource<'_>,
    coord: &str,
    pq: &ParsedQuery,
    pairs: &[(String, String)],
) -> Resp {
    match point_values_inner(ctx, pg, source, coord, pq, pairs).await {
        Ok(r) | Err(r) => r,
    }
}

async fn point_values_inner(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    source: MosaicSource<'_>,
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
        Some(None) => {
            return Err(invalid_param(
                "query",
                "asset_as_band",
                "Input should be a valid boolean",
            ));
        }
    };
    let expression =
        crate::pgstac_http::query_params::request_expression(pairs).map(str::to_string);
    let (lon, lat) = in_degrees(pq, pairs, x, y)?;
    let mut limits = parse_limits(pairs)?;
    limits.items_limit = limits.items_limit.min(MAX_SCENES_PER_POINT as i32);
    limits.exitwhenfull = false;
    limits.skipcovered = false;
    let point = json!({ "type": "Point", "coordinates": [lon, lat] });
    let selectors = crate::pgstac_http::query_params::named_band_selections(pairs);
    let lookup = parse_lookup(pairs)?;
    let lookup = if selectors.is_empty() {
        lookup
    } else {
        cogzilla_pgstac::Lookup::Reference
    };
    let names: Vec<String> = specs.iter().map(|s| s.name.clone()).collect();
    let items = pixel_items(
        ctx,
        pg,
        &PixelItemsQuery {
            geometry: &point,
            source,
            limits,
            names: &names,
            grid: None,
            lookup,
        },
    )
    .await
    .map_err(|e| db_error(&e))?;
    if items.is_empty() {
        return Ok(no_content());
    }
    let jobs = collect_point_jobs(&items, &specs, &selectors)?;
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
    .map_err(|e| engine_error(&e))?;
    if assets.is_empty() {
        return Ok(no_content());
    }
    Ok(json_resp(
        StatusCode::OK,
        &json!({ "coordinates": [x, y], "assets": assets }),
    ))
}
