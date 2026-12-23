use super::BandAlgorithmParseExt;
use crate::http::Resp;
use crate::http::pgstac::search::collect_named_scenes;
use crate::http::pgstac::validation::{
    MosaicQuery, check_coord_crs, check_mosaic_query, drawn_in_mercator, part_size_from_query,
};
use crate::http::pgstac::{
    Ctx, MAX_SCENES_PER_TILE, MosaicSource, PixelItemsQuery, db_error, detail, engine_error,
    invalid_param, json_resp, param_error, pixel_items,
};
use crate::http::query::ParsedQuery;
use crate::pgstac_http::mosaic_meta::{build_statistics_feature, build_statistics_response};
use crate::pgstac_http::query_params::parse_raw_stats_params;
use crate::pgstac_http::query_params::{
    error_parameter, extract_posted_geometries, parse_feature_or_fc_capped, query_value,
    sample_grid_for_part,
};
use crate::pgstac_http::search_meta::bbox_polygon;
use crate::stats::PolygonMask;
use bytes::Bytes;
use cogzilla_pgstac::{Lookup, PgStac};
use cogzilla_tiler::TilerError;
use cogzilla_tiler::lonlat_deg_to_mercator;
use cogzilla_tiler::pgstac_ops::{
    BandAlgorithm, PartSize, StatsPlanesParams, burn_polygon_counts,
    compute_band_statistics_from_planes, compute_feature_stats_planes, polygons_of_collection,
    resolve_empty_stats_descriptions, rings_on_grid,
};
use cogzilla_tiler::zonal_grid::{Bins, StatsOptions, band_statistics};
use hyper::StatusCode;
use hyper::header::{CONTENT_TYPE, HeaderValue};
use serde_json::Value;

pub(super) fn stats_options(pairs: &[(String, String)]) -> Result<(StatsOptions, usize), Resp> {
    let raw = parse_raw_stats_params(pairs).map_err(param_error)?;
    let mut opts = StatsOptions {
        categorical: raw.categorical,
        categories: raw.categories,
        ..StatsOptions::default()
    };
    if !raw.percentiles.is_empty() {
        opts.percentiles = raw.percentiles;
    }
    if let Some(v) = raw.histogram_bins_raw.as_deref() {
        opts.bins =
            match crate::http::query::parse_histogram_bins_spec(v, 65_536, usize::MAX, false) {
                Ok(crate::http::query::HistogramBinsSpec::Count(n)) => {
                    Bins::Count(n.get() as usize)
                }
                Ok(crate::http::query::HistogramBinsSpec::Edges(edges)) => Bins::Edges(edges),
                Err(_) => {
                    return Err(invalid_param(
                        "query",
                        "histogram_bins",
                        r"String should match pattern '^\d+(,\d+)*$'",
                    ));
                }
            };
    }
    if let Some(v) = raw.histogram_range_raw.as_deref() {
        opts.range = Some(
            crate::http::query::parse_histogram_range_strict(v, true).map_err(|_| {
                invalid_param(
                    "query",
                    "histogram_range",
                    "Input should be two numbers, the lower one first",
                )
            })?,
        );
    }
    Ok((opts, raw.cover_scale))
}

struct StatsRequest<'a> {
    pub(super) query: MosaicQuery,
    pub(super) size: PartSize,
    pub(super) opts: StatsOptions,
    pub(super) cover_scale: usize,
    pub(super) expression: Option<&'a str>,
    pub(super) unscale: bool,
    pub(super) nodata: Option<f64>,
    pub(super) mercator: bool,
    pub(super) single: bool,
    pub(super) algorithm: Option<BandAlgorithm>,
}

async fn feature_statistics(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    source: MosaicSource<'_>,
    feature: &Value,
    req: &StatsRequest<'_>,
) -> Result<Option<(Value, Vec<String>)>, Resp> {
    let (mask, bbox) = PolygonMask::from_geojson(&polygons_of_collection(feature))
        .map_err(|e| engine_error(&e.into()))?;
    let names: Vec<String> = req.query.assets.iter().map(|a| a.name.clone()).collect();
    let lookup = if req.query.lookup == Lookup::Lean {
        Lookup::Lean
    } else {
        Lookup::Reference
    };
    let sampled = if req.mercator {
        None
    } else {
        sample_grid_for_part(req.size, bbox)
    };
    let search_box = bbox_polygon(bbox);
    let on_grid = |lon: f64, lat: f64| {
        if req.mercator {
            lonlat_deg_to_mercator(lon, lat)
        } else {
            (lon, lat)
        }
    };
    let ((w, s), (e, n)) = (on_grid(bbox[0], bbox[1]), on_grid(bbox[2], bbox[3]));
    let bbox = [w, s, e, n];
    if bbox.iter().any(|c| !c.is_finite()) {
        return Err(detail(
            StatusCode::BAD_REQUEST,
            "the feature reaches past the edge of Web Mercator, 85.05 degrees north or south",
        ));
    }
    let items = pixel_items(
        ctx,
        pg,
        &PixelItemsQuery {
            geometry: &search_box,
            source,
            limits: req.query.limits,
            names: &names,
            grid: sampled,
            lookup,
        },
    )
    .await
    .map_err(|e| db_error(&e))?;
    if items.is_empty() {
        return Ok(None);
    }
    let assets = req
        .query
        .resolved_assets(items.iter().take(MAX_SCENES_PER_TILE))
        .map_err(|e| engine_error(&e))?;
    let scenes = collect_named_scenes(&items, &names, MAX_SCENES_PER_TILE)?;
    let engine = ctx.engine;
    let computed: Result<Option<(Value, Vec<String>)>, TilerError> = async {
        let params = StatsPlanesParams {
            assets: &assets,
            asset_as_band: req.query.asset_as_band,
            resampling: req.query.resampling,
            reproject: req.query.reproject,
            selection: req.query.selection,
            quality_expr: req.query.quality_expr.as_deref(),
            size: req.size,
            bbox,
            mercator: req.mercator,
            expression: req.expression,
            single: req.single,
            algorithm: req.algorithm.as_ref(),
            unscale: req.unscale,
            nodata: req.nodata,
            cover_scale: req.cover_scale,
        };
        let Some(planes) = compute_feature_stats_planes(
            &engine.tiler,
            scenes,
            &mask,
            &params,
            burn_polygon_counts,
        )
        .await?
        else {
            return Ok(None);
        };
        let (width, height) = (planes.width, planes.height);
        let rings = rings_on_grid(&mask, planes.bounds, (width, height), req.mercator);
        let (opts, cover_scale, single) = (req.opts.clone(), req.cover_scale, req.single);
        let (stats, used) = engine
            .store
            .run_heavy_cpu(move || {
                let planes = planes;
                let stats = compute_band_statistics_from_planes(
                    planes.canvas,
                    &planes.descriptions,
                    &rings,
                    width,
                    height,
                    &opts,
                    cover_scale,
                    single,
                )?;
                Ok::<_, cogzilla_tiler::TilerError>((stats, planes.used))
            })
            .await??;
        Ok(Some((stats, used)))
    }
    .await;
    computed.map_err(|e| engine_error(&e))
}

pub(super) fn parse_stats_features(
    body: Option<&Bytes>,
    as_posted: Option<&Bytes>,
) -> Result<(Vec<Value>, bool, Vec<Value>), Resp> {
    let (features, single) = parse_feature_or_fc_capped(
        body.map(Bytes::as_ref),
        crate::http::request_helpers::max_statistics_features(),
    )
    .map_err(param_error)?;
    let posted = extract_posted_geometries(as_posted.map(Bytes::as_ref));
    Ok((features, single, posted))
}

pub(super) fn geojson_stats_resp(out: Vec<Value>, single: bool) -> Resp {
    let mut resp = json_resp(StatusCode::OK, &build_statistics_response(out, single));
    resp.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static("application/geo+json"),
    );
    resp
}

pub(super) async fn mosaic_statistics(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    source: MosaicSource<'_>,
    body: Option<&Bytes>,
    as_posted: Option<&Bytes>,
    mut pq: ParsedQuery,
    pairs: &[(String, String)],
) -> Resp {
    let res: Result<Resp, Resp> = async {
        const OWN: [&str; 8] = ["width", "height", "categorical", "c", "p", "histogram_bins", "histogram_range", "cover_scale"];
        pq.errors.retain(|e| !error_parameter(e).is_some_and(|name| OWN.contains(&name)));
        let query = check_mosaic_query(&pq, pairs)?;
        check_coord_crs(&pq, pairs)?;
        let mercator = drawn_in_mercator(pairs, false)?;
        let mut algorithm = None;
        let index_math = match query_value(pairs, "algorithm").map(str::to_ascii_lowercase).as_deref() {
            None => None,
            Some("normalizedindex") if crate::pgstac_http::query_params::request_expression(pairs).is_none() => Some("(b2 - b1) / (b2 + b1)"),
            Some(name) => match BandAlgorithm::parse(name, query_value(pairs, "algorithm_params")) {
                Ok(Some(a)) => { algorithm = Some(a); None }
                Ok(None) => return Err(detail(StatusCode::BAD_REQUEST, format!("algorithm '{name}' is not supported on statistics routes (normalizedIndex is not with `expression`)"))),
                Err(err) => return Err(engine_error(&err)),
            },
        };
        let size = part_size_from_query(pairs)?;
        let (opts, cover_scale) = stats_options(pairs)?;
        let (features, single, posted) = parse_stats_features(body, as_posted)?;
        let req = StatsRequest {
            query, size, opts, cover_scale,
            expression: index_math.or_else(|| crate::pgstac_http::query_params::request_expression(pairs)),
            single: index_math.is_some() || algorithm.as_ref().is_some_and(BandAlgorithm::float32),
            algorithm, unscale: pq.unscale, nodata: pq.nodata, mercator,
        };
        let mut results: Vec<Option<(Value, Vec<String>)>> = Vec::with_capacity(features.len());
        for feature in &features {
            results.push(feature_statistics(ctx, pg, source, feature, &req).await?);
        }
        let empty_bands: Option<Vec<(String, String)>> = if results.iter().any(Option::is_none) {
            if let Some(bands) = results.iter().find_map(|res| {
                let (stats, _) = res.as_ref()?;
                let obj = stats.as_object()?;
                if obj.is_empty() {
                    return None;
                }
                Some(
                    obj.iter()
                        .map(|(k, v)| {
                            let desc = v
                                .get("description")
                                .and_then(Value::as_str)
                                .unwrap_or(k.as_str())
                                .to_string();
                            (k.clone(), desc)
                        })
                        .collect::<Vec<_>>(),
                )
            }) {
                Some(bands)
            } else {
                let names: Vec<String> = req.query.assets.iter().map(|a| a.name.clone()).collect();
                let lookup = if req.query.lookup == Lookup::Lean { Lookup::Lean } else { Lookup::Reference };
                let mut probe_limits = req.query.limits;
                probe_limits.items_limit = 1;
                probe_limits.exitwhenfull = false;
                probe_limits.skipcovered = false;
                let world_box = bbox_polygon([-180.0, -90.0, 180.0, 90.0]);
                let probe_items = pixel_items(
                    ctx,
                    pg,
                    &PixelItemsQuery {
                        geometry: &world_box,
                        source,
                        limits: probe_limits,
                        names: &names,
                        grid: None,
                        lookup,
                    },
                )
                .await
                .map_err(|e| db_error(&e))?;
                let probe_scenes = if probe_items.is_empty() {
                    Vec::new()
                } else {
                    collect_named_scenes(&probe_items, &names, 1)?
                };
                let assets = req.query.resolved_assets(probe_items.iter().take(1)).map_err(|e| engine_error(&e))?;
                Some(
                    resolve_empty_stats_descriptions(
                        &ctx.engine.tiler,
                        &probe_scenes,
                        &assets,
                        req.query.asset_as_band,
                        req.expression,
                        req.query.selection,
                        req.nodata,
                    )
                    .await
                    .map_err(|e| engine_error(&e))?,
                )
            }
        } else {
            None
        };
        let mut out = Vec::with_capacity(features.len());
        for (nth, (feature, res)) in features.iter().zip(results).enumerate() {
            let (stats, used) = match res {
                Some(pair) => pair,
                None => {
                    let mut map = serde_json::Map::new();
                    for (key, desc) in empty_bands.as_deref().unwrap_or(&[]) {
                        map.insert(key.clone(), band_statistics(&[], &[], desc, &req.opts));
                    }
                    (Value::Object(map), Vec::new())
                }
            };
            out.push(build_statistics_feature(feature, posted.get(nth), stats, ctx.only.is_none().then_some(used), true));
        }
        Ok(geojson_stats_resp(out, single))
    }.await;
    match res {
        Ok(r) | Err(r) => r,
    }
}
