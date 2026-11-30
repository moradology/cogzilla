//! `/mosaicjson/*` and `/mosaic/*` route family handlers, unified across MosaicJSON,
//! registered `SceneCatalog`, and partitioned GeoParquet (#780).

mod routes;
mod tiles;

use super::*;
use cogzilla_catalog::catalog::CatalogScene;

/// Build a [`CatalogQuery`] from per-request [`ParsedQuery`] parameters.
pub(super) fn catalog_query_from_pq(
    pq: &ParsedQuery,
    bbox_3857: [f64; 4],
    grid: Option<cogzilla_raster::coverage::SampleGrid>,
) -> cogzilla_catalog::catalog::CatalogQuery {
    cogzilla_catalog::catalog::CatalogQuery {
        bbox_3857,
        grid,
        assets: pq.assets.clone(),
        datetime: pq.datetime.clone(),
        collections: pq.collections.clone(),
        filter: pq.filter.clone(),
        filter_lang: pq.filter_lang.clone(),
        scan_limit: pq.scan_limit,
        sort_by_datetime: pq.sort_by_datetime,
    }
}

enum ResolvedMosaic {
    MosaicJson(Arc<MosaicJsonCatalog>),
    Catalog { catalog: Arc<dyn SceneCatalog> },
}

impl ResolvedMosaic {
    fn as_catalog(&self) -> Arc<dyn SceneCatalog> {
        match self {
            Self::MosaicJson(mj) => mj.clone() as Arc<dyn SceneCatalog>,
            Self::Catalog { catalog } => Arc::clone(catalog),
        }
    }

    fn bounds_wgs84(&self) -> Option<[f64; 4]> {
        match self {
            Self::MosaicJson(mj) => Some(mj.bounds),
            Self::Catalog { catalog } => catalog.bounds_wgs84(),
        }
    }

    fn effective_bounds_wgs84(&self) -> [f64; 4] {
        self.bounds_wgs84()
            .unwrap_or([-180.0, -85.051129, 180.0, 85.051129])
    }

    fn minzoom(&self) -> u8 {
        match self {
            Self::MosaicJson(mj) => mj.minzoom,
            Self::Catalog { catalog } => catalog.minzoom(),
        }
    }

    fn maxzoom(&self) -> u8 {
        match self {
            Self::MosaicJson(mj) => mj.maxzoom,
            Self::Catalog { catalog } => catalog.maxzoom(),
        }
    }

    fn doc_version(&self) -> &str {
        match self {
            Self::MosaicJson(mj) => &mj.doc_version,
            Self::Catalog { catalog } => catalog.doc_version(),
        }
    }

    fn info_json(&self) -> serde_json::Value {
        match self {
            Self::MosaicJson(mj) => mj.info_json(),
            Self::Catalog { catalog } => catalog.info_json(),
        }
    }

    fn supports_named_assets(&self) -> bool {
        match self {
            Self::MosaicJson(_) => false,
            Self::Catalog { catalog } => catalog.supports_named_assets(),
        }
    }
}

#[derive(Clone)]
enum MosaicEndpoint {
    MosaicJson { url: Option<String> },
    NamedCatalog { name: String },
    StatelessGeoParquet { url: String },
}

impl MosaicEndpoint {
    fn prefix(&self) -> String {
        match self {
            Self::MosaicJson { .. } => "mosaicjson".to_string(),
            Self::NamedCatalog { name } => format!("mosaic/{name}"),
            Self::StatelessGeoParquet { .. } => "mosaic".to_string(),
        }
    }

    fn empty_tile_as_200(&self) -> bool {
        !matches!(self, Self::MosaicJson { .. })
    }

    fn wmts_title(&self) -> &str {
        match self {
            Self::MosaicJson { .. } => "MosaicJSON",
            Self::NamedCatalog { name } => name.as_str(),
            Self::StatelessGeoParquet { .. } => "GeoParquet Mosaic",
        }
    }

    async fn resolve(&self, engine: &TileEngine) -> Result<ResolvedMosaic, EngineError> {
        match self {
            Self::MosaicJson { url } => {
                let u = url
                    .as_deref()
                    .ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
                Ok(ResolvedMosaic::MosaicJson(load_mosaicjson(engine, u).await?))
            }
            Self::NamedCatalog { name } => {
                let catalog = engine
                    .get_catalog(name)
                    .ok_or_else(|| EngineError::NotFound(format!("mosaic catalog '{name}'")))?;
                Ok(ResolvedMosaic::Catalog { catalog })
            }
            Self::StatelessGeoParquet { url } => {
                let cat = resolve_geoparquet_catalog(
                    engine,
                    url,
                    cogzilla_catalog::geoparquet::GeoparquetOptions::default(),
                )
                .await?;
                Ok(ResolvedMosaic::Catalog {
                    catalog: cat as Arc<dyn SceneCatalog>,
                })
            }
        }
    }

    async fn resolve_optional(
        &self,
        engine: &TileEngine,
    ) -> Result<Option<ResolvedMosaic>, EngineError> {
        match self {
            Self::MosaicJson { url: None } => Ok(None),
            Self::MosaicJson { url: Some(u) } => {
                Ok(crate::engine::tolerate_asset_failure(load_mosaicjson(engine, u).await)?
                    .map(ResolvedMosaic::MosaicJson))
            }
            _ => self.resolve(engine).await.map(Some),
        }
    }
}

async fn query_scenes_wgs84(
    mosaic: &ResolvedMosaic,
    wgs_bbox: [f64; 4],
    pq: &ParsedQuery,
    grid: Option<cogzilla_raster::coverage::SampleGrid>,
) -> Result<(Vec<CatalogScene>, Vec<Vec<String>>), EngineError> {
    let catalog = mosaic.as_catalog();
    let allow_flat_fallback = !mosaic.supports_named_assets();
    let [w, s, e, n] = wgs_bbox;

    let mut scenes = if e > 180.0 || w > e {
        let e_wrapped = if e > 180.0 { e - 360.0 } else { e };
        let (mx0, my0) = lonlat_deg_to_mercator(w.clamp(-180.0, 180.0), s);
        let (mx1, my1) = lonlat_deg_to_mercator(180.0, n);
        let q1 = catalog_query_from_pq(
            pq,
            [mx0.min(mx1), my0.min(my1), mx0.max(mx1), my0.max(my1)],
            grid,
        );
        let mut out = catalog.query_scenes_3857_async(&q1).await?;

        let (wx0, wy0) = lonlat_deg_to_mercator(-180.0, s);
        let (wx1, wy1) = lonlat_deg_to_mercator(e_wrapped.clamp(-180.0, 180.0), n);
        let q2 = catalog_query_from_pq(
            pq,
            [wx0.min(wx1), wy0.min(wy1), wx0.max(wx1), wy0.max(wy1)],
            grid,
        );
        for sc in catalog.query_scenes_3857_async(&q2).await? {
            if !out.contains(&sc) {
                out.push(sc);
            }
        }
        out
    } else {
        let (mx0, my0) = lonlat_deg_to_mercator(w.clamp(-180.0, 180.0), s);
        let (mx1, my1) = lonlat_deg_to_mercator(e.clamp(-180.0, 180.0), n);
        let q = catalog_query_from_pq(
            pq,
            [mx0.min(mx1), my0.min(my1), mx0.max(mx1), my0.max(my1)],
            grid,
        );
        catalog.query_scenes_3857_async(&q).await?
    };

    let mut grouped = Vec::with_capacity(scenes.len());
    scenes.retain(|sc| {
        if let Some(hrefs) = sc.resolve_hrefs(&pq.assets, allow_flat_fallback)
            && !hrefs.is_empty()
        {
            grouped.push(hrefs);
            true
        } else {
            false
        }
    });
    Ok((scenes, grouped))
}

async fn query_scenes_3857(
    mosaic: &ResolvedMosaic,
    bbox_3857: [f64; 4],
    pq: &ParsedQuery,
    grid: Option<cogzilla_raster::coverage::SampleGrid>,
) -> Result<(Vec<CatalogScene>, Vec<Vec<String>>), EngineError> {
    let catalog = mosaic.as_catalog();
    let allow_flat_fallback = !mosaic.supports_named_assets();
    let q = catalog_query_from_pq(pq, bbox_3857, grid);
    let mut scenes = catalog.query_scenes_3857_async(&q).await?;
    let mut grouped = Vec::with_capacity(scenes.len());
    scenes.retain(|sc| {
        if let Some(hrefs) = sc.resolve_hrefs(&pq.assets, allow_flat_fallback)
            && !hrefs.is_empty()
        {
            grouped.push(hrefs);
            true
        } else {
            false
        }
    });
    Ok((scenes, grouped))
}

fn flatten_grouped_hrefs(grouped: &[Vec<String>]) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for scene in grouped {
        for href in scene {
            if seen.insert(href.clone()) {
                out.push(href.clone());
            }
        }
    }
    out
}

/// Shared GeoJSON `FeatureCollection` / `Feature` / `Geometry` zonal-statistics dispatcher used
/// by both single-epoch mosaics and multi-window temporal mosaic differencing.
pub(super) async fn dispatch_mosaic_geojson_stats<F, Fut>(
    body_bytes: &[u8],
    coord_crs: Option<&cogzilla_proj::CrsModel>,
    return_geometry: bool,
    ndjson: bool,
    compute_for_mask: Arc<F>,
) -> Result<Resp, EngineError>
where
    F: Fn(Arc<PolygonMask>, [f64; 4]) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<(serde_json::Value, Vec<String>), EngineError>>
        + Send
        + 'static,
{
    let mut geojson: serde_json::Value = serde_json::from_slice(body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    let fc_crs = match coord_crs {
        Some(c) => Some(c.clone()),
        None => crate::stats::extract_geojson_crs(&geojson)?,
    };
    if geojson.get("type").and_then(|v| v.as_str()) == Some("FeatureCollection") {
        let cfm = Arc::clone(&compute_for_mask);
        let used_batches =
            run_feature_collection_stats(&mut geojson, fc_crs.as_ref(), move |mask, bbox| {
                cfm(mask, bbox)
            })
            .await?;
        let mut x_assets = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for batch in used_batches {
            for a in batch {
                if seen.insert(a.clone()) {
                    x_assets.push(a);
                }
            }
        }
        Ok(super::statistics::format_statistics_response(
            geojson,
            return_geometry,
            ndjson,
            Some(&x_assets),
        ))
    } else {
        let (mask, bbox) = parse_feature_mask_or_null(&geojson, fc_crs.as_ref())?;
        let (stats, used) = compute_for_mask(Arc::new(mask), bbox).await?;
        let feat = if geojson.get("type").and_then(|v| v.as_str()) == Some("Feature") {
            if let Some(props) = geojson.get_mut("properties").and_then(|v| v.as_object_mut()) {
                props.insert("statistics".into(), stats);
            } else if let Some(obj) = geojson.as_object_mut() {
                obj.insert("properties".into(), serde_json::json!({"statistics": stats}));
            }
            geojson
        } else {
            serde_json::json!({
                "type": "Feature",
                "geometry": geojson,
                "properties": { "statistics": stats },
            })
        };
        Ok(super::statistics::format_statistics_response(
            feat,
            return_geometry,
            ndjson,
            Some(&used),
        ))
    }
}

fn is_temporal_mosaic_route(method: &Method, segs: &[&str]) -> bool {
    let sub: &[&str] = match segs {
        ["mosaicjson", rest @ ..] => rest,
        ["mosaic", "tiles", ..] => &segs[1..],
        ["mosaic", cat_name, rest @ ..] if *cat_name != "register" && *cat_name != "tiles" => rest,
        _ => return false,
    };
    match (method, sub) {
        (&Method::GET, ["point", _] | ["bbox", _] | ["bbox", _, _] | ["statistics"]) => true,
        (&Method::POST, ["points"] | ["profile"] | ["statistics"]) => true,
        (&Method::POST, [s]) if *s == "feature" || s.starts_with("feature.") => true,
        (&Method::POST, ["feature", _]) => true,
        (&Method::GET, ["tiles", _, zs, xs, ys] | ["tiles", zs, xs, ys])
            if parse_u8_like(zs).is_some()
                && parse_u32_like(xs).is_some()
                && parse_y_scale_ext(ys).is_some() =>
        {
            true
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
async fn handle_temporal_mosaic<B>(
    engine: Arc<TileEngine>,
    method: Method,
    segs: &[&str],
    pq: ParsedQuery,
    req: Request<B>,
    path: &str,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    if let Err(e) = super::mosaic_bitemporal::parse_window_specs(&pq) {
        return to_http_response(&engine, Err(e), if_none_match);
    }
    let (cat_res, sub): (Result<Arc<dyn SceneCatalog>, EngineError>, &[&str]) = match segs {
        ["mosaicjson", rest @ ..] => {
            let cat = match pq.urls.first().cloned() {
                Some(u) => {
                    super::mosaic_bitemporal::resolve_mosaic_catalog_for_url(&engine, &u, raw_query)
                        .await
                }
                None => Err(EngineError::BadRequest("missing ?url=".into())),
            };
            (cat, rest)
        }
        ["mosaic", "tiles", ..] => {
            let cat = if pq.urls.len() == 1 {
                super::mosaic_bitemporal::resolve_mosaic_catalog_for_url(
                    &engine, &pq.urls[0], raw_query,
                )
                .await
            } else {
                Err(EngineError::BadRequest(
                    "temporal mosaic differencing requires a single ?url= catalog".into(),
                ))
            };
            (cat, &segs[1..])
        }
        ["mosaic", cat_name, rest @ ..] => {
            let cat = engine.get_catalog(cat_name).ok_or_else(|| {
                EngineError::NotFound(format!("unknown mosaic catalog '{cat_name}'"))
            });
            (cat, rest)
        }
        _ => unreachable!(),
    };
    let catalog = match cat_res {
        Ok(c) => c,
        Err(e) => return to_http_response(&engine, Err(e), if_none_match),
    };
    let tile_parsed = if method == Method::GET {
        match sub {
            ["tiles", tms, zs, xs, ys] => Some((*tms, zs, xs, ys)),
            ["tiles", zs, xs, ys] => Some(("WebMercatorQuad", zs, xs, ys)),
            _ => None,
        }
    } else {
        None
    };
    if let Some((tms, zs, xs, ys)) = tile_parsed {
        let (Some(z), Some(x), Some((y, sc, ext))) = (
            parse_u8_like(zs),
            parse_u32_like(xs),
            parse_y_scale_ext(ys),
        ) else {
            return to_http_response(
                &engine,
                Err(EngineError::BadRequest("invalid mosaic tile coord".into())),
                if_none_match,
            );
        };
        return super::mosaic_bitemporal::render_temporal_mosaic_tile(
            &engine,
            catalog,
            tms,
            (z, x, y, sc, ext),
            &pq,
            path,
            raw_query,
            if_none_match,
        )
        .await;
    }
    super::mosaic_bitemporal::handle_catalog_subroute(
        engine,
        catalog,
        method,
        sub,
        pq,
        req,
        path,
        raw_query,
        if_none_match,
    )
    .await
}

pub(super) async fn handle<B>(
    ctx: RequestCtx<'_>,
    method: Method,
    segs: &[&str],
    pq: ParsedQuery,
    req: Request<B>,
) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let RequestCtx {
        engine,
        path,
        raw_query,
        host,
        forwarded_prefix,
        if_none_match,
    } = ctx;
    let engine = Arc::clone(engine);
    if pq.has_percentile_rescale() {
        return error_to_http_response(&EngineError::BadRequest(
            "rescale=auto / percentile rescale is not supported on multi-scene /mosaicjson or /mosaic routes; supply numeric min,max"
                .into(),
        ));
    }

    if pq.has_temporal_windows() && is_temporal_mosaic_route(&method, segs) {
        return Box::pin(handle_temporal_mosaic(
            engine,
            method,
            segs,
            pq,
            req,
            path,
            raw_query,
            if_none_match,
        ))
        .await;
    }

    if method == Method::POST && path == "/mosaic/register" {
        let res = routes::handle_register(&engine, forwarded_prefix, req).await;
        return to_http_response(&engine, res, if_none_match);
    }

    if method == Method::GET && segs.first() == Some(&"mosaic") && segs.get(1) == Some(&"tiles") {
        return routes::handle_dynamic_mosaic_tiles(
            &engine,
            segs,
            &pq,
            path,
            raw_query,
            if_none_match,
        )
        .await;
    }

    let (endpoint, sub): (MosaicEndpoint, &[&str]) = match segs {
        ["mosaicjson", rest @ ..] => (
            MosaicEndpoint::MosaicJson {
                url: pq.urls.first().cloned(),
            },
            rest,
        ),
        ["mosaic", cat_name, rest @ ..] if *cat_name != "tiles" && *cat_name != "register" => (
            MosaicEndpoint::NamedCatalog {
                name: (*cat_name).to_string(),
            },
            rest,
        ),
        _ => return json_error_resp(StatusCode::NOT_FOUND, path),
    };

    if matches!(sub, ["statistics"]) && matches!(method, Method::GET | Method::POST) {
        return match tiles::handle_mosaic_statistics(&engine, &endpoint, &method, pq, req).await {
            Ok(r) => r,
            Err(e) => error_to_http_response(&e),
        };
    }

    if method == Method::POST {
        let mut geo_meta = None;
        let mut x_assets = Vec::new();
        let res = match sub {
            ["validate"] => routes::handle_validate(req).await,
            ["points"] => async {
                let mosaic = endpoint.resolve(&engine).await?;
                let body_bytes = read_limited_body(req.into_body()).await?;
                analytics::handle_mosaic_catalog_points(
                    &engine,
                    mosaic.as_catalog().as_ref(),
                    &pq,
                    &body_bytes,
                )
                .await
            }
            .await,
            ["profile"] => async {
                let mosaic = endpoint.resolve(&engine).await?;
                let body_bytes = read_limited_body(req.into_body()).await?;
                analytics::handle_mosaic_catalog_profile(
                    &engine,
                    mosaic.as_catalog().as_ref(),
                    &pq,
                    raw_query,
                    &body_bytes,
                )
                .await
            }
            .await,
            [feat_ext] if *feat_ext == "feature" || feat_ext.starts_with("feature.") => {
                routes::handle_mosaic_feature(
                    &engine,
                    &endpoint,
                    &pq,
                    None,
                    feat_ext.strip_prefix("feature."),
                    segs.last().copied(),
                    req,
                    &mut geo_meta,
                    &mut x_assets,
                )
                .await
            }
            ["feature", dims_ext] => {
                routes::handle_mosaic_feature(
                    &engine,
                    &endpoint,
                    &pq,
                    Some(dims_ext),
                    None,
                    segs.last().copied(),
                    req,
                    &mut geo_meta,
                    &mut x_assets,
                )
                .await
            }
            _ => return method_not_allowed_for_sub(sub),
        };
        let mut resp = to_http_response(&engine, res, if_none_match);
        if let Some((bbox, epsg, is_crs84)) = geo_meta {
            attach_geo_headers(&mut resp, bbox, epsg, is_crs84);
        }
        attach_x_assets(&mut resp, &x_assets);
        return resp;
    }

    if method == Method::GET
        && !matches!(sub, ["validate" | "statistics" | "feature" | "points" | "profile", ..])
    {
        if let ["tiles", tms, zs, xs, ys] = sub
            && *ys != "assets"
        {
            return tiles::render_mosaic_endpoint_tile(
                &engine,
                &endpoint,
                tms,
                (zs, xs, ys),
                &pq,
                path,
                raw_query,
                segs.last().copied(),
                if_none_match,
            )
            .await;
        }
        if let ["tiles", zs, xs, ys] = sub {
            return tiles::render_mosaic_endpoint_tile(
                &engine,
                &endpoint,
                "WebMercatorQuad",
                (zs, xs, ys),
                &pq,
                path,
                raw_query,
                segs.last().copied(),
                if_none_match,
            )
            .await;
        }

        let mut geo_meta = None;
        let mut x_assets = Vec::new();
        let res = routes::handle_mosaic_get(
            &engine,
            &endpoint,
            sub,
            &pq,
            host,
            forwarded_prefix,
            path,
            raw_query,
            segs.last().copied(),
            &mut geo_meta,
            &mut x_assets,
        )
        .await;
        let mut resp = to_http_response(&engine, res, if_none_match);
        if let Some((bbox, epsg, is_crs84)) = geo_meta {
            attach_geo_headers(&mut resp, bbox, epsg, is_crs84);
        }
        attach_x_assets(&mut resp, &x_assets);
        return resp;
    }

    method_not_allowed_for_sub(sub)
}

fn method_not_allowed_for_sub(sub: &[&str]) -> Resp {
    let allow = if matches!(sub, ["validate" | "feature" | "points" | "profile", ..]) {
        "POST"
    } else if matches!(sub, ["statistics"]) {
        "GET, POST, HEAD"
    } else {
        "GET, HEAD"
    };
    method_not_allowed_resp(allow)
}

fn parse_string_list_json(v: &serde_json::Value) -> Vec<String> {
    match v {
        serde_json::Value::Array(arr) => arr
            .iter()
            .filter_map(|x| x.as_str().map(str::trim))
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect(),
        serde_json::Value::String(s) => s
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

fn geoparquet_opts_from_json(
    spec: &serde_json::Value,
) -> cogzilla_catalog::geoparquet::GeoparquetOptions {
    let mut opts = cogzilla_catalog::geoparquet::GeoparquetOptions::default();
    if let Some(v) = spec.get("assets") {
        opts.assets = parse_string_list_json(v);
    }
    if let Some(v) = spec.get("collections") {
        opts.collections = parse_string_list_json(v);
    }
    if let Some(n) = spec.get("scan_limit").and_then(|v| v.as_u64()) {
        opts.scan_limit = n as usize;
    }
    if let Some(b) = spec.get("sort_by_datetime").and_then(|v| v.as_bool()) {
        opts.sort_by_datetime = b;
    }
    opts
}

pub(super) fn geoparquet_opts_from_query(
    raw_query: &str,
) -> cogzilla_catalog::geoparquet::GeoparquetOptions {
    let pq = super::query::parse_query(Some(raw_query));
    let mut opts = cogzilla_catalog::geoparquet::GeoparquetOptions::default();
    if !pq.assets.is_empty() {
        opts.assets = pq.assets;
    }
    if !pq.collections.is_empty() {
        opts.collections = pq.collections;
    }
    if let Some(n) = pq.scan_limit {
        opts.scan_limit = n;
    }
    if let Some(b) = pq.sort_by_datetime {
        opts.sort_by_datetime = b;
    }
    opts
}

pub(super) async fn resolve_geoparquet_catalog(
    engine: &TileEngine,
    url: &str,
    opts: cogzilla_catalog::geoparquet::GeoparquetOptions,
) -> Result<Arc<cogzilla_catalog::geoparquet::GeoparquetCatalog>, EngineError> {
    let key = if opts.assets.is_empty()
        && opts.collections.is_empty()
        && opts.scan_limit == cogzilla_catalog::geoparquet::GeoparquetOptions::default().scan_limit
        && !opts.sort_by_datetime
    {
        url.to_string()
    } else {
        format!(
            "{url}|a={}|c={}|l={}|s={}",
            opts.assets.join(","),
            opts.collections.join(","),
            opts.scan_limit,
            opts.sort_by_datetime
        )
    };
    if let Some(cached) = engine.geoparquet_cache.get(&key) {
        return Ok(cached.value().clone());
    }
    let cat = cogzilla_catalog::geoparquet::GeoparquetCatalog::open(
        Arc::clone(&engine.store),
        url,
        opts,
    )
    .await?;
    if engine.geoparquet_cache.len() >= 64 {
        engine.geoparquet_cache.clear();
    }
    engine.geoparquet_cache.insert(key, Arc::clone(&cat));
    Ok(cat)
}
