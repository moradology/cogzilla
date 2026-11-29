//! `/mosaicjson/*` and `/mosaic/*` route family handlers (extracted from `http.rs` for #419,
//! unified across MosaicJSON and registered `SceneCatalog` / partitioned GeoParquet in #780).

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
    Catalog {
        catalog: Arc<dyn SceneCatalog>,
    },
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
    MosaicJson {
        url: Option<String>,
    },
    NamedCatalog {
        name: String,
    },
    StatelessGeoParquet {
        url: String,
    },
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
                let mj = load_mosaicjson(engine, u).await?;
                Ok(ResolvedMosaic::MosaicJson(mj))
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

    async fn resolve_optional(&self, engine: &TileEngine) -> Result<Option<ResolvedMosaic>, EngineError> {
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
                    super::mosaic_bitemporal::resolve_mosaic_catalog_for_url(
                        &engine, &u, raw_query,
                    )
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

    // ------------------------------------------------------------------------
    // Dynamic registration of spatial catalogs (MosaicJSON, STAC FeatureCollection,
    // JSON array, live STAC-API POST /search, or single/partitioned/Hive/Iceberg GeoParquet):
    //   POST /mosaic/register
    // ------------------------------------------------------------------------
    if method == Method::POST && path == "/mosaic/register" {
        let res: Result<(Bytes, &'static str), EngineError> = async {
            let body_bytes = read_limited_body(req.into_body()).await?;
            let spec: serde_json::Value = serde_json::from_slice(&body_bytes)
                .map_err(|e| EngineError::BadRequest(format!("invalid JSON body: {e}")))?;
            let name = spec
                .get("name")
                .and_then(|v| v.as_str())
                .filter(|s| {
                    !s.is_empty()
                        && *s != "tiles"
                        && *s != "register"
                        && !s.contains('/')
                        && !s.contains('?')
                        && !s.contains('#')
                        && !s.chars().any(|c| c.is_whitespace())
                })
                .ok_or_else(|| {
                    EngineError::BadRequest("missing valid 'name' for mosaic catalog".into())
                })?
                .to_string();

            let catalog: Arc<dyn SceneCatalog> = if let Some(cat_val) = spec.get("catalog") {
                load_catalog_json_str(&cat_val.to_string()).map_err(EngineError::BadRequest)?
            } else if let Some(search_url) = spec.get("stac_api_url").and_then(|v| v.as_str()) {
                cogzilla_io::check_uri_allowed(search_url)?;
                let mut search_body = serde_json::Map::new();
                for k in ["collections", "bbox", "datetime", "limit", "query", "filter"] {
                    if let Some(v) = spec.get(k) {
                        search_body.insert(k.to_string(), v.clone());
                    }
                }
                let resp = engine
                    .store
                    .client
                    .post(search_url)
                    .header("content-type", "application/json")
                    .body(serde_json::Value::Object(search_body).to_string())
                    .send()
                    .await
                    .map_err(|e| match cogzilla_io::io_error_from_reqwest(e) {
                        io_err if io_err.is_fatal() => EngineError::Io(io_err),
                        other => {
                            EngineError::BadRequest(format!("STAC API search failed: {other}"))
                        }
                    })?;
                if !resp.status().is_success() {
                    return Err(EngineError::BadRequest(format!(
                        "STAC API search returned HTTP {}",
                        resp.status()
                    )));
                }
                let body_bytes = cogzilla_io::read_response_capped(resp, MAX_POST_BODY_BYTES)
                    .await
                    .map_err(|e| {
                        EngineError::BadRequest(format!("STAC API response read failed: {e}"))
                    })?;
                let text = String::from_utf8_lossy(&body_bytes);
                load_catalog_json_str(&text).map_err(EngineError::BadRequest)?
            } else if let Some(gp_url) = spec
                .get("geoparquet_url")
                .and_then(|v| v.as_str())
                .or_else(|| {
                    spec.get("url")
                        .and_then(|v| v.as_str())
                        .filter(|u| cogzilla_catalog::geoparquet::is_geoparquet_catalog_uri(u))
                })
            {
                let opts = geoparquet_opts_from_json(&spec);
                cogzilla_catalog::geoparquet::GeoparquetCatalog::open(
                    Arc::clone(&engine.store),
                    gp_url,
                    opts,
                )
                .await?
            } else {
                return Err(EngineError::BadRequest(
                    "expected 'catalog', 'stac_api_url', or 'geoparquet_url' in /mosaic/register body"
                        .into(),
                ));
            };

            let count = catalog.len();
            let bounds = catalog.bounds_wgs84();
            if engine.catalog_count() >= 256 && engine.get_catalog(&name).is_none() {
                return Err(EngineError::BadRequest(
                    "maximum registered mosaic catalogs (256) reached".into(),
                ));
            }
            engine.register_catalog(name.clone(), catalog);
            engine.tile_cache.clear();
            let mut resp_json = serde_json::json!({
                "name": name,
                "scenes": count,
                "tiles_url": format!("{forwarded_prefix}/mosaic/{name}/tiles/WebMercatorQuad/{{z}}/{{x}}/{{y}}.png"),
            });
            if let Some(b) = bounds
                && let Some(obj) = resp_json.as_object_mut()
            {
                obj.insert("bounds".into(), serde_json::json!(b));
            }
            Ok((Bytes::from(resp_json.to_string()), "application/json"))
        }
        .await;
        return to_http_response(&engine, res, if_none_match);
    }

    // ------------------------------------------------------------------------
    // Dynamic early-exit COG mosaic & stateless GeoParquet tiles:
    //   GET /mosaic/tiles/{tileMatrixSetId}/{z}/{x}/{y}[@scale][.{ext}]?url=a&url=b&...
    //   GET /mosaic/tiles/{z}/{x}/{y}[@scale][.{ext}]?url=a&url=b&...
    // ------------------------------------------------------------------------
    if method == Method::GET && segs.first() == Some(&"mosaic") && segs.get(1) == Some(&"tiles") {
        let raw_parsed = match segs {
            ["mosaic", "tiles", tms, zs, xs, ys] => Some((*tms, *zs, *xs, *ys)),
            ["mosaic", "tiles", zs, xs, ys] => Some(("WebMercatorQuad", *zs, *xs, *ys)),
            _ => None,
        };
        let parsed = raw_parsed.map(|(tms, zs, xs, ys)| {
            (tms, zs, xs, ys, parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys))
        });
        if pq.urls.len() == 1
            && cogzilla_catalog::geoparquet::is_geoparquet_catalog_uri(&pq.urls[0])
            && let Some((tms, zs, xs, ys, Some(_), Some(_), Some(_))) = parsed
        {
            let endpoint = MosaicEndpoint::StatelessGeoParquet {
                url: pq.urls[0].clone(),
            };
            return render_mosaic_endpoint_tile(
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
        if let Some(("WebMercatorQuad", _, _, _, Some(z), Some(x), Some((y, sc, ext)))) = parsed {
            let cache_key = format!("{path}?{raw_query}");
            if z > 30 {
                return to_http_response(
                    &engine,
                    Err(EngineError::BadRequest(format!(
                        "invalid zoom level z={z} (expected 0..=30)"
                    ))),
                    if_none_match,
                );
            } else if pq.urls.is_empty() {
                return to_http_response(
                    &engine,
                    Err(EngineError::BadRequest(
                        "missing required ?url= parameter(s) for /mosaic/tiles".into(),
                    )),
                    if_none_match,
                );
            } else if pq.urls.len() > 16 {
                return to_http_response(
                    &engine,
                    Err(EngineError::BadRequest(format!(
                        "too many ?url= parameters ({}; max 16)",
                        pq.urls.len()
                    ))),
                    if_none_match,
                );
            }
            if let Err(e) = engine.store.ensure_uris_fresh(&pq.urls).await {
                engine.sync_tile_cache_epoch();
                if !matches!(
                    e.root(),
                    cogzilla_io::IoError::Fs(io) if io.kind() == std::io::ErrorKind::NotFound
                ) {
                    return to_http_response(&engine, Err(EngineError::Io(e)), if_none_match);
                }
            } else {
                engine.sync_tile_cache_epoch();
            }
            let failed_assets = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
            let failed_assets_inner = failed_assets.clone();
            let cached = engine
                .tile_cache
                .get_or_render(cache_key, || async {
                    let first_cog = open_first_mosaic_cog(&engine, &pq.urls).await?;
                    let db = first_cog.index.full_res().samples_per_pixel;
                    let st = first_cog.index.full_res().sample_type;
                    let (mut treq, ct) = build_tile_request(
                        Some(&engine),
                        TileCoord { z, x, y },
                        sc,
                        ext,
                        &pq,
                        db,
                        st,
                        false,
                        Some(&first_cog),
                    )?;
                    validate_mosaic_tile_params(&pq, treq.tile_size)?;
                    if matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy) {
                        treq.format = geotiff_render_format(
                            treq.format,
                            ct,
                            &pq,
                            Some(&first_cog),
                            &treq.bands,
                            st,
                            pq.return_mask && pq.pixel_selection == Selection::First,
                        );
                    }
                    let ts = treq.tile_size;
                    let fmt = treq.format;
                    let out_dim = (ts as f32 + 2.0 * pq.buffer).round() as u32;
                    let buf_bbox = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, ts);
                    let mut failed = Vec::new();
                    let b = render_mosaic_tile_styled(
                        &engine,
                        &pq.urls,
                        treq,
                        &pq,
                        first_cog.index.color_map.is_some(),
                        &mut failed,
                    )
                    .await?;
                    if !failed.is_empty() {
                        *failed_assets_inner.lock().unwrap_or_else(|e| e.into_inner()) = failed;
                    }
                    let b = wrap_geotiff_fmt(
                        b,
                        ct,
                        fmt,
                        out_dim,
                        out_dim,
                        buf_bbox,
                        3857,
                        pq.return_mask,
                        pq.geotiff_write_options(),
                    );
                    let b = mosaic_array_in_its_type(
                        &engine,
                        array_asked(&pq, segs.last()),
                        &pq.urls,
                        pq.pixel_selection,
                        b,
                    )
                    .await;
                    Ok((b, ct))
                })
                .await;
            let mut resp = to_http_response_cached(&engine, cached, if_none_match);
            let failed = failed_assets
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            attach_x_failed_assets(&mut resp, &failed);
            attach_tile_geo_headers(&mut resp, "WebMercatorQuad", z, x, y, sc, &pq);
            if resp.status() == StatusCode::OK {
                let ok_assets: Vec<String> = pq
                    .urls
                    .iter()
                    .filter(|a| !failed.contains(a))
                    .cloned()
                    .collect();
                attach_x_assets(&mut resp, &ok_assets);
            }
            return resp;
        }
        return to_http_response(
            &engine,
            Err(EngineError::BadRequest(
                "invalid /mosaic/tiles coordinate path".into(),
            )),
            if_none_match,
        );
    }

    // ------------------------------------------------------------------------
    // Unified Router for `/mosaicjson/*` AND `/mosaic/{name}/*`
    // ------------------------------------------------------------------------
    let (endpoint, sub): (MosaicEndpoint, &[&str]) = match segs {
        ["mosaicjson", rest @ ..] => (
            MosaicEndpoint::MosaicJson {
                url: pq.urls.first().cloned(),
            },
            rest,
        ),
        ["mosaic", cat_name, rest @ ..]
            if *cat_name != "tiles" && *cat_name != "register" =>
        {
            (
                MosaicEndpoint::NamedCatalog {
                    name: (*cat_name).to_string(),
                },
                rest,
            )
        }
        _ => return json_error_resp(StatusCode::NOT_FOUND, path),
    };

    if matches!(sub, ["statistics"]) && matches!(method, Method::GET | Method::POST) {
        return match handle_mosaic_statistics(&engine, &endpoint, &method, pq, req).await {
            Ok(r) => r,
            Err(e) => error_to_http_response(&e),
        };
    }

    if method == Method::POST {
        let mut geo_meta: Option<([f64; 4], Option<u16>, bool)> = None;
        let mut x_assets: Vec<String> = Vec::new();
        let res: Result<(Bytes, &'static str), EngineError> = match sub {
            ["validate"] => async {
                let body_bytes = read_limited_body(req.into_body()).await?;
                let text = std::str::from_utf8(&body_bytes)
                    .map_err(|e| EngineError::BadRequest(format!("invalid UTF-8 body: {e}")))?;
                let mj =
                    MosaicJsonCatalog::from_json_str(text).map_err(EngineError::BadRequest)?;
                let clean = strip_null_object_fields(mj.raw_json.clone());
                Ok((Bytes::from(clean.to_string()), "application/json"))
            }
            .await,
            ["points"] => async {
                let mosaic = endpoint.resolve(&engine).await?;
                let catalog = mosaic.as_catalog();
                let body_bytes = read_limited_body(req.into_body()).await?;
                analytics::handle_mosaic_catalog_points(&engine, catalog.as_ref(), &pq, &body_bytes)
                    .await
            }
            .await,
            ["profile"] => async {
                let mosaic = endpoint.resolve(&engine).await?;
                let catalog = mosaic.as_catalog();
                let body_bytes = read_limited_body(req.into_body()).await?;
                analytics::handle_mosaic_catalog_profile(
                    &engine,
                    catalog.as_ref(),
                    &pq,
                    raw_query,
                    &body_bytes,
                )
                .await
            }
            .await,
            [feat_ext] if *feat_ext == "feature" || feat_ext.starts_with("feature.") => async {
                let mosaic = endpoint.resolve(&engine).await?;
                let body_bytes = read_limited_body(req.into_body()).await?;
                let geojson: serde_json::Value = serde_json::from_slice(&body_bytes)
                    .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
                let (mask, bbox) =
                    PolygonMask::from_geojson_in_crs(&geojson, pq.coord_crs.as_ref())?;
                let (_, scenes) = query_scenes_wgs84(&mosaic, bbox, &pq, None).await?;
                let ext = feat_ext
                    .strip_prefix("feature.")
                    .or(pq.format_param.as_deref())
                    .unwrap_or("png");
                let (fmt, ct) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality)?;
                let (dst_crs, dst_epsg) = resolve_bbox_dst_crs(&pq)
                    .unwrap_or((cogzilla_proj::CrsModel::Geographic, 4326));
                let out_bbox = if pq.coord_crs_epsg == Some(dst_epsg) {
                    mask.raw_bbox
                } else if let Some(b) = mask.bbox_in_crs(&dst_crs) {
                    b
                } else {
                    reproject_wgs84_bounds(bbox, &dst_crs)?
                };
                let (def_w, def_h) = aspect_preserving_dims(out_bbox, pq.max_size);
                let (out_w, out_h) = resolve_query_dims(def_w, def_h, pq.width, pq.height);
                let mask_opt = pq.shape_mask.then_some(&mask);
                let (data, used) = render_mosaic_scenes_bbox_composite(
                    &engine,
                    &scenes,
                    out_bbox,
                    &dst_crs,
                    out_w,
                    out_h,
                    mask_opt,
                    &pq,
                    fmt,
                    ct,
                    dst_epsg,
                )
                .await?;
                let data = mosaic_array_in_its_type(
                    &engine,
                    array_asked(&pq, segs.last()),
                    &used,
                    pq.pixel_selection,
                    data,
                )
                .await;
                x_assets = used;
                geo_meta = Some((out_bbox, Some(dst_epsg), false));
                Ok((data, ct))
            }
            .await,
            ["feature", dims_ext] => async {
                let (out_w, out_h, ext_opt) =
                    parse_wxh_ext(dims_ext).map_err(EngineError::BadRequest)?;
                let mosaic = endpoint.resolve(&engine).await?;
                let body_bytes = read_limited_body(req.into_body()).await?;
                let geojson: serde_json::Value = serde_json::from_slice(&body_bytes)
                    .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
                let (mask, bbox) =
                    PolygonMask::from_geojson_in_crs(&geojson, pq.coord_crs.as_ref())?;
                let (_, scenes) = query_scenes_wgs84(&mosaic, bbox, &pq, None).await?;
                let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
                let (fmt, ct) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality)?;
                let (dst_crs, dst_epsg) = resolve_bbox_dst_crs(&pq)
                    .unwrap_or((cogzilla_proj::CrsModel::Geographic, 4326));
                let out_bbox = if pq.coord_crs_epsg == Some(dst_epsg) {
                    mask.raw_bbox
                } else if let Some(b) = mask.bbox_in_crs(&dst_crs) {
                    b
                } else {
                    reproject_wgs84_bounds(bbox, &dst_crs)?
                };
                let mask_opt = pq.shape_mask.then_some(&mask);
                let (data, used) = render_mosaic_scenes_bbox_composite(
                    &engine,
                    &scenes,
                    out_bbox,
                    &dst_crs,
                    out_w,
                    out_h,
                    mask_opt,
                    &pq,
                    fmt,
                    ct,
                    dst_epsg,
                )
                .await?;
                let data = mosaic_array_in_its_type(
                    &engine,
                    array_asked(&pq, segs.last()),
                    &used,
                    pq.pixel_selection,
                    data,
                )
                .await;
                x_assets = used;
                geo_meta = Some((out_bbox, Some(dst_epsg), false));
                Ok((data, ct))
            }
            .await,
            _ => {
                return method_not_allowed_for_sub(sub);
            }
        };
        let mut resp = to_http_response(&engine, res, if_none_match);
        if let Some((bbox, epsg, is_crs84)) = geo_meta {
            attach_geo_headers(&mut resp, bbox, epsg, is_crs84);
        }
        attach_x_assets(&mut resp, &x_assets);
        return resp;
    }

    if method == Method::GET && !matches!(sub, ["validate" | "statistics" | "feature" | "points" | "profile", ..]) {
        if let ["tiles", tms, zs, xs, ys] = sub
            && *ys != "assets"
        {
            return render_mosaic_endpoint_tile(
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
            return render_mosaic_endpoint_tile(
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

        let prefix = endpoint.prefix();
        let mut geo_meta: Option<([f64; 4], Option<u16>, bool)> = None;
        let mut x_assets: Vec<String> = Vec::new();
        let res: Result<(Bytes, &'static str), EngineError> = match sub {
            [] => async {
                let mosaic = endpoint.resolve(&engine).await?;
                match mosaic {
                    ResolvedMosaic::MosaicJson(mj) => {
                        let clean = strip_null_object_fields(mj.raw_json.clone());
                        Ok((Bytes::from(clean.to_string()), "application/json"))
                    }
                    ResolvedMosaic::Catalog { catalog } => {
                        Ok((Bytes::from(catalog.info_json().to_string()), "application/json"))
                    }
                }
            }
            .await,
            ["viewer"] => {
                if let MosaicEndpoint::NamedCatalog { ref name } = endpoint
                    && engine.get_catalog(name).is_none()
                {
                    return to_http_response(
                        &engine,
                        Err(EngineError::NotFound(format!("mosaic catalog '{name}'"))),
                        if_none_match,
                    );
                }
                let tj_url =
                    format!("{forwarded_prefix}/{prefix}/WebMercatorQuad/tilejson.json?{raw_query}");
                Ok((Bytes::from(build_map_html(&tj_url)), "text/html; charset=utf-8"))
            }
            ["info"] => async {
                let mosaic = endpoint.resolve(&engine).await?;
                let mut info = mosaic.info_json();
                if let Some(b) = mosaic.bounds_wgs84() {
                    apply_info_bounds_crs(&mut info, b, pq.bounds_crs.as_ref())?;
                }
                Ok((Bytes::from(info.to_string()), "application/json"))
            }
            .await,
            ["info.geojson"] => async {
                let mosaic = endpoint.resolve(&engine).await?;
                let mut props = mosaic.info_json();
                let b = mosaic.effective_bounds_wgs84();
                apply_info_bounds_crs(&mut props, b, pq.bounds_crs.as_ref())?;
                let [w, s, e, n] = b;
                let feat = serde_json::json!({
                    "type": "Feature",
                    "bbox": b,
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]
                    },
                    "properties": props
                });
                Ok((Bytes::from(feat.to_string()), "application/geo+json"))
            }
            .await,
            ["assets"] => async {
                let mosaic = endpoint.resolve(&engine).await?;
                let (_, grouped) = if let Some(b) = pq.bbox_param {
                    let b = resolve_input_bbox(b, pq.coord_crs.as_ref())?;
                    let wgs_bbox = bbox_to_wgs84(b, pq.coord_crs.as_ref())?;
                    query_scenes_wgs84(&mosaic, wgs_bbox, &pq, None).await?
                } else {
                    query_scenes_wgs84(&mosaic, mosaic.effective_bounds_wgs84(), &pq, None).await?
                };
                let assets = flatten_grouped_hrefs(&grouped);
                Ok((
                    Bytes::from(serde_json::json!(assets).to_string()),
                    "application/json",
                ))
            }
            .await,
            ["bounds"] => async {
                let mosaic = endpoint.resolve(&engine).await?;
                let bounds_opt = match mosaic.bounds_wgs84() {
                    Some(b) => Some(if let Some((ref dst, _)) = pq.bounds_crs {
                        reproject_wgs84_bounds(b, dst)?
                    } else {
                        b
                    }),
                    None => None,
                };
                let body = match mosaic {
                    ResolvedMosaic::MosaicJson(_) => {
                        serde_json::json!({ "bounds": bounds_opt }).to_string()
                    }
                    ResolvedMosaic::Catalog { catalog } => serde_json::json!({
                        "bounds": bounds_opt,
                        "scenes": catalog.len(),
                    })
                    .to_string(),
                };
                Ok((Bytes::from(body), "application/json"))
            }
            .await,
            ["bbox", bbox_seg] => async {
                let Some((raw_bbox, ext_opt)) = parse_bbox4(bbox_seg) else {
                    return Err(EngineError::BadRequest("invalid bbox".into()));
                };
                let bbox = resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?;
                let mosaic = endpoint.resolve(&engine).await?;
                let wgs_bbox = bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?;
                let (_, scenes) = query_scenes_wgs84(&mosaic, wgs_bbox, &pq, None).await?;
                let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
                let (fmt, ct) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality)?;
                let (dst_crs, dst_epsg) = resolve_bbox_dst_crs(&pq).unwrap_or({
                    if pq.coord_crs_3857 {
                        (cogzilla_proj::CrsModel::Epsg3857, 3857)
                    } else {
                        (cogzilla_proj::CrsModel::Geographic, 4326)
                    }
                });
                let out_bbox = if pq.coord_crs_epsg == Some(dst_epsg) {
                    bbox
                } else {
                    reproject_wgs84_bounds(wgs_bbox, &dst_crs)?
                };
                let (def_w, def_h) = aspect_preserving_dims(out_bbox, pq.max_size);
                let (out_w, out_h) = resolve_query_dims(def_w, def_h, pq.width, pq.height);
                let (data, used) = render_mosaic_scenes_bbox_composite(
                    &engine,
                    &scenes,
                    out_bbox,
                    &dst_crs,
                    out_w,
                    out_h,
                    None,
                    &pq,
                    fmt,
                    ct,
                    dst_epsg,
                )
                .await?;
                let data = mosaic_array_in_its_type(
                    &engine,
                    array_asked(&pq, segs.last()),
                    &used,
                    pq.pixel_selection,
                    data,
                )
                .await;
                x_assets = used;
                geo_meta = Some((out_bbox, Some(dst_epsg), false));
                Ok((data, ct))
            }
            .await,
            ["bbox", bbox_seg, "assets"] => async {
                let Some((raw_bbox, _)) = parse_bbox4(bbox_seg) else {
                    return Err(EngineError::BadRequest("invalid bbox".into()));
                };
                let bbox = resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?;
                let mosaic = endpoint.resolve(&engine).await?;
                let wgs_bbox = bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?;
                let (_, grouped) = query_scenes_wgs84(&mosaic, wgs_bbox, &pq, None).await?;
                let urls = flatten_grouped_hrefs(&grouped);
                Ok((
                    Bytes::from(serde_json::json!(urls).to_string()),
                    "application/json",
                ))
            }
            .await,
            ["bbox", bbox_seg, dims_ext] => async {
                let Some((raw_bbox, _)) = parse_bbox4(bbox_seg) else {
                    return Err(EngineError::BadRequest("invalid bbox".into()));
                };
                let bbox = resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?;
                let (out_w, out_h, ext_opt) =
                    parse_wxh_ext(dims_ext).map_err(EngineError::BadRequest)?;
                let mosaic = endpoint.resolve(&engine).await?;
                let wgs_bbox = bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?;
                let (_, scenes) = query_scenes_wgs84(&mosaic, wgs_bbox, &pq, None).await?;
                let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
                let (fmt, ct) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality)?;
                let (dst_crs, dst_epsg) = resolve_bbox_dst_crs(&pq).unwrap_or({
                    if pq.coord_crs_3857 {
                        (cogzilla_proj::CrsModel::Epsg3857, 3857)
                    } else {
                        (cogzilla_proj::CrsModel::Geographic, 4326)
                    }
                });
                let out_bbox = if pq.coord_crs_epsg == Some(dst_epsg) {
                    bbox
                } else {
                    reproject_wgs84_bounds(wgs_bbox, &dst_crs)?
                };
                let (data, used) = render_mosaic_scenes_bbox_composite(
                    &engine,
                    &scenes,
                    out_bbox,
                    &dst_crs,
                    out_w,
                    out_h,
                    None,
                    &pq,
                    fmt,
                    ct,
                    dst_epsg,
                )
                .await?;
                let data = mosaic_array_in_its_type(
                    &engine,
                    array_asked(&pq, segs.last()),
                    &used,
                    pq.pixel_selection,
                    data,
                )
                .await;
                x_assets = used;
                geo_meta = Some((out_bbox, Some(dst_epsg), false));
                Ok((data, ct))
            }
            .await,
            ["tiles"] => async {
                let bounds = endpoint
                    .resolve_optional(&engine)
                    .await?
                    .and_then(|m| m.bounds_wgs84());
                let body =
                    build_ogc_tilesets_list(host, forwarded_prefix, &prefix, raw_query, bounds)
                        .to_string();
                Ok((Bytes::from(body), "application/json"))
            }
            .await,
            ["tiles", tms] => async {
                if let Some(tms_def) = crate::tms::lookup_tms(tms) {
                    let (bounds, minz, maxz) = match endpoint.resolve_optional(&engine).await? {
                        Some(m) => (
                            m.bounds_wgs84(),
                            pq.minzoom.or_else(|| Some(m.minzoom())),
                            pq.maxzoom.or_else(|| Some(m.maxzoom())),
                        ),
                        None => (None, pq.minzoom, pq.maxzoom),
                    };
                    let body = build_ogc_tileset_json(
                        host,
                        forwarded_prefix,
                        &prefix,
                        tms_def,
                        raw_query,
                        bounds,
                        minz,
                        maxz,
                    )
                    .to_string();
                    Ok((Bytes::from(body), "application/json"))
                } else {
                    Err(EngineError::NotFound(format!(
                        "unknown TileMatrixSet '{tms}'"
                    )))
                }
            }
            .await,
            ["point", coord] => async {
                let mosaic = endpoint.resolve(&engine).await?;
                let Some((x, y)) = parse_point_coord(coord) else {
                    return Err(EngineError::BadRequest(format!(
                        "expected /{prefix}/point/{{lon}},{{lat}}"
                    )));
                };
                let (lon, lat) = coord_to_lonlat(x, y, pq.coord_crs.as_ref())?;
                let (mx, my) = if pq.coord_crs_3857 {
                    (x, y)
                } else {
                    lonlat_deg_to_mercator(lon, lat)
                };
                let (scenes, grouped) =
                    query_scenes_3857(&mosaic, [mx, my, mx, my], &pq, None).await?;
                let eff_pq = prepare_mosaic_pq(&pq)?;
                let mut assets_out = Vec::new();
                let mut opened_any = false;
                let mut last_open_err: Option<EngineError> = None;

                for (scene_meta, scene_hrefs) in scenes.into_iter().zip(grouped).take(16) {
                    let cogs = match open_scene_cogs(&engine, &scene_hrefs, pq.nodata).await {
                        Ok(c) => {
                            opened_any = true;
                            c
                        }
                        Err(e) if e.is_fatal() => return Err(e),
                        Err(e) => {
                            last_open_err = Some(e);
                            continue;
                        }
                    };
                    if cogs.len() == 1 {
                        match query_point(&engine, &cogs[0], lon, lat, pq.unscale, pq.nodata).await
                        {
                            Ok(mut pt) => {
                                apply_point_filters(
                                    &mut pt,
                                    eff_pq.expr_raw.as_deref(),
                                    &pq.bidx,
                                )?;
                                let vals = pt["values"].clone();
                                let names = pt["band_names"].clone();
                                let descs = pt
                                    .get("band_descriptions")
                                    .cloned()
                                    .unwrap_or_else(|| names.clone());
                                assets_out.push(serde_json::json!({
                                    "name": scene_meta.id.unwrap_or_else(|| scene_hrefs[0].clone()),
                                    "values": vals,
                                    "band_names": names,
                                    "band_descriptions": descs,
                                }));
                            }
                            Err(EngineError::NotFound(_)) => continue,
                            Err(e) => return Err(e),
                        }
                    } else {
                        let mut combined_vals = Vec::with_capacity(cogs.len());
                        let mut combined_names = Vec::with_capacity(cogs.len());
                        let mut combined_descs = Vec::with_capacity(cogs.len());
                        let mut out_of_bounds = false;
                        for (bi, cog) in cogs.iter().enumerate() {
                            match query_point(&engine, cog, lon, lat, pq.unscale, pq.nodata).await
                            {
                                Ok(pt) => {
                                    let val = pt["values"]
                                        .as_array()
                                        .and_then(|a| a.first())
                                        .cloned()
                                        .unwrap_or(serde_json::Value::Null);
                                    combined_vals.push(val);
                                    combined_names.push(format!("b{}", bi + 1));
                                    let desc = pq
                                        .assets
                                        .get(bi)
                                        .cloned()
                                        .unwrap_or_else(|| format!("b{}", bi + 1));
                                    combined_descs.push(serde_json::Value::String(desc));
                                }
                                Err(EngineError::NotFound(_)) => {
                                    out_of_bounds = true;
                                    break;
                                }
                                Err(e) => return Err(e),
                            }
                        }
                        if out_of_bounds {
                            continue;
                        }
                        let mut pt = serde_json::json!({
                            "values": combined_vals,
                            "band_names": combined_names,
                            "band_descriptions": combined_descs,
                        });
                        apply_point_filters(&mut pt, eff_pq.expr_raw.as_deref(), &pq.bidx)?;
                        let vals = pt["values"].clone();
                        let names = pt["band_names"].clone();
                        let descs = pt
                            .get("band_descriptions")
                            .cloned()
                            .unwrap_or_else(|| names.clone());
                        assets_out.push(serde_json::json!({
                            "name": scene_meta.id.unwrap_or_else(|| scene_hrefs.join(",")),
                            "values": vals,
                            "band_names": names,
                            "band_descriptions": descs,
                        }));
                    }
                }
                if assets_out.is_empty() {
                    if !opened_any
                        && let Some(err) = last_open_err
                    {
                        return Err(err);
                    }
                    return Err(EngineError::NoContent);
                }
                let body = serde_json::json!({
                    "coordinates": [x, y],
                    "assets": assets_out,
                })
                .to_string();
                Ok((Bytes::from(body), "application/json"))
            }
            .await,
            ["point", coord, "assets"] => async {
                let mosaic = endpoint.resolve(&engine).await?;
                let Some((x, y)) = parse_point_coord(coord) else {
                    return Err(EngineError::BadRequest(format!(
                        "expected /{prefix}/point/{{lon}},{{lat}}/assets"
                    )));
                };
                let (lon, lat) = coord_to_lonlat(x, y, pq.coord_crs.as_ref())?;
                let (mx, my) = lonlat_deg_to_mercator(lon, lat);
                let eps = 1e-6;
                let (_, grouped) = query_scenes_3857(
                    &mosaic,
                    [mx - eps, my - eps, mx + eps, my + eps],
                    &pq,
                    None,
                )
                .await?;
                let urls = flatten_grouped_hrefs(&grouped);
                Ok((
                    Bytes::from(serde_json::json!(urls).to_string()),
                    "application/json",
                ))
            }
            .await,
            [_, "WMTSCapabilities.xml"] | ["WMTSCapabilities.xml"] => async {
                let explicit_tms = (sub.len() == 2).then_some(sub[0]);
                if let Some(tms) = explicit_tms
                    && crate::tms::lookup_tms(tms).is_none()
                {
                    return Err(EngineError::NotFound(format!(
                        "unknown TileMatrixSet '{tms}'"
                    )));
                }
                let mosaic = endpoint.resolve(&engine).await?;
                let bounds = mosaic.effective_bounds_wgs84();
                let (minz, maxz) =
                    resolve_zoom_range(mosaic.minzoom(), mosaic.maxzoom(), pq.minzoom, pq.maxzoom);
                let fmt = pq.tile_format.as_deref().unwrap_or("png");
                let scale = pq.tile_scale.unwrap_or(1);
                let tile_q = filter_tile_template_query(raw_query);
                let title = endpoint.wmts_title();
                let xml = if let Some(tms) = explicit_tms {
                    build_wmts_capabilities(
                        host,
                        &prefix,
                        tms,
                        title,
                        bounds,
                        minz,
                        maxz,
                        fmt,
                        scale,
                        &tile_q,
                        raw_query,
                        pq.use_epsg,
                    )
                } else {
                    let entries: Vec<(&str, u8, u8)> =
                        crate::tms::ALL_TMS.iter().map(|t| (t.id, minz, maxz)).collect();
                    build_wmts_capabilities_multi(
                        host,
                        &prefix,
                        &entries,
                        None,
                        title,
                        bounds,
                        fmt,
                        scale,
                        &tile_q,
                        raw_query,
                        pq.use_epsg,
                    )
                };
                Ok((Bytes::from(xml), "application/xml"))
            }
            .await,
            [_, "tilejson.json"] | ["tilejson.json"] => async {
                let tms = if sub.len() == 2 {
                    sub[0]
                } else {
                    "WebMercatorQuad"
                };
                let mosaic = endpoint.resolve(&engine).await?;
                let bounds = mosaic.effective_bounds_wgs84();
                let minzoom = mosaic.minzoom();
                let maxzoom = mosaic.maxzoom();
                let center = serde_json::json!([
                    0.5 * (bounds[0] + bounds[2]),
                    0.5 * (bounds[1] + bounds[3]),
                    minzoom,
                ]);
                let mut tj = serde_json::json!({
                    "tilejson": "3.0.0",
                    "version": mosaic.doc_version(),
                    "scheme": "xyz",
                    "tiles": [],
                    "minzoom": minzoom,
                    "maxzoom": maxzoom,
                    "bounds": bounds,
                    "center": center,
                    "raster_layers": {},
                });
                apply_tilejson_overrides(&mut tj, &pq, host, &prefix, tms, raw_query);
                Ok((Bytes::from(tj.to_string()), "application/json"))
            }
            .await,
            [_, "map.html"] | ["map.html"] => {
                let tms = if sub.len() == 2 {
                    sub[0]
                } else {
                    "WebMercatorQuad"
                };
                if let MosaicEndpoint::NamedCatalog { ref name } = endpoint
                    && engine.get_catalog(name).is_none()
                {
                    return to_http_response(
                        &engine,
                        Err(EngineError::NotFound(format!("mosaic catalog '{name}'"))),
                        if_none_match,
                    );
                }
                let tj_url = format!("{forwarded_prefix}/{prefix}/{tms}/tilejson.json?{raw_query}");
                Ok((Bytes::from(build_map_html(&tj_url)), "text/html; charset=utf-8"))
            }
            ["tiles", tms, zs, xs, ys, "assets"] => async {
                let mosaic = endpoint.resolve(&engine).await?;
                let (Some(z), Some(x), Some(y)) =
                    (parse_u8_like(zs), parse_u32_like(xs), parse_u32_like(ys))
                else {
                    return Err(EngineError::BadRequest("invalid z/x/y tile coord".into()));
                };
                if z > 30 {
                    return Err(EngineError::NotFound(format!(
                        "invalid zoom level z={z} (expected 0..=30)"
                    )));
                }
                let (_, grouped) = if *tms == "WebMercatorQuad" {
                    let max_xy = 1u64 << (z as u32);
                    if (x as u64) >= max_xy || (y as u64) >= max_xy {
                        return Err(EngineError::NotFound(format!(
                            "tile coordinate ({x}, {y}) out of range for WebMercatorQuad z={z} (expected x, y < {max_xy})"
                        )));
                    }
                    let b = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, 256);
                    query_scenes_3857(&mosaic, b, &pq, None).await?
                } else {
                    let Some(tms_def) = crate::tms::lookup_tms(tms) else {
                        return Err(EngineError::NotFound(format!(
                            "unknown TileMatrixSet '{tms}'"
                        )));
                    };
                    let Some(tb) = tms_def.tile_bounds(z, x, y, pq.buffer, 256) else {
                        return Err(EngineError::NotFound(format!(
                            "tile coordinate ({z}/{x}/{y}) out of range for TileMatrixSet '{tms}'"
                        )));
                    };
                    let dst_crs = tms_def.crs_model()?;
                    let wgs = bbox_to_wgs84(tb, Some(&dst_crs))?;
                    query_scenes_wgs84(&mosaic, wgs, &pq, None).await?
                };
                let urls = flatten_grouped_hrefs(&grouped);
                Ok((
                    Bytes::from(serde_json::json!(urls).to_string()),
                    "application/json",
                ))
            }
            .await,
            ["tiles", zs, xs, ys, "assets"] | [zs, xs, ys, "assets"] => async {
                let mosaic = endpoint.resolve(&engine).await?;
                let (Some(z), Some(x), Some(y)) =
                    (parse_u8_like(zs), parse_u32_like(xs), parse_u32_like(ys))
                else {
                    return Err(EngineError::BadRequest("invalid z/x/y tile coord".into()));
                };
                if z > 30 {
                    return Err(EngineError::NotFound(format!(
                        "invalid zoom level z={z} (expected 0..=30)"
                    )));
                }
                let max_xy = 1u64 << (z as u32);
                if (x as u64) >= max_xy || (y as u64) >= max_xy {
                    return Err(EngineError::NotFound(format!(
                        "tile coordinate ({x}, {y}) out of range for WebMercatorQuad z={z} (expected x, y < {max_xy})"
                    )));
                }
                let b = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, 256);
                let (_, grouped) = query_scenes_3857(&mosaic, b, &pq, None).await?;
                let urls = flatten_grouped_hrefs(&grouped);
                Ok((
                    Bytes::from(serde_json::json!(urls).to_string()),
                    "application/json",
                ))
            }
            .await,
            _ => Err(EngineError::NotFound(path.to_string())),
        };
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

#[allow(clippy::too_many_arguments)]
async fn render_mosaic_endpoint_tile(
    engine: &Arc<TileEngine>,
    endpoint: &MosaicEndpoint,
    tms: &str,
    (zs, xs, ys): (&str, &str, &str),
    pq: &ParsedQuery,
    path: &str,
    raw_query: &str,
    last_seg: Option<&str>,
    if_none_match: Option<&str>,
) -> Resp {
    let eff_pq = match prepare_mosaic_pq(pq) {
        Ok(p) => p,
        Err(e) => return to_http_response(engine, Err(e), if_none_match),
    };
    let pq = &eff_pq;
    let empty_as_200 = endpoint.empty_tile_as_200();
    let cache_key = format!("{path}?{raw_query}");
    let parsed_coords = (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys));

    if let (Some(z), Some(x), Some((y, _, _))) = parsed_coords
        && let Ok(mosaic) = endpoint.resolve(engine).await
        && let Some(tms_def) = crate::tms::lookup_tms(tms)
        && let Some(b) = tms_def.tile_bounds(z, x, y, pq.buffer, 256)
    {
        let urls_to_freshen = if tms_def.id == "WebMercatorQuad" {
            query_scenes_3857(&mosaic, b, pq, None)
                .await
                .map(|(_, g)| flatten_grouped_hrefs(&g))
                .unwrap_or_default()
        } else {
            query_scenes_3857(
                &mosaic,
                [-20_037_508.34, -20_037_508.34, 20_037_508.34, 20_037_508.34],
                pq,
                None,
            )
            .await
            .map(|(_, g)| flatten_grouped_hrefs(&g))
            .unwrap_or_default()
        };
        if !urls_to_freshen.is_empty() {
            let _ = engine.store.ensure_uris_fresh(&urls_to_freshen).await;
            engine.sync_tile_cache_epoch();
        }
    }

    let failed_assets = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let failed_assets_inner = failed_assets.clone();
    let served_assets = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let served_assets_inner = served_assets.clone();

    let cached = engine
        .tile_cache
        .get_or_render(cache_key, || async {
            let mosaic = endpoint.resolve(engine).await?;
            let (Some(z), Some(x), Some((y, sc, ext))) = parsed_coords else {
                return Err(EngineError::BadRequest(format!(
                    "invalid /{}/tiles coordinate path",
                    endpoint.prefix()
                )));
            };
            if z > 30 {
                return Err(EngineError::NotFound(format!(
                    "invalid zoom level z={z} (expected 0..=30)"
                )));
            }
            let tile = TileCoord { z, x, y };
            let auto_fmt = ext.is_none() && pq.format_param.is_none();

            if tms != "WebMercatorQuad" {
                let tms_def = crate::tms::lookup_tms(tms).ok_or_else(|| {
                    EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'"))
                })?;
                let query_ts = match sc {
                    Some(s) if (1..=4).contains(&s) => s * 256,
                    _ => pq.tile_size,
                };
                let tb = tms_def.tile_bounds(z, x, y, pq.buffer, query_ts).ok_or_else(|| {
                    EngineError::NotFound(format!(
                        "tile coordinate ({z}/{x}/{y}) out of range for TileMatrixSet '{tms}'"
                    ))
                })?;
                let dst_crs = tms_def.crs_model()?;
                let wgs = bbox_to_wgs84(tb, Some(&dst_crs))?;
                let (_, scenes) = query_scenes_wgs84(&mosaic, wgs, pq, None).await?;
                let empty_default_bands = if !pq.assets.is_empty() {
                    pq.assets.len().min(16) as u16
                } else if pq.bidx.is_empty()
                    && (pq.colormap_explicit || pq.custom_colormap_json.is_some())
                {
                    1
                } else {
                    3
                };
                let (mut treq, ct) = build_tile_request_for_tms(
                    Some(engine),
                    tile,
                    sc,
                    ext,
                    pq,
                    empty_default_bands,
                    cogzilla_raster::SampleType::Uint8,
                    tms,
                    None,
                    true,
                )?;
                validate_mosaic_tile_params(pq, treq.tile_size)?;
                let out_dim = (treq.tile_size as f32 + 2.0 * pq.buffer).round() as u32;
                if auto_fmt {
                    treq.format = OutputFormat::RawRgba;
                }
                if scenes.is_empty() {
                    if !empty_as_200 {
                        let mb = mosaic.effective_bounds_wgs84();
                        if !wgs84_bboxes_intersect(wgs, mb) {
                            return Err(EngineError::NotFound(format!(
                                "Tile {tms}/{z}/{x}/{y} is outside mosaic bounds [{:.6}, {:.6}, {:.6}, {:.6}]",
                                mb[0], mb[1], mb[2], mb[3]
                            )));
                        }
                        return Err(EngineError::NoContent);
                    }
                    return Ok(empty_mosaic_tile_response(
                        treq.format,
                        ct,
                        auto_fmt,
                        out_dim,
                        tb,
                        tms_def.epsg,
                        &treq.bands,
                        pq,
                    ));
                }
                let (data, used) = render_mosaic_scenes_bbox_composite(
                    engine,
                    &scenes,
                    tb,
                    &dst_crs,
                    out_dim,
                    out_dim,
                    None,
                    pq,
                    treq.format,
                    if auto_fmt {
                        "application/octet-stream"
                    } else {
                        ct
                    },
                    tms_def.epsg,
                )
                .await?;
                *served_assets_inner.lock().unwrap_or_else(|e| e.into_inner()) = used.clone();
                if auto_fmt {
                    return Ok(encode_auto_image(
                        out_dim as usize,
                        out_dim as usize,
                        &data,
                        pq.jpeg_quality,
                        pq.return_mask,
                    ));
                }
                let data = mosaic_array_in_its_type(
                    engine,
                    array_asked(pq, last_seg.as_ref()),
                    &used,
                    pq.pixel_selection,
                    data,
                )
                .await;
                return Ok((data, ct));
            }

            let query_ts = match sc {
                Some(s) if (1..=4).contains(&s) => s * 256,
                _ => pq.tile_size,
            };
            let buf_bbox = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, query_ts);
            let out_dim = (query_ts as f32 + 2.0 * pq.buffer).round() as u32;
            let grid = cogzilla_raster::coverage::SampleGrid::for_image(out_dim, out_dim, true);
            let (_, scenes) = query_scenes_3857(&mosaic, buf_bbox, pq, grid).await?;

            if scenes.is_empty() {
                let empty_default_bands = if !pq.assets.is_empty() {
                    pq.assets.len().min(16) as u16
                } else if pq.bidx.is_empty()
                    && (pq.colormap_explicit || pq.custom_colormap_json.is_some())
                {
                    1
                } else {
                    3
                };
                let (treq, ct) = build_tile_request(
                    Some(engine),
                    tile,
                    sc,
                    ext,
                    pq,
                    empty_default_bands,
                    cogzilla_raster::SampleType::Uint8,
                    false,
                    None,
                )?;
                validate_mosaic_tile_params(pq, treq.tile_size)?;
                if !empty_as_200 {
                    let (lo0, la0) = mercator_to_lonlat_deg(buf_bbox[0], buf_bbox[1]);
                    let (lo1, la1) = mercator_to_lonlat_deg(buf_bbox[2], buf_bbox[3]);
                    let tile_wgs = [lo0.min(lo1), la0.min(la1), lo0.max(lo1), la0.max(la1)];
                    let mb = mosaic.effective_bounds_wgs84();
                    if !wgs84_bboxes_intersect(tile_wgs, mb) {
                        return Err(EngineError::NotFound(format!(
                            "Tile WebMercatorQuad/{z}/{x}/{y} is outside mosaic bounds [{:.6}, {:.6}, {:.6}, {:.6}]",
                            mb[0], mb[1], mb[2], mb[3]
                        )));
                    }
                    return Err(EngineError::NoContent);
                }
                let out_dim = (treq.tile_size as f32 + 2.0 * pq.buffer).round() as u32;
                let buf_bbox = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, treq.tile_size);
                return Ok(empty_mosaic_tile_response(
                    treq.format,
                    ct,
                    auto_fmt,
                    out_dim,
                    buf_bbox,
                    3857,
                    &treq.bands,
                    pq,
                ));
            }

            let first_cogs = open_first_mosaic_scene_cogs(engine, &scenes).await?;
            let (db, st) = scene_data_bands_and_dtype(&first_cogs);
            let first_has_colormap = first_cogs.len() == 1 && first_cogs[0].index.color_map.is_some();
            let first_on_one_grid = first_cogs.len() == 1 || TileEngine::on_one_grid(&first_cogs);
            let (mut treq, ct) = build_tile_request(
                Some(engine),
                tile,
                sc,
                ext,
                pq,
                db,
                st,
                false,
                Some(&first_cogs[0]),
            )?;
            validate_mosaic_tile_params(pq, treq.tile_size)?;
            if matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy) {
                treq.format = geotiff_render_format(
                    treq.format,
                    ct,
                    pq,
                    Some(&first_cogs[0]),
                    &treq.bands,
                    st,
                    pq.return_mask && pq.pixel_selection == Selection::First,
                );
            }
            let ts = treq.tile_size;
            if auto_fmt {
                treq.format = OutputFormat::RawRgba;
            }
            let fmt = treq.format;
            let out_dim = (ts as f32 + 2.0 * pq.buffer).round() as u32;
            let buf_bbox = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, ts);
            let flat_used = flatten_grouped_hrefs(&scenes);
            *served_assets_inner.lock().unwrap_or_else(|e| e.into_inner()) = flat_used.clone();

            let mut failed = Vec::new();
            let b = render_mosaic_scenes_styled(
                engine,
                &scenes,
                treq,
                pq,
                first_has_colormap,
                first_on_one_grid,
                &mut failed,
            )
            .await?;
            if !failed.is_empty() {
                *failed_assets_inner.lock().unwrap_or_else(|e| e.into_inner()) = failed;
            }
            let (data, ct) = finalize_image_output(
                b,
                ct,
                fmt,
                auto_fmt,
                out_dim,
                out_dim,
                buf_bbox,
                3857,
                pq.jpeg_quality,
                pq.return_mask,
                pq.geotiff_write_options(),
            );
            let data = mosaic_array_in_its_type(
                engine,
                array_asked(pq, last_seg.as_ref()),
                &flat_used,
                pq.pixel_selection,
                data,
            )
            .await;
            Ok((data, ct))
        })
        .await;

    let mut resp = to_http_response_cached(engine, cached, if_none_match);
    let failed = failed_assets
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    attach_x_failed_assets(&mut resp, &failed);
    if let (Some(z), Some(x), Some((y, sc, _))) = parsed_coords {
        attach_tile_geo_headers(&mut resp, tms, z, x, y, sc, pq);
        if resp.status() == StatusCode::OK {
            let mut ok_assets = served_assets
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if ok_assets.is_empty()
                && let Ok(mosaic) = endpoint.resolve(engine).await
            {
                let query_ts = match sc {
                    Some(s) if (1..=4).contains(&s) => s * 256,
                    _ => pq.tile_size,
                };
                if let Ok((_, grouped)) = if tms == "WebMercatorQuad" {
                    let b = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, query_ts);
                    query_scenes_3857(&mosaic, b, pq, None).await
                } else if let Some(tms_def) = crate::tms::lookup_tms(tms)
                    && let Some(tb) = tms_def.tile_bounds(z, x, y, pq.buffer, query_ts)
                    && let Ok(dst_crs) = tms_def.crs_model()
                    && let Ok(wgs) = bbox_to_wgs84(tb, Some(&dst_crs))
                {
                    query_scenes_wgs84(&mosaic, wgs, pq, None).await
                } else {
                    Ok((Vec::new(), Vec::new()))
                } {
                    ok_assets = flatten_grouped_hrefs(&grouped);
                }
            }
            ok_assets.retain(|a| !failed.contains(a));
            attach_x_assets(&mut resp, &ok_assets);
        }
    }
    resp
}

#[allow(clippy::too_many_arguments)]
fn empty_mosaic_tile_response(
    fmt: OutputFormat,
    ct: &'static str,
    auto_fmt: bool,
    out_dim: u32,
    bbox: [f64; 4],
    epsg: u16,
    bands: &BandRequest,
    pq: &ParsedQuery,
) -> (Bytes, &'static str) {
    if auto_fmt {
        let raw = cogzilla_kernel::empty_tile_bytes(out_dim, OutputFormat::RawRgba, 3);
        return encode_auto_image(
            out_dim as usize,
            out_dim as usize,
            &raw,
            pq.jpeg_quality,
            pq.return_mask,
        );
    }
    let nb = default_raw_band_count(bands, pq.pixel_selection);
    let b = if fmt == OutputFormat::Npy {
        let raw = cogzilla_kernel::empty_tile_bytes(out_dim, OutputFormat::RawF32, nb);
        cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(raw, nb, out_dim, out_dim, pq.return_mask)
    } else {
        cogzilla_kernel::empty_tile_bytes(out_dim, fmt, nb)
    };
    let b = wrap_geotiff_fmt(
        b,
        ct,
        fmt,
        out_dim,
        out_dim,
        bbox,
        epsg,
        pq.return_mask,
        pq.geotiff_write_options(),
    );
    (b, ct)
}

async fn handle_mosaic_statistics<B>(
    engine: &Arc<TileEngine>,
    endpoint: &MosaicEndpoint,
    method: &Method,
    pq: ParsedQuery,
    req: Request<B>,
) -> Result<Resp, EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let accept_hdr = req
        .headers()
        .get(hyper::header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let ndjson = super::statistics::wants_ndjson(accept_hdr.as_deref(), pq.format_param.as_deref());
    let body_bytes = if *method == Method::POST {
        read_limited_body(req.into_body()).await?
    } else {
        Bytes::new()
    };
    super::statistics::reject_zones_url_with_body(pq.zones_url.as_deref(), &body_bytes)?;

    let mosaic = Arc::new(endpoint.resolve(engine).await?);
    let bounds = mosaic.effective_bounds_wgs84();
    let stats_opts = build_stats_options(&pq, false)?;
    let pq_shared = Arc::new(pq.clone());

    let compute_for_mask = {
        let eng_m = Arc::clone(engine);
        let mosaic_m = Arc::clone(&mosaic);
        let opts_m = stats_opts.clone();
        let pq_m = Arc::clone(&pq_shared);
        Arc::new(move |mask: Arc<PolygonMask>, bbox: [f64; 4]| {
            let eng = Arc::clone(&eng_m);
            let mosaic_c = Arc::clone(&mosaic_m);
            let opts = opts_m.clone();
            let pq_c = Arc::clone(&pq_m);
            async move {
                if mask.is_empty() {
                    let (_, grouped) =
                        query_scenes_wgs84(&mosaic_c, mosaic_c.effective_bounds_wgs84(), &pq_c, None)
                            .await?;
                    if let Some(first_url) = grouped.first().and_then(|g| g.first()) {
                        match eng
                            .store
                            .open_uri(first_url)
                            .await
                            .map(|c| eng.store.with_nodata(&c, pq_c.nodata))
                        {
                            Ok(cog) => {
                                let stats = compute_statistics_with_options(
                                    &eng,
                                    &cog,
                                    pq_c.max_size,
                                    Some(&mask),
                                    pq_c.unscale,
                                    pq_c.nodata,
                                    &opts,
                                )
                                .await?;
                                return Ok((stats, Vec::new()));
                            }
                            Err(e) if e.is_fatal() => {
                                return Err(EngineError::Io(e));
                            }
                            Err(_) => {}
                        }
                    }
                    let mut empty = compute_f32_band_stats(&[], "b1", &opts);
                    if let Some(o) = empty.as_object_mut() {
                        o.insert("area".into(), serde_json::Value::Null);
                    }
                    return Ok((serde_json::json!({"b1": empty}), Vec::new()));
                }
                let (_, scenes) = query_scenes_wgs84(&mosaic_c, bbox, &pq_c, None).await?;
                match compute_mosaic_scenes_statistics_with_fold(
                    &eng,
                    &scenes,
                    bbox,
                    Some(&mask),
                    &pq_c,
                    &opts,
                )
                .await
                {
                    Ok(res) => Ok(res),
                    Err(EngineError::NotFound(_)) if pq_c.zones_url.is_some() => {
                        let mut empty = compute_f32_band_stats(&[], "b1", &opts);
                        if let Some(o) = empty.as_object_mut() {
                            o.insert("area".into(), serde_json::Value::Null);
                        }
                        Ok((serde_json::json!({"b1": empty}), Vec::new()))
                    }
                    Err(e) => Err(e),
                }
            }
        })
    };

    if let Some(zones_url) = pq.zones_url.as_deref() {
        return super::statistics::execute_zones_statistics(
            engine,
            zones_url,
            pq.id_field.as_deref(),
            pq.columns.as_deref(),
            pq.return_geometry,
            pq.coord_crs.as_ref(),
            mosaic.bounds_wgs84(),
            pq.bbox_param,
            pq.bbox_crs.as_ref().map(|(c, _)| c),
            ndjson,
            move |mask, bbox| compute_for_mask(mask, bbox),
        )
        .await;
    }

    if *method == Method::GET || body_bytes.is_empty() {
        let (_, scenes) = query_scenes_wgs84(&mosaic, bounds, &pq, None).await?;
        let (json, used) = compute_mosaic_scenes_statistics_with_fold(
            engine,
            &scenes,
            bounds,
            None,
            &pq,
            &stats_opts,
        )
        .await?;
        let mut resp = plain_resp(
            StatusCode::OK,
            Bytes::from(json.to_string()),
            "application/json",
        );
        attach_x_assets(&mut resp, &used);
        return Ok(resp);
    }

    let mut geojson: serde_json::Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    let fc_crs = match pq.coord_crs.as_ref() {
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
        let mut seen_assets = std::collections::HashSet::new();
        for used in used_batches {
            for a in used {
                if seen_assets.insert(a.clone()) {
                    x_assets.push(a);
                }
            }
        }
        Ok(super::statistics::format_statistics_response(
            geojson,
            pq.return_geometry,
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
                obj.insert(
                    "properties".into(),
                    serde_json::json!({"statistics": stats}),
                );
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
            pq.return_geometry,
            ndjson,
            Some(&used),
        ))
    }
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

fn geoparquet_opts_from_json(spec: &serde_json::Value) -> cogzilla_catalog::geoparquet::GeoparquetOptions {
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
