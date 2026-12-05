//! Thin `/mosaicjson/*` and `/mosaic/*` HTTP router delegating catalog/scene operations to
//! [`cogzilla_tiler::mosaic::catalog_ops`].

use crate::http::analytics;
use cogzilla_tiler::deps::catalog::catalog::SceneCatalog;
use crate::engine::{EngineError, TileEngine};
use crate::http::{RequestCtx, Resp};
use crate::http::ogc::method_not_allowed_resp;
use crate::http::parsing::{parse_u32_like, parse_u8_like, parse_y_scale_ext};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{load_mosaicjson, load_mosaicjson_with_hash, read_limited_body};
use crate::http::responses::{error_to_http_response, json_error_resp, to_http_response};
use hyper::{Method, Request, StatusCode};
use std::sync::Arc;
mod routes;
mod tiles;

use cogzilla_tiler::deps::catalog::catalog::CatalogScene;
use cogzilla_tiler::mosaic::catalog_ops::{
    ResolvedMosaic, query_scenes_3857 as tiler_query_3857,
    query_scenes_wgs84 as tiler_query_wgs84, resolve_geoparquet_catalog_cached,
};

use super::mosaic_render::filter_params_from_pq;
use super::responses::{MosaicResponseMeta, finish_mosaic_response};

fn mosaic_query_from_pq(pq: &ParsedQuery) -> cogzilla_tiler::MosaicQuery {
    cogzilla_tiler::MosaicQuery {
        cql2_filter: pq.filter.clone(),
        cql2_filter_lang: pq.filter_lang.clone(),
        datetime: pq.datetime.clone(),
        collections: pq.collections.clone(),
        assets: pq.assets.clone(),
        pixel_selection: pq.pixel_selection,
        quality_expr: pq.quality_expr.clone(),
        scan_limit: pq.scan_limit,
        sort_by_datetime: pq.sort_by_datetime,
        ..cogzilla_tiler::MosaicQuery::default()
    }
}

fn mosaic_reader(
    engine: &TileEngine,
    mosaic: &ResolvedMosaic,
    pq: &ParsedQuery,
) -> cogzilla_tiler::MosaicReader<cogzilla_tiler::deps::io::CogStore> {
    cogzilla_tiler::MosaicReader::new(
        Arc::clone(&engine.tiler),
        mosaic.as_catalog(),
        mosaic_query_from_pq(pq),
    )
    .with_bounds_wgs84(mosaic.effective_bounds_wgs84())
    .with_zoom_range(mosaic.minzoom(), mosaic.maxzoom())
}

#[derive(Clone)]
enum MosaicEndpoint {
    MosaicJson { url: Option<String> },
    NamedCatalog { name: String },
    StatelessGeoParquet { url: String },
}

impl MosaicEndpoint {
    fn prefix(&self) -> String {
        match self { Self::MosaicJson { .. } => "mosaicjson".into(), Self::NamedCatalog { name } => format!("mosaic/{name}"), Self::StatelessGeoParquet { .. } => "mosaic".into() }
    }
    fn empty_tile_as_200(&self) -> bool { !matches!(self, Self::MosaicJson { .. }) }
    fn wmts_title(&self) -> &str {
        match self { Self::MosaicJson { .. } => "MosaicJSON", Self::NamedCatalog { name } => name.as_str(), Self::StatelessGeoParquet { .. } => "GeoParquet Mosaic" }
    }
    /// Resolve the mosaic backend together with its tile-cache source identity suffix so a
    /// concurrent MosaicJSON reload or catalog swap can never pair revision A's scenes with
    /// revision B's cache key (#1631).
    async fn resolve_with_source_id(&self, engine: &TileEngine) -> Result<(ResolvedMosaic, String), EngineError> {
        match self {
            Self::MosaicJson { url } => {
                let u = url.as_deref().ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
                let (cat, hash) = load_mosaicjson_with_hash(engine, u).await?;
                Ok((ResolvedMosaic::MosaicJson(cat), format!("#mj={hash:016x}")))
            }
            Self::NamedCatalog { name } => {
                let catalog = engine
                    .resolve_catalog(name)
                    .await?
                    .ok_or_else(|| EngineError::NotFound(format!("mosaic catalog '{name}'")))?;
                let source_id = format!(
                    "#cat={:x}:g{:x}",
                    Arc::as_ptr(&catalog) as *const () as usize,
                    catalog.cache_generation()
                );
                Ok((ResolvedMosaic::Catalog { catalog }, source_id))
            }
            Self::StatelessGeoParquet { url } => {
                let catalog: Arc<dyn SceneCatalog> = resolve_geoparquet_catalog(
                    engine,
                    url,
                    cogzilla_tiler::deps::catalog::geoparquet::GeoparquetOptions::default(),
                )
                .await?;
                let source_id = format!(
                    "#cat={:x}:g{:x}",
                    Arc::as_ptr(&catalog) as *const () as usize,
                    catalog.cache_generation()
                );
                Ok((ResolvedMosaic::Catalog { catalog }, source_id))
            }
        }
    }
    async fn resolve(&self, engine: &TileEngine) -> Result<ResolvedMosaic, EngineError> {
        self.resolve_with_source_id(engine).await.map(|(m, _)| m)
    }
    async fn resolve_optional(&self, engine: &TileEngine) -> Result<Option<ResolvedMosaic>, EngineError> {
        match self {
            Self::MosaicJson { url: None } => Ok(None),
            Self::MosaicJson { url: Some(u) } => Ok(crate::engine::tolerate_asset_failure(load_mosaicjson(engine, u).await)?.map(ResolvedMosaic::MosaicJson)),
            _ => self.resolve(engine).await.map(Some),
        }
    }
}

async fn query_scenes_wgs84(mosaic: &ResolvedMosaic, wgs_bbox: [f64; 4], pq: &ParsedQuery, grid: Option<cogzilla_tiler::deps::catalog::coverage::SampleGrid>) -> Result<(Vec<CatalogScene>, Vec<Vec<String>>), EngineError> {
    tiler_query_wgs84(mosaic, wgs_bbox, &filter_params_from_pq(pq), grid).await
}

async fn query_scenes_3857(mosaic: &ResolvedMosaic, bbox_3857: [f64; 4], pq: &ParsedQuery, grid: Option<cogzilla_tiler::deps::catalog::coverage::SampleGrid>) -> Result<(Vec<CatalogScene>, Vec<Vec<String>>), EngineError> {
    tiler_query_3857(mosaic, bbox_3857, &filter_params_from_pq(pq), grid).await
}

fn is_temporal_mosaic_route(method: &Method, segs: &[&str]) -> bool {
    let sub: &[&str] = match segs {
        ["mosaicjson", rest @ ..] => rest,
        ["mosaic", "tiles", ..] => &segs[1..],
        ["mosaic", cat_name, rest @ ..] if *cat_name != "register" && *cat_name != "tiles" => rest,
        _ => return false,
    };
    let valid_tile = matches!(sub, ["tiles", _, zs, xs, ys] | ["tiles", zs, xs, ys]
        if parse_u8_like(zs).is_some() && parse_u32_like(xs).is_some() && parse_y_scale_ext(ys).is_some());
    cogzilla_tiler::mosaic::catalog_ops::is_temporal_mosaic_subroute(*method == Method::GET, *method == Method::POST, sub, valid_tile)
}

async fn handle_temporal_mosaic<B>(
    ctx: RequestCtx<'_>, method: Method, segs: &[&str], pq: ParsedQuery, req: Request<B>,
) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let RequestCtx { engine, path, raw_query, if_none_match, .. } = ctx;
    if let Err(e) = super::mosaic_bitemporal::parse_window_specs(&pq) { return to_http_response(engine, Err(e), if_none_match); }
    let (cat_res, sub): (Result<Arc<dyn SceneCatalog>, EngineError>, &[&str]) = match segs {
        ["mosaicjson", rest @ ..] => (match pq.urls.first() {
            Some(u) => super::mosaic_bitemporal::resolve_mosaic_catalog_for_url(engine, u, &pq).await,
            None => Err(EngineError::BadRequest("missing ?url=".into())),
        }, rest),
        ["mosaic", "tiles", ..] => (if pq.urls.len() == 1 {
            super::mosaic_bitemporal::resolve_mosaic_catalog_for_url(engine, &pq.urls[0], &pq).await
        } else { Err(EngineError::BadRequest("temporal mosaic differencing requires a single ?url= catalog".into())) }, &segs[1..]),
        ["mosaic", cat_name, rest @ ..] => (
            engine
                .resolve_catalog(cat_name)
                .await
                .and_then(|opt| opt.ok_or_else(|| EngineError::NotFound(format!("unknown mosaic catalog '{cat_name}'")))),
            rest,
        ),
        _ => unreachable!(),
    };
    let catalog = match cat_res { Ok(c) => c, Err(e) => return to_http_response(engine, Err(e), if_none_match) };
    if method == Method::GET && let Some((tms, zs, xs, ys)) = match sub {
        ["tiles", tms, zs, xs, ys] => Some((*tms, zs, xs, ys)),
        ["tiles", zs, xs, ys] => Some(("WebMercatorQuad", zs, xs, ys)),
        _ => None,
    } {
        let (Some(z), Some(x), Some((y, sc, ext))) = (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys)) else {
            return to_http_response(engine, Err(EngineError::BadRequest("invalid mosaic tile coord".into())), if_none_match);
        };
        return super::mosaic_bitemporal::render_temporal_mosaic_tile(
            engine,
            catalog,
            &super::mosaic_bitemporal::TemporalTileReq { tms, z, x, y, sc, ext, path, raw_query, if_none_match },
            &pq,
        ).await;
    }
    super::mosaic_bitemporal::handle_catalog_subroute(ctx, catalog, method, sub, pq, req).await
}

pub(super) async fn handle<B>(ctx: RequestCtx<'_>, method: Method, segs: &[&str], pq: ParsedQuery, req: Request<B>) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let RequestCtx { engine, path, raw_query, forwarded_prefix, if_none_match, .. } = ctx;
    let engine = Arc::clone(engine);
    if pq.has_percentile_rescale() {
        return error_to_http_response(&EngineError::BadRequest("rescale=auto / percentile rescale is not supported on multi-scene /mosaicjson or /mosaic routes; supply numeric min,max".into()));
    }
    if pq.has_temporal_windows() && is_temporal_mosaic_route(&method, segs) {
        return Box::pin(handle_temporal_mosaic(ctx, method, segs, pq, req)).await;
    }
    if method == Method::POST && path == "/mosaic/register" {
        return routes::handle_register(&engine, forwarded_prefix, req).await;
    }
    if method == Method::DELETE
        && let ["mosaic", cat_name] = segs
        && *cat_name != "register"
        && *cat_name != "tiles"
    {
        return routes::handle_delete(&engine, cat_name, req.headers());
    }
    if method == Method::GET && segs.first() == Some(&"mosaic") && segs.get(1) == Some(&"tiles") {
        return routes::handle_dynamic_mosaic_tiles(&engine, segs, &pq, path, raw_query, if_none_match).await;
    }

    let (endpoint, sub): (MosaicEndpoint, &[&str]) = match segs {
        ["mosaicjson", rest @ ..] => (MosaicEndpoint::MosaicJson { url: pq.urls.first().cloned() }, rest),
        ["mosaic", cat_name, rest @ ..] if *cat_name != "tiles" && *cat_name != "register" => (MosaicEndpoint::NamedCatalog { name: (*cat_name).to_string() }, rest),
        _ => return json_error_resp(StatusCode::NOT_FOUND, path),
    };

    if matches!(sub, ["statistics"]) && matches!(method, Method::GET | Method::POST) {
        return tiles::handle_mosaic_statistics(&engine, &endpoint, &method, pq, req).await.unwrap_or_else(|e| error_to_http_response(&e));
    }

    if method == Method::POST {
        let mut meta = MosaicResponseMeta::default();
        let res = match sub {
            ["validate"] => routes::handle_validate(req).await,
            ["points"] => async {
                let (mosaic, body) = (endpoint.resolve(&engine).await?, read_limited_body(req.into_body()).await?);
                analytics::handle_mosaic_catalog_points(&engine, mosaic.as_catalog().as_ref(), &pq, &body).await
            }.await,
            ["profile"] => async {
                let (mosaic, body) = (endpoint.resolve(&engine).await?, read_limited_body(req.into_body()).await?);
                analytics::handle_mosaic_catalog_profile(&engine, mosaic.as_catalog().as_ref(), &pq, raw_query, &body).await
            }.await,
            [f] if *f == "feature" || f.starts_with("feature.") => routes::handle_mosaic_feature(&engine, &endpoint, &pq, &routes::MosaicFeaturePath { dims_ext_opt: None, feat_ext_opt: f.strip_prefix("feature."), last_seg: segs.last().copied() }, req, &mut meta).await,
            ["feature", dims_ext] => routes::handle_mosaic_feature(&engine, &endpoint, &pq, &routes::MosaicFeaturePath { dims_ext_opt: Some(dims_ext), feat_ext_opt: None, last_seg: segs.last().copied() }, req, &mut meta).await,
            _ => return method_not_allowed_for_sub(&endpoint, sub),
        };
        return finish_mosaic_response(&engine, res, if_none_match, meta);
    }

    if method == Method::GET && !matches!(sub, ["validate" | "statistics" | "feature" | "points" | "profile", ..]) {
        if let ["tiles", tms, zs, xs, ys] = sub && *ys != "assets" {
            return tiles::render_mosaic_endpoint_tile(&engine, &endpoint, &tiles::MosaicTileReq { tms, zs, xs, ys, path, raw_query, last_seg: segs.last().copied(), if_none_match }, &pq).await;
        }
        if let ["tiles", zs, xs, ys] = sub {
            return tiles::render_mosaic_endpoint_tile(&engine, &endpoint, &tiles::MosaicTileReq { tms: "WebMercatorQuad", zs, xs, ys, path, raw_query, last_seg: segs.last().copied(), if_none_match }, &pq).await;
        }
        let mut meta = MosaicResponseMeta::default();
        let res = routes::handle_mosaic_get(ctx, &endpoint, sub, &pq, segs.last().copied(), &mut meta).await;
        return finish_mosaic_response(&engine, res, if_none_match, meta);
    }
    method_not_allowed_for_sub(&endpoint, sub)
}

fn method_not_allowed_for_sub(endpoint: &MosaicEndpoint, sub: &[&str]) -> Resp {
    method_not_allowed_resp(if matches!(sub, ["validate" | "feature" | "points" | "profile", ..]) {
        "POST"
    } else if matches!(sub, ["statistics"]) {
        "GET, POST, HEAD"
    } else if sub.is_empty() && matches!(endpoint, MosaicEndpoint::NamedCatalog { .. }) {
        "GET, HEAD, DELETE"
    } else {
        "GET, HEAD"
    })
}

async fn resolve_geoparquet_catalog(engine: &TileEngine, url: &str, opts: cogzilla_tiler::deps::catalog::geoparquet::GeoparquetOptions) -> Result<Arc<cogzilla_tiler::deps::catalog::geoparquet::GeoparquetCatalog>, EngineError> {
    resolve_geoparquet_catalog_cached(&engine.geoparquet_cache, &engine.store, url, opts).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::handle_bytes_request;
    use crate::http::query::parse_query;
    use bytes::Bytes;
    use cogzilla_tiler::deps::catalog::catalog::MosaicJsonCatalog;
    use hyper::header::ALLOW;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempFileGuard(PathBuf);

    impl TempFileGuard {
        fn new(contents: &str) -> Self {
            let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "cogzilla_api_mosaicjson_mod_test_{}_{}.json",
                std::process::id(),
                n
            ));
            std::fs::write(&path, contents).expect("write temp mosaicjson");
            Self(path)
        }

        fn path_str(&self) -> String {
            self.0.to_string_lossy().into_owned()
        }
    }

    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    const SAMPLE_MOSAICJSON: &str = r#"{"mosaicjson":"0.0.3","version":"1.0.0","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"bounds":[-180,-85,180,85],"tiles":{"0":["https://example.com/a.tif"]}}"#;

    fn engine_with_catalog(name: &str) -> Arc<TileEngine> {
        let engine = Arc::new(TileEngine::new(1024 * 1024));
        let cat = Arc::new(
            MosaicJsonCatalog::from_json_str(SAMPLE_MOSAICJSON).expect("valid sample MosaicJSON"),
        );
        engine.register_catalog(name, cat);
        engine
    }

    async fn send_req(
        engine: &Arc<TileEngine>,
        method: Method,
        uri: &str,
        body: Bytes,
    ) -> (StatusCode, hyper::HeaderMap, Bytes) {
        let req = Request::builder().method(method).uri(uri).body(body).unwrap();
        let resp = handle_bytes_request(Arc::clone(engine), req).await;
        let status = resp.status();
        let hdrs = resp.headers().clone();
        (status, hdrs, resp.into_body())
    }

    #[test]
    fn mosaic_query_from_pq_maps_default_and_populated_fields() {
        let empty = parse_query(None);
        let q_default = mosaic_query_from_pq(&empty);
        assert!(q_default.cql2_filter.is_none());
        assert!(q_default.cql2_filter_lang.is_none());
        assert!(q_default.datetime.is_none());
        assert!(q_default.collections.is_empty());
        assert!(q_default.assets.is_empty());
        assert!(q_default.quality_expr.is_none());
        assert!(q_default.scan_limit.is_none());

        let populated = parse_query(Some(
            "filter=eo:cloud_cover<10&filter-lang=cql2-text&datetime=2024-01-01/2024-06-01&collections=s2-l2a,l8&assets=red,nir&pixel_selection=highest&quality_expr=b1&scan_limit=25&sort_by_datetime=asc",
        ));
        let q = mosaic_query_from_pq(&populated);
        assert_eq!(q.cql2_filter.as_deref(), Some("eo:cloud_cover<10"));
        assert_eq!(q.cql2_filter_lang.as_deref(), Some("cql2-text"));
        assert_eq!(q.datetime.as_deref(), Some("2024-01-01/2024-06-01"));
        assert_eq!(q.collections, vec!["s2-l2a", "l8"]);
        assert_eq!(q.assets, vec!["red", "nir"]);
        assert_eq!(q.pixel_selection, populated.pixel_selection);
        assert_eq!(q.quality_expr.as_deref(), Some("b1"));
        assert_eq!(q.scan_limit, Some(25));
        assert_eq!(q.sort_by_datetime, populated.sort_by_datetime);
    }

    #[test]
    fn mosaic_endpoint_prefix_empty_tile_and_wmts_title() {
        let mj = MosaicEndpoint::MosaicJson { url: Some("a.json".into()) };
        assert_eq!(mj.prefix(), "mosaicjson");
        assert!(!mj.empty_tile_as_200());
        assert_eq!(mj.wmts_title(), "MosaicJSON");

        let named = MosaicEndpoint::NamedCatalog { name: "landsat".into() };
        assert_eq!(named.prefix(), "mosaic/landsat");
        assert!(named.empty_tile_as_200());
        assert_eq!(named.wmts_title(), "landsat");

        let gp = MosaicEndpoint::StatelessGeoParquet { url: "scenes.parquet".into() };
        assert_eq!(gp.prefix(), "mosaic");
        assert!(gp.empty_tile_as_200());
        assert_eq!(gp.wmts_title(), "GeoParquet Mosaic");
    }

    #[tokio::test]
    async fn mosaic_endpoint_resolve_and_source_id_paths() {
        let engine = engine_with_catalog("demo");

        // MosaicJson without url: resolve fails with BadRequest, resolve_optional returns Ok(None).
        let mj_missing = MosaicEndpoint::MosaicJson { url: None };
        let err = mj_missing.resolve_with_source_id(&engine).await.err().unwrap();
        assert!(matches!(err, EngineError::BadRequest(ref msg) if msg.contains("missing ?url=")));
        assert!(mj_missing.resolve_optional(&engine).await.unwrap().is_none());

        // MosaicJson with local file: resolves with deterministic #mj=<16-hex> source id.
        let tmp = TempFileGuard::new(SAMPLE_MOSAICJSON);
        let mj_local = MosaicEndpoint::MosaicJson { url: Some(tmp.path_str()) };
        let (resolved, sid) = mj_local.resolve_with_source_id(&engine).await.unwrap();
        assert!(matches!(resolved, ResolvedMosaic::MosaicJson(_)));
        assert!(sid.starts_with("#mj=") && sid.len() == 20, "unexpected source id: {sid}");
        assert!(mj_local.resolve_optional(&engine).await.unwrap().is_some());

        // NamedCatalog: unknown returns NotFound; registered returns #cat=<ptr>:g<gen>.
        let unknown = MosaicEndpoint::NamedCatalog { name: "nope".into() };
        assert!(matches!(
            unknown.resolve_with_source_id(&engine).await.err(),
            Some(EngineError::NotFound(_))
        ));
        assert!(matches!(
            unknown.resolve_optional(&engine).await.err(),
            Some(EngineError::NotFound(_))
        ));

        let known = MosaicEndpoint::NamedCatalog { name: "demo".into() };
        let (resolved, sid) = known.resolve_with_source_id(&engine).await.unwrap();
        assert!(matches!(resolved, ResolvedMosaic::Catalog { .. }));
        assert!(sid.starts_with("#cat=") && sid.contains(":g"), "unexpected source id: {sid}");
        assert!(known.resolve_optional(&engine).await.unwrap().is_some());
    }

    #[test]
    fn is_temporal_mosaic_route_matrix() {
        assert!(is_temporal_mosaic_route(&Method::GET, &["mosaicjson", "tiles", "0", "0", "0.png"]));
        assert!(is_temporal_mosaic_route(
            &Method::GET,
            &["mosaicjson", "tiles", "WebMercatorQuad", "2", "1", "1@2x.webp"]
        ));
        assert!(is_temporal_mosaic_route(&Method::GET, &["mosaic", "tiles", "0", "0", "0.png"]));
        assert!(is_temporal_mosaic_route(
            &Method::GET,
            &["mosaic", "demo", "tiles", "0", "0", "0.png"]
        ));
        assert!(is_temporal_mosaic_route(
            &Method::GET,
            &["mosaic", "demo", "tiles", "WorldCRS84Quad", "1", "0", "0.png"]
        ));

        // Invalid tile coordinates, reserved catalog names, unmatched prefixes, and unsupported methods.
        assert!(!is_temporal_mosaic_route(&Method::GET, &["mosaicjson", "tiles", "badz", "0", "0.png"]));
        assert!(!is_temporal_mosaic_route(&Method::GET, &["mosaic", "register", "tiles", "0", "0", "0.png"]));
        assert!(!is_temporal_mosaic_route(&Method::GET, &["cog", "tiles", "0", "0", "0.png"]));
        assert!(!is_temporal_mosaic_route(&Method::DELETE, &["mosaic", "demo", "tiles", "0", "0", "0.png"]));
    }

    #[test]
    fn method_not_allowed_for_sub_sets_expected_allow_header() {
        let named = MosaicEndpoint::NamedCatalog { name: "demo".into() };
        let mj = MosaicEndpoint::MosaicJson { url: None };

        for sub in [
            &["validate"][..],
            &["feature"][..],
            &["feature", "128x128.png"][..],
            &["points"][..],
            &["profile"][..],
        ] {
            let resp = method_not_allowed_for_sub(&named, sub);
            assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
            assert_eq!(resp.headers().get(ALLOW).unwrap(), "POST");
        }

        let stats = method_not_allowed_for_sub(&named, &["statistics"]);
        assert_eq!(stats.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(stats.headers().get(ALLOW).unwrap(), "GET, POST, HEAD");

        let root_named = method_not_allowed_for_sub(&named, &[]);
        assert_eq!(root_named.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(root_named.headers().get(ALLOW).unwrap(), "GET, HEAD, DELETE");

        let root_mj = method_not_allowed_for_sub(&mj, &[]);
        assert_eq!(root_mj.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(root_mj.headers().get(ALLOW).unwrap(), "GET, HEAD");

        let info = method_not_allowed_for_sub(&named, &["info"]);
        assert_eq!(info.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(info.headers().get(ALLOW).unwrap(), "GET, HEAD");
    }

    #[tokio::test]
    async fn handle_rejects_percentile_rescale_and_temporal_error_paths() {
        let engine = engine_with_catalog("demo");

        // Percentile / auto rescale is rejected on mosaic routes before any I/O.
        for uri in [
            "/mosaic/demo/info?rescale=auto",
            "/mosaicjson/info?rescale=p2,p98",
        ] {
            let (st, _, body) = send_req(&engine, Method::GET, uri, Bytes::new()).await;
            assert_eq!(st, StatusCode::BAD_REQUEST, "uri={uri}");
            let text = String::from_utf8_lossy(&body);
            assert!(
                text.contains("rescale=auto") || text.contains("percentile rescale"),
                "unexpected body for {uri}: {text}"
            );
        }

        // Temporal mosaic: missing ?url= on /mosaicjson -> 400.
        let (st, _, body) = send_req(
            &engine,
            Method::GET,
            "/mosaicjson/tiles/0/0/0.png?datetime_a=2024-01-01/2024-02-01&datetime_b=2024-03-01/2024-04-01&expression=t2_b1-t1_b1",
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert!(
            String::from_utf8_lossy(&body).contains("missing ?url="),
            "unexpected body: {}",
            String::from_utf8_lossy(&body)
        );

        // Temporal mosaic: /mosaic/tiles with 0 or 2 ?url= -> 400.
        for uri in [
            "/mosaic/tiles/0/0/0.png?datetime_a=2024-01-01/2024-02-01&datetime_b=2024-03-01/2024-04-01&expression=t2_b1-t1_b1",
            "/mosaic/tiles/0/0/0.png?url=a.json&url=b.json&datetime_a=2024-01-01/2024-02-01&datetime_b=2024-03-01/2024-04-01&expression=t2_b1-t1_b1",
        ] {
            let (st, _, body) = send_req(&engine, Method::GET, uri, Bytes::new()).await;
            assert_eq!(st, StatusCode::BAD_REQUEST, "uri={uri}");
            assert!(
                String::from_utf8_lossy(&body).contains("single ?url= catalog"),
                "unexpected body for {uri}: {}",
                String::from_utf8_lossy(&body)
            );
        }

        // Temporal mosaic: unknown named catalog -> 404.
        let (st, _, _) = send_req(
            &engine,
            Method::GET,
            "/mosaic/missing/tiles/0/0/0.png?datetime_a=2024-01-01/2024-02-01&datetime_b=2024-03-01/2024-04-01&expression=t2_b1-t1_b1",
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::NOT_FOUND);

        // Temporal mosaic: missing ?expression= or invalid window spec -> 422.
        let (st, _, _) = send_req(
            &engine,
            Method::GET,
            "/mosaic/demo/tiles/0/0/0.png?datetime_a=not-a-date&datetime_b=2024-03-01/2024-04-01",
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[tokio::test]
    async fn handle_dispatch_404_and_405_paths() {
        let engine = engine_with_catalog("demo");

        // Unmatched / reserved routes -> 404.
        for (method, uri) in [
            (Method::GET, "/mosaic"),
            (Method::GET, "/mosaic/register"),
            (Method::DELETE, "/mosaic/register"),
            (Method::DELETE, "/mosaic/tiles"),
        ] {
            let (st, _, _) = send_req(&engine, method.clone(), uri, Bytes::new()).await;
            assert_eq!(st, StatusCode::NOT_FOUND, "{method} {uri}");
        }

        // POST-only subroutes called with GET -> 405 with Allow: POST.
        for uri in [
            "/mosaic/demo/validate",
            "/mosaic/demo/points",
            "/mosaic/demo/profile",
            "/mosaic/demo/feature",
            "/mosaicjson/validate",
        ] {
            let (st, hdrs, _) = send_req(&engine, Method::GET, uri, Bytes::new()).await;
            assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED, "GET {uri}");
            assert_eq!(hdrs.get(ALLOW).unwrap(), "POST");
        }

        // GET-only subroutes called with POST -> 405 with Allow: GET, HEAD.
        for uri in [
            "/mosaic/demo/info",
            "/mosaic/demo/bounds",
            "/mosaic/demo/tilejson.json",
        ] {
            let (st, hdrs, _) = send_req(&engine, Method::POST, uri, Bytes::new()).await;
            assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED, "POST {uri}");
            assert_eq!(hdrs.get(ALLOW).unwrap(), "GET, HEAD");
        }

        // Statistics with PUT -> 405 with Allow: GET, POST, HEAD.
        let (st, hdrs, _) = send_req(&engine, Method::PUT, "/mosaic/demo/statistics", Bytes::new()).await;
        assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(hdrs.get(ALLOW).unwrap(), "GET, POST, HEAD");

        // Root named catalog with PUT -> 405 with Allow: GET, HEAD, DELETE.
        let (st, hdrs, _) = send_req(&engine, Method::PUT, "/mosaic/demo", Bytes::new()).await;
        assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(hdrs.get(ALLOW).unwrap(), "GET, HEAD, DELETE");

        // Root mosaicjson with PUT -> 405 with Allow: GET, HEAD.
        let (st, hdrs, _) = send_req(&engine, Method::PUT, "/mosaicjson", Bytes::new()).await;
        assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(hdrs.get(ALLOW).unwrap(), "GET, HEAD");
    }

    #[tokio::test]
    async fn two_engines_serving_different_mosaicjson_revisions_produce_distinct_tile_cache_keys_1631() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let make_tif = |val: f64| -> Vec<u8> {
            cogzilla_tiler::deps::tiff::geotiff::write_geotiff_typed_f64(
                &[val; 16],
                1,
                cogzilla_tiler::deps::raster::SampleType::Uint8,
                cogzilla_tiler::deps::tiff::geotiff::GeoTiffGridSpec::uncompressed(
                    4,
                    4,
                    [-180.0, -85.0, 180.0, 85.0],
                    4326,
                    false,
                ),
            )
            .to_vec()
        };
        let tif_a = Arc::new(make_tif(20.0));
        let tif_b = Arc::new(make_tif(220.0));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let uri = format!("http://{addr}/shared-mosaic.json");
        let body_a = format!(
            r#"{{"mosaicjson":"0.0.2","version":"1.0.0","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"bounds":[-180,-85,180,85],"tiles":{{"":["http://{addr}/rev_a.tif"]}}}}"#
        );
        let body_b = format!(
            r#"{{"mosaicjson":"0.0.2","version":"1.0.0","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"bounds":[-180,-85,180,85],"tiles":{{"":["http://{addr}/rev_b.tif"]}}}}"#
        );
        let mosaic_hits = Arc::new(AtomicUsize::new(0));

        let server = {
            let mosaic_hits = Arc::clone(&mosaic_hits);
            let tif_a = Arc::clone(&tif_a);
            let tif_b = Arc::clone(&tif_b);
            tokio::spawn(async move {
                loop {
                    let Ok((mut stream, _)) = listener.accept().await else {
                        break;
                    };
                    let mut buf = [0u8; 4096];
                    let n = stream.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let mut lines = req.lines();
                    let first = lines.next().unwrap_or("");
                    let mut parts = first.split_whitespace();
                    let method = parts.next().unwrap_or("GET");
                    let path = parts.next().unwrap_or("/");
                    let range_hdr = lines
                        .find(|l| l.to_ascii_lowercase().starts_with("range:"))
                        .and_then(|l| l.split_once(':'))
                        .map(|(_, v)| v.trim().to_string());

                    let (ct, payload): (&str, Vec<u8>) = match path {
                        "/shared-mosaic.json" => {
                            let hit = mosaic_hits.fetch_add(1, Ordering::AcqRel);
                            let body = if hit == 0 { &body_a } else { &body_b };
                            ("application/json", body.as_bytes().to_vec())
                        }
                        "/rev_a.tif" => ("image/tiff", tif_a.as_ref().clone()),
                        "/rev_b.tif" => ("image/tiff", tif_b.as_ref().clone()),
                        _ => {
                            let _ = stream
                                .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                                .await;
                            let _ = stream.shutdown().await;
                            continue;
                        }
                    };

                    let total = payload.len();
                    let (status, extra_hdr, slice): (&str, String, &[u8]) = if let Some(range) =
                        range_hdr.as_deref().and_then(|r| r.strip_prefix("bytes="))
                    {
                        let (s, e) = range.split_once('-').unwrap_or(("0", ""));
                        let start: usize = s.parse().unwrap_or(0);
                        let end: usize = e
                            .parse::<usize>()
                            .unwrap_or(total.saturating_sub(1))
                            .min(total.saturating_sub(1));
                        (
                            "206 Partial Content",
                            format!("Content-Range: bytes {start}-{end}/{total}\r\n"),
                            &payload[start..=end],
                        )
                    } else {
                        ("200 OK", String::new(), payload.as_slice())
                    };
                    let head = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: {ct}\r\nAccept-Ranges: bytes\r\n{extra_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n",
                        slice.len()
                    );
                    let _ = stream.write_all(head.as_bytes()).await;
                    if method != "HEAD" {
                        let _ = stream.write_all(slice).await;
                    }
                    let _ = stream.shutdown().await;
                }
            })
        };

        let engine_a = Arc::new(TileEngine::with_store_and_tile_cache(
            Arc::new(cogzilla_tiler::deps::io::CogStore::new(1024 * 1024)),
            1024 * 1024,
        ));
        let engine_b = Arc::new(TileEngine::with_store_and_tile_cache(
            Arc::new(cogzilla_tiler::deps::io::CogStore::new(1024 * 1024)),
            1024 * 1024,
        ));

        let tile_req = format!("/mosaicjson/tiles/WebMercatorQuad/0/0/0.png?url={uri}");
        let (st_a, _, tile_a) = send_req(&engine_a, Method::GET, &tile_req, Bytes::new()).await;
        let (st_b, _, tile_b) = send_req(&engine_b, Method::GET, &tile_req, Bytes::new()).await;
        assert_eq!(st_a, StatusCode::OK);
        assert_eq!(st_b, StatusCode::OK);
        assert_ne!(
            tile_a, tile_b,
            "two TileEngine instances serving different revisions of the same MosaicJSON URI must render distinct tile bytes"
        );

        let hash_a = engine_a
            .mosaicjson_source_hash(&uri)
            .expect("engine_a must cache its MosaicJSON revision hash");
        let hash_b = engine_b
            .mosaicjson_source_hash(&uri)
            .expect("engine_b must cache its MosaicJSON revision hash");
        assert_ne!(
            hash_a, hash_b,
            "two TileEngine instances serving different revisions must record distinct source hashes"
        );

        let key_a = format!("{tile_req}#mj={hash_a:016x}");
        let key_b = format!("{tile_req}#mj={hash_b:016x}");
        assert_ne!(key_a, key_b);
        assert!(
            engine_a.tile_cache.get(&key_a).is_some() && engine_a.tile_cache.get(&key_b).is_none(),
            "engine_a tile cache must hold only its own revision key"
        );
        assert!(
            engine_b.tile_cache.get(&key_b).is_some() && engine_b.tile_cache.get(&key_a).is_none(),
            "engine_b tile cache must hold only its own revision key"
        );

        // Repeated requests hit each engine's own warm tile cache with no cross-engine contamination.
        let (st_a2, _, tile_a2) = send_req(&engine_a, Method::GET, &tile_req, Bytes::new()).await;
        let (st_b2, _, tile_b2) = send_req(&engine_b, Method::GET, &tile_req, Bytes::new()).await;
        assert_eq!(st_a2, StatusCode::OK);
        assert_eq!(st_b2, StatusCode::OK);
        assert_eq!(tile_a2, tile_a);
        assert_eq!(tile_b2, tile_b);
        assert_eq!(mosaic_hits.load(Ordering::Acquire), 2);

        server.abort();
    }

    #[tokio::test]
    async fn mosaic_partial_results_surface_failed_assets_and_disable_caching_2030() {
        use hyper::header::{CACHE_CONTROL, ETAG, IF_NONE_MATCH};

        let tif_bytes = cogzilla_tiler::deps::tiff::geotiff::write_geotiff_typed_f64(
            &[120.0; 16],
            1,
            cogzilla_tiler::deps::raster::SampleType::Uint8,
            cogzilla_tiler::deps::tiff::geotiff::GeoTiffGridSpec::uncompressed(
                4,
                4,
                [-10.0, -10.0, 10.0, 10.0],
                4326,
                false,
            ),
        );
        let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let valid_tif_path = std::env::temp_dir().join(format!(
            "cogzilla_api_mosaicjson_valid_{}_{}.tif",
            std::process::id(),
            n
        ));
        std::fs::write(&valid_tif_path, &tif_bytes).expect("write valid temp tif");
        let _valid_guard = TempFileGuard(valid_tif_path.clone());
        let valid_str = valid_tif_path.to_string_lossy().into_owned();

        let missing_path = std::env::temp_dir().join(format!(
            "cogzilla_api_mosaicjson_missing_{}_{}.tif",
            std::process::id(),
            n
        ));
        let missing_str = missing_path.to_string_lossy().into_owned();

        // A readable COG on a different grid (so the exact same-grid polygon fast path declines)
        // and a copy whose pixel data is cut off (opens, then fails at block read).
        let extra_tif = |tag: &str, bytes: &[u8]| {
            let path = std::env::temp_dir()
                .join(format!("cogzilla_api_mosaicjson_{tag}_{}_{n}.tif", std::process::id()));
            std::fs::write(&path, bytes).expect("write temp tif");
            TempFileGuard(path)
        };
        let other_grid_tif = extra_tif(
            "other_grid",
            &cogzilla_tiler::deps::tiff::geotiff::write_geotiff_typed_f64(
                &[60.0; 64],
                1,
                cogzilla_tiler::deps::raster::SampleType::Uint8,
                cogzilla_tiler::deps::tiff::geotiff::GeoTiffGridSpec::uncompressed(
                    8,
                    8,
                    [-10.0, -10.0, 10.0, 10.0],
                    4326,
                    false,
                ),
            ),
        );
        let truncated_tif = extra_tif("truncated", &tif_bytes[..tif_bytes.len() - 16]);
        let truncated_str = truncated_tif.path_str();

        let partial_mj = serde_json::json!({
            "mosaicjson": "0.0.2",
            "version": "1.0.0",
            "minzoom": 0,
            "maxzoom": 4,
            "quadkey_zoom": 0,
            "bounds": [-10.0, -10.0, 10.0, 10.0],
            "tiles": { "": [&missing_str, &valid_str] }
        })
        .to_string();
        let partial_mj_file = TempFileGuard::new(&partial_mj);
        let mut hetero_mj: serde_json::Value = serde_json::from_str(&partial_mj).unwrap();
        hetero_mj["tiles"][""] = serde_json::json!([&valid_str, &missing_str, other_grid_tif.path_str()]);
        let hetero_mj_file = TempFileGuard::new(&hetero_mj.to_string());

        let clean_mj = serde_json::json!({
            "mosaicjson": "0.0.2",
            "version": "1.0.0",
            "minzoom": 0,
            "maxzoom": 4,
            "quadkey_zoom": 0,
            "bounds": [-10.0, -10.0, 10.0, 10.0],
            "tiles": { "": [&valid_str] }
        })
        .to_string();
        let clean_mj_file = TempFileGuard::new(&clean_mj);

        let engine = Arc::new(TileEngine::new(1024 * 1024));
        let feature_body = Bytes::from(
            serde_json::json!({
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [-10.0, -10.0],
                        [10.0, -10.0],
                        [10.0, 10.0],
                        [-10.0, 10.0],
                        [-10.0, -10.0]
                    ]]
                },
                "properties": {}
            })
            .to_string(),
        );

        // 1. GET /mosaicjson/bbox with one valid COG and one missing file.
        let partial_bbox_uri = format!(
            "/mosaicjson/bbox/-10,-10,10,10/64x64.png?url={}",
            partial_mj_file.path_str()
        );
        let (st, hdrs, body) = send_req(&engine, Method::GET, &partial_bbox_uri, Bytes::new()).await;
        assert_eq!(st, StatusCode::OK, "body: {}", String::from_utf8_lossy(&body));
        assert_eq!(hdrs.get(CACHE_CONTROL).and_then(|v| v.to_str().ok()), Some("no-store"));
        assert!(hdrs.get(ETAG).is_none(), "partial bbox response must omit ETag");
        let failed_hdr = hdrs
            .get("x-failed-assets")
            .expect("partial bbox response must include X-Failed-Assets")
            .to_str()
            .unwrap();
        assert!(
            failed_hdr.contains(&missing_str),
            "X-Failed-Assets ({failed_hdr}) must contain missing path ({missing_str})"
        );
        assert!(hdrs.contains_key("x-assets"), "partial bbox response must still include X-Assets");
        assert!(hdrs.contains_key("content-bbox"), "partial bbox response must still include Content-Bbox");

        // Even with `If-None-Match: *`, partial bbox must return 200 OK (never 304) with no-store and no ETag.
        let req_inm = Request::builder()
            .method(Method::GET)
            .uri(&partial_bbox_uri)
            .header(IF_NONE_MATCH, "*")
            .body(Bytes::new())
            .unwrap();
        let resp_inm = handle_bytes_request(Arc::clone(&engine), req_inm).await;
        assert_eq!(resp_inm.status(), StatusCode::OK);
        assert_eq!(
            resp_inm.headers().get(CACHE_CONTROL).and_then(|v| v.to_str().ok()),
            Some("no-store")
        );
        assert!(resp_inm.headers().get(ETAG).is_none());
        assert!(resp_inm.headers().contains_key("x-failed-assets"));

        // 2. POST /mosaicjson/feature with the same partial MosaicJSON.
        let partial_feat_uri = format!(
            "/mosaicjson/feature/64x64.png?url={}",
            partial_mj_file.path_str()
        );
        let (st, hdrs, body) =
            send_req(&engine, Method::POST, &partial_feat_uri, feature_body.clone()).await;
        assert_eq!(st, StatusCode::OK, "body: {}", String::from_utf8_lossy(&body));
        assert_eq!(hdrs.get(CACHE_CONTROL).and_then(|v| v.to_str().ok()), Some("no-store"));
        assert!(hdrs.get(ETAG).is_none(), "partial feature response must omit ETag");
        let failed_hdr = hdrs
            .get("x-failed-assets")
            .expect("partial feature response must include X-Failed-Assets")
            .to_str()
            .unwrap();
        assert!(
            failed_hdr.contains(&missing_str),
            "X-Failed-Assets ({failed_hdr}) must contain missing path ({missing_str})"
        );
        assert!(hdrs.contains_key("x-assets"), "partial feature response must still include X-Assets");

        // 3. Clean MosaicJSON (no failed assets): ETag present, Cache-Control != no-store, X-Failed-Assets absent.
        let clean_bbox_uri = format!(
            "/mosaicjson/bbox/-10,-10,10,10/64x64.png?url={}",
            clean_mj_file.path_str()
        );
        let (st, hdrs, body) = send_req(&engine, Method::GET, &clean_bbox_uri, Bytes::new()).await;
        assert_eq!(st, StatusCode::OK, "body: {}", String::from_utf8_lossy(&body));
        assert!(hdrs.get("x-failed-assets").is_none());
        assert!(hdrs.get(ETAG).is_some(), "clean bbox response must include ETag");
        assert_ne!(
            hdrs.get(CACHE_CONTROL).and_then(|v| v.to_str().ok()),
            Some("no-store"),
            "clean bbox response must remain cacheable"
        );

        let clean_feat_uri = format!(
            "/mosaicjson/feature/64x64.png?url={}",
            clean_mj_file.path_str()
        );
        let (st, hdrs, body) =
            send_req(&engine, Method::POST, &clean_feat_uri, feature_body.clone()).await;
        assert_eq!(st, StatusCode::OK, "body: {}", String::from_utf8_lossy(&body));
        assert!(hdrs.get("x-failed-assets").is_none());
        assert_ne!(
            hdrs.get(CACHE_CONTROL).and_then(|v| v.to_str().ok()),
            Some("no-store"),
            "clean feature response must not emit no-store"
        );

        // 4. Statistics over the partial MosaicJSON, and every dual-window route over a catalog
        //    whose first window lists the missing file ahead of the readable one.
        let features = [
            ["t1_missing", "2024-01-15T00:00:00Z", missing_str.as_str()],
            ["t1", "2024-01-15T00:00:00Z", valid_str.as_str()],
            ["t1_truncated", "2024-01-15T00:00:00Z", truncated_str.as_str()],
            ["t2", "2024-06-15T00:00:00Z", valid_str.as_str()],
        ]
        .map(|[id, dt, href]| {
            serde_json::json!({
                "type": "Feature",
                "id": id,
                "bbox": [-10.0, -10.0, 10.0, 10.0],
                "properties": { "datetime": dt },
                "assets": { "visual": { "href": href } }
            })
        });
        let catalog = serde_json::json!({ "type": "FeatureCollection", "features": features }).to_string();
        let catalog_file = TempFileGuard::new(&catalog);
        let partial = partial_mj_file.path_str();
        let hetero = hetero_mj_file.path_str();
        let feature = String::from_utf8_lossy(&feature_body);
        let two_features = format!(r#"{{"type":"FeatureCollection","features":[{feature},{feature}]}}"#);
        let dt_q = format!(
            "url={}&datetime_a=2024-01-01/2024-01-31&datetime_b=2024-06-01/2024-06-30&pixel_selection=mean&expression=t2_b1-t1_b1",
            catalog_file.path_str()
        );
        for (method, uri, body) in [
            (Method::GET, format!("/mosaicjson/statistics?url={partial}"), Bytes::new()),
            (Method::POST, format!("/mosaicjson/statistics?url={partial}"), feature_body.clone()),
            (Method::POST, format!("/mosaicjson/statistics?url={partial}"), Bytes::from(two_features)),
            (Method::POST, format!("/mosaicjson/statistics?url={hetero}"), feature_body.clone()),
            (Method::GET, format!("/mosaicjson/tiles/0/0/0.png?{dt_q}"), Bytes::new()),
            (Method::GET, format!("/mosaicjson/bbox/-10,-10,10,10/64x64.png?{dt_q}"), Bytes::new()),
            (Method::POST, format!("/mosaicjson/feature/64x64.png?{dt_q}"), feature_body.clone()),
            (Method::GET, format!("/mosaicjson/point/0,0?{dt_q}"), Bytes::new()),
            (Method::POST, format!("/mosaicjson/points?{dt_q}"), Bytes::from_static(br#"{"coordinates":[[0,0]]}"#)),
            (Method::GET, format!("/mosaicjson/statistics?{dt_q}"), Bytes::new()),
            (Method::POST, format!("/mosaicjson/statistics?{dt_q}"), feature_body.clone()),
        ] {
            let label = format!("{method} {uri}");
            let (st, hdrs, body) = send_req(&engine, method, &uri, body).await;
            assert_eq!(st, StatusCode::OK, "{label}: {}", String::from_utf8_lossy(&body));
            assert_eq!(hdrs.get(CACHE_CONTROL).and_then(|v| v.to_str().ok()), Some("no-store"), "{label}");
            assert!(hdrs.get(ETAG).is_none(), "{label} must omit ETag");
            let failed_hdr = hdrs.get("x-failed-assets").and_then(|v| v.to_str().ok()).unwrap_or_default();
            assert_eq!(failed_hdr.matches(&missing_str).count(), 1, "{label}: X-Failed-Assets ({failed_hdr}) must name {missing_str} once");
        }
    }
}
