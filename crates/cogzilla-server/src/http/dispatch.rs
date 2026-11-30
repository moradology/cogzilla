use super::*;

pub(super) async fn handle_request_inner<B>(
    engine: Arc<TileEngine>,
    req: Request<B>,
    is_head: bool,
) -> Result<Resp, Infallible>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let proto = req
        .headers()
        .get("x-forwarded-proto")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.split(',').next())
        .map(|s| s.trim())
        .filter(|&s| s.eq_ignore_ascii_case("https") || s.eq_ignore_ascii_case("http"))
        .map(|s| s.to_ascii_lowercase())
        .or_else(|| {
            req.uri()
                .scheme_str()
                .filter(|&s| s.eq_ignore_ascii_case("https") || s.eq_ignore_ascii_case("http"))
                .map(|s| s.to_ascii_lowercase())
        })
        .unwrap_or_else(|| "http".to_string());
    let valid_host = |s: &&str| {
        !s.is_empty()
            && !s.contains('@')
            && s.parse::<hyper::http::uri::Authority>().is_ok()
    };
    let host_raw = req
        .headers()
        .get("x-forwarded-host")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.split(',').next())
        .map(|s| s.trim())
        .filter(valid_host)
        .or_else(|| {
            req.headers()
                .get("host")
                .and_then(|v| v.to_str().ok())
                .map(|s| s.trim())
                .filter(valid_host)
        })
        .or_else(|| req.uri().authority().map(|a| a.as_str()))
        .unwrap_or("127.0.0.1:8080");
    let forwarded_prefix = req
        .headers()
        .get("x-forwarded-prefix")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().trim_end_matches('/'))
        .filter(|s| {
            !s.is_empty()
                && s.starts_with('/')
                && !s.contains("//")
                && !s.contains("..")
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~'))
        })
        .map(|s| s.to_string())
        .unwrap_or_default();
    let host = format!("{proto}://{host_raw}{forwarded_prefix}");
    let if_none_match = req
        .headers()
        .get(IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    let method = if is_head {
        Method::GET
    } else {
        req.method().clone()
    };
    let is_post = method == Method::POST;
    let if_none_match = if is_post { None } else { if_none_match };
    let path = req.uri().path().to_string();
    let raw_query = req.uri().query().unwrap_or("").to_string();
    #[cfg(feature = "pgstac")]
    let raw_query = if path.starts_with("/searches/") || path.starts_with("/collections/") {
        pgstac::plain_numbers(&raw_query)
    } else {
        raw_query
    };

    if method == Method::OPTIONS {
        let mut resp = plain_resp(StatusCode::NO_CONTENT, Bytes::new(), "text/plain");
        resp.headers_mut().insert(
            hyper::header::ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static("GET, POST, HEAD, OPTIONS"),
        );
        resp.headers_mut().insert(
            hyper::header::ACCESS_CONTROL_ALLOW_HEADERS,
            HeaderValue::from_static("Content-Type, If-None-Match, Authorization, X-Request-Id"),
        );
        return Ok(resp);
    }

    if method == Method::GET && path == "/healthz" {
        return Ok(plain_resp(StatusCode::OK, Bytes::from_static(b"ok"), "text/plain"));
    }

    if method == Method::GET && path == "/readyz" {
        #[cfg(feature = "pgstac")]
        if let Some(pg) = engine.pgstac() {
            match tokio::time::timeout(std::time::Duration::from_secs(3), pg.version()).await {
                Ok(Ok(_)) => {}
                Ok(Err(e)) => {
                    tracing::warn!(error = %e, "readiness check failed: pgSTAC unreachable");
                    let mut resp = plain_resp(
                        StatusCode::SERVICE_UNAVAILABLE,
                        Bytes::from_static(b"not ready: pgSTAC unreachable"),
                        "text/plain",
                    );
                    resp.headers_mut()
                        .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
                    return Ok(resp);
                }
                Err(_) => {
                    tracing::warn!("readiness check failed: pgSTAC timed out");
                    let mut resp = plain_resp(
                        StatusCode::SERVICE_UNAVAILABLE,
                        Bytes::from_static(b"not ready: pgSTAC timed out"),
                        "text/plain",
                    );
                    resp.headers_mut()
                        .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
                    return Ok(resp);
                }
            }
        }
        let mut resp = plain_resp(StatusCode::OK, Bytes::from_static(b"ok"), "text/plain");
        resp.headers_mut()
            .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
        return Ok(resp);
    }

    if method == Method::GET && (path == "/conformance" || path == "/conformance/") {
        let conf = serde_json::json!({
            "conformsTo": [
                "http://www.opengis.net/spec/ogcapi-common-1/1.0/conf/core",
                "http://www.opengis.net/spec/ogcapi-common-1/1.0/conf/landing-page",
                "http://www.opengis.net/spec/ogcapi-common-1/1.0/conf/oas30",
                "http://www.opengis.net/spec/ogcapi-common-1/1.0/conf/json",
                "http://www.opengis.net/spec/ogcapi-common-1/1.0/conf/html",
                "http://www.opengis.net/spec/ogcapi-tiles-1/1.0/conf/core",
                "http://www.opengis.net/spec/ogcapi-tiles-1/1.0/conf/tileset",
                "http://www.opengis.net/spec/ogcapi-tiles-1/1.0/conf/tilesets-list",
                "http://www.opengis.net/spec/ogcapi-tiles-1/1.0/conf/dataset-tilesets",
                "http://www.opengis.net/spec/ogcapi-tiles-1/1.0/conf/geodata-tilesets",
                "http://www.opengis.net/spec/ogcapi-tiles-1/1.0/conf/png",
                "http://www.opengis.net/spec/ogcapi-tiles-1/1.0/conf/jpeg",
                "http://www.opengis.net/spec/ogcapi-tiles-1/1.0/conf/tiff",
                "http://www.opengis.net/spec/ogcapi-maps-1/1.0/conf/core",
                "http://www.opengis.net/spec/ogcapi-maps-1/1.0/conf/crs",
                "http://www.opengis.net/spec/ogcapi-maps-1/1.0/conf/scaling",
                "http://www.opengis.net/spec/ogcapi-maps-1/1.0/conf/spatial-subsetting",
                "http://www.opengis.net/spec/ogcapi-maps-1/1.0/conf/png",
                "http://www.opengis.net/spec/ogcapi-maps-1/1.0/conf/jpeg",
                "http://www.opengis.net/spec/ogcapi-maps-1/1.0/conf/tiff",
                "http://www.opengis.net/spec/tms/2.0/conf/tilematrixset",
                "http://www.opengis.net/spec/tms/2.0/conf/json-tilematrixset",
                "http://www.opengis.net/spec/tms/2.0/conf/tilematrixsetlimits"
            ]
        });
        return Ok(plain_resp(
            StatusCode::OK,
            Bytes::from(conf.to_string()),
            "application/json",
        ));
    }

    if method == Method::GET && (path == "/" || path == "/index.html") {
        let wants_json = raw_query.split('&').any(|kv| kv == "f=json")
            || (path == "/"
                && req
                    .headers()
                    .get("accept")
                    .and_then(|v| v.to_str().ok())
                    .is_some_and(|a| a.contains("application/json") && !a.contains("text/html")));
        if wants_json {
            let landing = serde_json::json!({
                "title": "cogzilla",
                "description": "Zero-GDAL Rust + SIMD drop-in TiTiler COG, STAC & MosaicJSON tile server",
                "links": [
                    { "href": format!("{host}/"), "rel": "self", "type": "application/json", "title": "Landing Page" },
                    { "href": format!("{host}/api"), "rel": "service-desc", "type": "application/vnd.oai.openapi+json;version=3.0", "title": "OpenAPI definition" },
                    { "href": format!("{host}/api.html"), "rel": "service-doc", "type": "text/html", "title": "Swagger UI" },
                    { "href": format!("{host}/conformance"), "rel": "conformance", "type": "application/json", "title": "OGC API conformance classes" },
                    { "href": format!("{host}/tileMatrixSets"), "rel": "http://www.opengis.net/def/rel/ogc/1.0/tiling-schemes", "type": "application/json", "title": "TileMatrixSets" },
                    { "href": format!("{host}/colorMaps"), "rel": "data", "type": "application/json", "title": "ColorMaps" },
                    { "href": format!("{host}/algorithms"), "rel": "data", "type": "application/json", "title": "Algorithms" }
                ]
            });
            let mut resp = plain_resp(
                StatusCode::OK,
                Bytes::from(landing.to_string()),
                "application/json",
            );
            resp.headers_mut()
                .insert(hyper::header::VARY, HeaderValue::from_static("Accept"));
            return Ok(resp);
        }
        let base_path_js = serde_json::to_string(&forwarded_prefix)
            .unwrap_or_else(|_| "\"\"".to_string())
            .replace("</", "<\\/");
        let git_sha_js = serde_json::to_string(&build_git_sha().unwrap_or_default())
            .unwrap_or_else(|_| "\"\"".to_string())
            .replace("</", "<\\/");
        let html = include_str!("../landing.html")
            .replace("{{VERSION}}", env!("CARGO_PKG_VERSION"))
            .replace("{{BASE_PATH}}", &forwarded_prefix)
            .replace("{{BASE_PATH_JS}}", &base_path_js)
            .replace("{{GIT_SHA_JS}}", &git_sha_js);
        let mut resp = plain_resp(StatusCode::OK, Bytes::from(html), "text/html; charset=utf-8");
        if path == "/" {
            resp.headers_mut()
                .insert(hyper::header::VARY, HeaderValue::from_static("Accept"));
        }
        return Ok(resp);
    }

    if method == Method::GET && (path == "/openapi.json" || path == "/api") {
        let ct = if path == "/api" {
            "application/vnd.oai.openapi+json;version=3.1"
        } else {
            "application/json"
        };
        // The shared document, with the pgSTAC routes' paths beside its own.
        #[cfg_attr(not(feature = "pgstac"), allow(unused_mut))]
        let mut body = crate::openapi::openapi_json_bytes();
        #[cfg(feature = "pgstac")]
        if let Ok(mut spec) = serde_json::from_slice::<serde_json::Value>(&body)
            && let (Some(paths), serde_json::Value::Object(extra)) =
                (spec["paths"].as_object_mut(), pgstac::openapi_paths())
        {
            paths.extend(extra);
            body = Bytes::from(spec.to_string());
        }
        return Ok(plain_resp(StatusCode::OK, body, ct));
    }

    if method == Method::GET && (path == "/docs" || path == "/api.html") {
        let spec_url_js = serde_json::to_string(&format!("{forwarded_prefix}/openapi.json"))
            .unwrap_or_else(|_| "\"/openapi.json\"".to_string())
            .replace("</", "<\\/");
        let html = format!(
            r#"<!DOCTYPE html>
<html><head><title>cogzilla API Docs</title>
<link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5/swagger-ui.css"/>
</head><body><div id="swagger-ui"></div>
<script src="https://unpkg.com/swagger-ui-dist@5/swagger-ui-bundle.js"></script>
<script>SwaggerUIBundle({{url:{spec_url_js},dom_id:'#swagger-ui'}});</script>
</body></html>"#
        );
        return Ok(plain_resp(
            StatusCode::OK,
            Bytes::from(html),
            "text/html; charset=utf-8",
        ));
    }

    if method == Method::GET && path == "/stats" {
        let body = metrics::render_stats_json(&engine);
        return Ok(plain_resp(StatusCode::OK, Bytes::from(body), "application/json"));
    }

    if method == Method::GET && path == "/metrics" {
        let prom = metrics::render_prometheus_metrics(&engine);
        return Ok(plain_resp(
            StatusCode::OK,
            Bytes::from(prom),
            "text/plain; version=0.0.4; charset=utf-8",
        ));
    }

    if method == Method::POST && path == "/admin/clear-cache" {
        engine.store.clear_open_uris();
        engine.store.cache.clear();
        engine.store.raw_cache.clear();
        engine.tile_cache.clear();
        engine.auto_rescale_cache.clear();
        engine.clear_gpu_caches();
        engine.stac_cache.clear();
        engine.mosaicjson_cache.clear();
        zarr::clear_zarr_cache();
        pmtiles::clear_pmtiles_cache();
        #[cfg(feature = "pgstac")]
        if let Some(pg) = engine.pgstac() {
            pg.clear_caches();
        }
        return Ok(plain_resp(StatusCode::OK, Bytes::from_static(b"cleared"), "text/plain"));
    }

    let segs: Vec<&str> = path.trim_matches('/').split('/').collect();
    let req_params = query::parse_family_request(segs.first().copied(), &raw_query);
    #[cfg_attr(not(feature = "pgstac"), allow(unused_mut))]
    let query::FamilyRequestParams {
        common: mut pq,
        family: req_family,
    } = req_params;
    let req_ctx = RequestCtx {
        engine: &engine,
        path: &path,
        raw_query: &raw_query,
        host: &host,
        forwarded_prefix: &forwarded_prefix,
        if_none_match: if_none_match.as_deref(),
    };

    // titiler-pgstac's item routes, /collections/{c}/items/{i}/..., are the /stac router over
    // an item read from pgSTAC instead of from `url`.
    #[cfg_attr(not(feature = "pgstac"), allow(unused_mut))]
    let mut pgstac_item: Option<Arc<StacItem>> = None;
    #[cfg(feature = "pgstac")]
    let mut pgstac_item_extent: Option<pgstac::ItemExtent> = None;
    #[cfg_attr(not(feature = "pgstac"), allow(unused_mut))]
    let mut stac_prefix = String::from("stac");
    #[cfg(feature = "pgstac")]
    let item_preview: Option<String>;
    #[cfg(feature = "pgstac")]
    let item_rest: Option<Vec<&str>> = match segs.as_slice() {
        ["collections", c, "items", i, rest @ ..] if !rest.is_empty() => {
            let ctx = pgstac::Ctx::from_request(req_ctx);
            // A feature posted for an item's statistics is read here: those are worked out by
            // the search routes, from the item alone, and never reach `/stac`.
            if method == Method::POST && rest == ["statistics"] {
                let body = match read_limited_body(req.into_body()).await {
                    Ok(body) => body,
                    Err(e) => return Ok(pgstac::engine_error(&e)),
                };
                return Ok(match Box::pin(pgstac::item_route(&ctx, &method, c, i, rest, &pq, Some(body))).await {
                    pgstac::ItemRoute::Done(resp) => resp,
                    pgstac::ItemRoute::Stac(..) => pgstac::bad_request("an item's statistics of a posted feature are worked out from the item alone".into()),
                });
            }
            match Box::pin(pgstac::item_route(&ctx, &method, c, i, rest, &pq, None)).await {
                pgstac::ItemRoute::Done(resp) => return Ok(pgstac_cacheable(resp, &method)),
                pgstac::ItemRoute::Stac(item, extent) => {
                    pgstac_item = Some(item);
                    pgstac_item_extent = extent;
                    // An item is one image: titiler-pgstac's item routes have no
                    // `pixel_selection`, and pass over any value of it.
                    pq.keys.retain(|k| k != "pixel_selection");
                    pq.errors.retain(|e| !e.starts_with("unsupported pixel_selection"));
                    // What the route does not read, titiler-pgstac passes over: not checked,
                    // and not seen by the routes' own checks of what each takes.
                    pq.errors.retain(|e| !pgstac::item_passes_over_error(&method, rest, e));
                    pq.keys.retain(|k| !pgstac::item_passes_over(&method, rest, k));
                    if pgstac::item_passes_over(&method, rest, "algorithm") {
                        (pq.algorithm, pq.algorithm_error, pq.algorithm_params_unread) = (None, None, None);
                    }
                    pq.pixel_selection = Selection::First;
                    // Band math on an item's point is applied to the `/stac` answer by
                    // `pgstac::item_fixup`, with TiTiler's names: `/stac` must not apply it first.
                    // An expression is over every band read, so the request's `bidx` does
                    // not narrow them first; each asset's own selection still applies.
                    match pgstac::item_asset_options(rest, &raw_query) {
                        Err(resp) => return Ok(resp),
                        Ok(Some((per_asset, own))) => {
                            pq.bidx = own;
                            pq.asset_bidx = per_asset;
                            pq.forget_asset_entries();
                        }
                        Ok(None) => {}
                    }
                    let pairs = pgstac::query_pairs(&raw_query);
                    let has_asset_math = pgstac::asset_math_asked(&pairs);
                    // Each asset's band math on a point is applied by `pgstac::item_fixup` to
                    // every band of the asset, named as such; `asset_as_band` names them there.
                    // A preview's stack is planned over the `assets=` entries, each with its own
                    // band math and bands (`expand_stac_asset_bidx`).
                    // titiler-pgstac reads the listed assets only, not one `asset_bidx` adds.
                    if (pgstac::item_preview_route(rest) || matches!(rest, ["statistics"]))
                        && pq.asset_entries.iter().any(|e| e.listed)
                    {
                        pq.asset_entries.retain(|e| e.listed);
                        pq.assets = pq.asset_entries.iter().map(|e| e.name.clone()).collect();
                    }
                    if matches!(rest, ["point", _]) && has_asset_math {
                        pgstac::point_asset_math_reads(&mut pq, &raw_query);
                    }
                    if matches!(rest, ["point", _]) && pq.expr_raw.take().is_some() {
                        pq.bidx.clear();
                    }
                    stac_prefix = format!("collections/{c}/items/{i}");
                    let mut as_stac = vec!["stac"];
                    // A preview with a side of zero in its path is the preview sized from
                    // the query, which is what works such a side out.
                    item_preview = pgstac::item_preview_by_query(rest, &mut pq);
                    match &item_preview {
                        Some(preview) => as_stac.push(preview),
                        None => as_stac.extend_from_slice(rest),
                    }
                    Some(as_stac)
                }
            }
        }
        _ => None,
    };
    #[cfg(feature = "pgstac")]
    let segs = item_rest.unwrap_or(segs);

    if let Err(msg) = validate_query(&segs, &pq) {
        if pgstac_item.is_none() {
            let param = msg
                .strip_prefix("invalid query parameter '")
                .or_else(|| msg.strip_prefix("invalid parameter '"))
                .and_then(|s| s.split('\'').next())
                .or_else(|| msg.starts_with("algorithm '").then_some("algorithm"));
            let loc = match param {
                Some(name) => serde_json::json!(["query", name]),
                None => serde_json::json!(["query"]),
            };
            let body = serde_json::json!({
                "detail": [
                    {
                        "type": "value_error",
                        "loc": loc,
                        "msg": msg,
                    }
                ]
            })
            .to_string();
            return Ok(plain_resp(
                StatusCode::UNPROCESSABLE_ENTITY,
                Bytes::from(body),
                "application/json",
            ));
        }
        // Item routes answer in JSON, and do band math on point values themselves.
        let point_math = segs.get(1) == Some(&"point") && msg.contains("'expression'");
        if !point_math {
            #[cfg(feature = "pgstac")]
            return Ok(pgstac::bad_request(msg));
            #[cfg(not(feature = "pgstac"))]
            return Ok(json_error_resp(StatusCode::BAD_REQUEST, &msg));
        }
    }

    // titiler-pgstac's routes: /searches/... and /collections/...
    if matches!(segs.first(), Some(&("searches" | "collections"))) {
        #[cfg(feature = "pgstac")]
        {
            let list = matches!(segs[..], ["searches"] | ["searches", "" | "list"]);
            let is_get = method == Method::GET;
            let cacheable = is_get && !list;
            let mut resp = Box::pin(pgstac::handle(req_ctx, method, &segs, pq, req)).await;
            if list && is_get && resp.status() == StatusCode::OK {
                // Prevent handle_request's default GET Cache-Control from caching live search listings.
                resp.headers_mut()
                    .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
            }
            return Ok(if cacheable { pgstac_cacheable(resp, &Method::GET) } else { resp });
        }
        #[cfg(not(feature = "pgstac"))]
        return Ok(json_error_resp(
            StatusCode::NOT_IMPLEMENTED,
            "pgSTAC routes (/searches, /collections) are disabled in this build (pgstac feature off)",
        ));
    }
    let supports_ps = route_supports_pixel_selection(&segs)
        || (pq.has_temporal_windows()
            && matches!(
                segs.as_slice(),
                ["mosaicjson" | "mosaic", "point", _] | ["mosaic", _, "point", _]
            ));
    let has_ps_key = pq
        .keys
        .iter()
        .any(|k| matches!(k.as_str(), "pixel_selection" | "pixel_selection_a" | "pixel_selection_b" | "pixel_selection_c" | "pixel_selection_d"));
    if has_ps_key && !supports_ps {
        return Ok(json_error_resp(
            StatusCode::BAD_REQUEST,
            "parameter 'pixel_selection' is only supported on mosaic tiles, bbox, feature, and statistics routes",
        ));
    }
    let any_quality_sel = pq.pixel_selection.accepts_quality_expr()
        || [
            pq.pixel_selection_a,
            pq.pixel_selection_b,
            pq.pixel_selection_c,
            pq.pixel_selection_d,
        ]
        .into_iter()
        .flatten()
        .any(Selection::accepts_quality_expr);
    let any_requires_quality = pq.pixel_selection.requires_quality_expr()
        || [
            pq.pixel_selection_a,
            pq.pixel_selection_b,
            pq.pixel_selection_c,
            pq.pixel_selection_d,
        ]
        .into_iter()
        .flatten()
        .any(Selection::requires_quality_expr);
    if pq.keys.iter().any(|k| k == "quality_expr") {
        if !supports_ps {
            return Ok(json_error_resp(
                StatusCode::BAD_REQUEST,
                "parameter 'quality_expr' is only supported on mosaic tiles, bbox, feature, and statistics routes",
            ));
        }
        if !any_quality_sel {
            return Ok(json_error_resp(
                StatusCode::BAD_REQUEST,
                &format!(
                    "quality_expr requires pixel_selection=quality_high or quality_low (got {})",
                    pq.pixel_selection.name()
                ),
            ));
        }
    } else if any_requires_quality && supports_ps {
        return Ok(json_error_resp(
            StatusCode::BAD_REQUEST,
            &format!(
                "pixel_selection={} requires ?quality_expr=...",
                pq.pixel_selection.name()
            ),
        ));
    }
    // Parameters the algorithm's model refuses, as TiTiler answers them, on the routes that
    // apply an algorithm.
    if route_applies_algorithm(&segs) {
        if let Some(input) = &pq.algorithm_params_unread {
            let body = serde_json::json!({"detail": [{
                "type": "value_error",
                "loc": ["query", "algorithm_params"],
                "msg": "Value error, invalid JSON content",
                "input": input,
            }]});
            return Ok(plain_resp(StatusCode::UNPROCESSABLE_ENTITY, Bytes::from(body.to_string()), "application/json"));
        }
        if let Some(msg) = pq.algorithm_error.as_deref() {
            return Ok(json_error_resp(StatusCode::BAD_REQUEST, msg));
        }
    }

    // ------------------------------------------------------------------------
    // MosaicJSON & Dynamic Spatial Catalog Router (`/mosaicjson/*`, `/mosaic/*`)
    // ------------------------------------------------------------------------
    if matches!(segs.first(), Some(&("mosaicjson" | "mosaic"))) {
        return Ok(Box::pin(mosaicjson::handle(req_ctx, method, &segs, pq, req)).await);
    }


    // ------------------------------------------------------------------------
    // Pre-registered fast path: GET /tiles/{dataset_or_scene}/{z}/{x}/{y}[@scale][.{ext}]
    // ------------------------------------------------------------------------
    if method == Method::GET && segs.first() == Some(&"tiles") && segs.len() == 5 {
        let ds = segs[1];
        let parsed = (
            parse_u8_like(segs[2]),
            parse_u32_like(segs[3]),
            parse_y_scale_ext(segs[4]),
        );
        let cache_key = format!("{path}?{raw_query}");
        let res = match parsed {
            (Some(z), Some(x), Some((y, sc, ext))) => {
                if z > 30 {
                    Err(EngineError::BadRequest(format!(
                        "invalid zoom level z={z} (expected 0..=30)"
                    )))
                } else {
                    let cached = engine
                        .tile_cache
                        .get_or_render_with_etag(cache_key, || async {
                            let cogs: Vec<Arc<cogzilla_io::OpenedCog>> =
                                if let Some(scene) = engine.get_scene(ds) {
                                    scene
                                } else if let Some(cog) = engine.store.get_registered(ds) {
                                    vec![cog]
                                } else {
                                    return Err(EngineError::NotFound(ds.to_string()));
                                };
                            let db = if cogs.len() > 1 {
                                cogs.len() as u16
                            } else {
                                cogs[0].index.full_res().samples_per_pixel
                            };
                            let st = widest_sample_type(&cogs);
                            let mut pq_tile = pq.clone();
                            let auto_etag = if pq_tile.has_percentile_rescale() {
                                let ext_eff = ext.or(pq_tile.format_param.as_deref()).unwrap_or("png");
                                let (fmt_probe, ct_probe) =
                                    parse_ext_format(ext_eff, pq_tile.webp_quality, pq_tile.jpeg_quality)?;
                                crate::stats::auto_rescale::resolve_cog_rescale(
                                    &engine,
                                    &mut pq_tile,
                                    &cogs,
                                    None,
                                    db,
                                    st,
                                    fmt_probe,
                                    ct_probe,
                                )
                                .await?
                            } else {
                                None
                            };
                            let pq = &pq_tile;
                            let (mut treq, ct) = build_tile_request(
                                Some(&engine),
                                TileCoord { z, x, y },
                                sc,
                                ext,
                                pq,
                                db,
                                st,
                                false,
                                Some(&cogs[0]),
                            )?;
                            if pq.unscale {
                                apply_unscale_cogs(&mut treq.bands, &cogs, None);
                            }
                            let needs_general_path = pq.nodata.is_some()
                                || pq.custom_colormap_json.is_some()
                                || pq.buffer > 0.0
                                || (!pq.return_mask
                                && matches!(treq.format, OutputFormat::Npy | OutputFormat::NpyF64))
                                || (pq.color_formula.is_some()
                                    && !matches!(
                                        treq.bands,
                                        BandRequest::Rgb { .. }
                                            | BandRequest::SarRgb { .. }
                                            | BandRequest::LuptonRgb { .. }
                                            | BandRequest::CustomExprRgb { .. }
                                            | BandRequest::Terrain { .. }
                                            | BandRequest::Pansharpen { .. }
                                    ))
                                || (treq.tile_size != 256 && treq.tile_size != 512)
                                || (matches!(
            treq.bands,
            BandRequest::CustomExprRgb { .. }
                | BandRequest::CustomExprMulti { .. }
                | BandRequest::MultiBand { .. }
                | BandRequest::Pansharpen { .. }
        ) && !matches!(treq.format, OutputFormat::RawF64 | OutputFormat::NpyF64))
                                || matches!(treq.bands, BandRequest::Speckle { .. })
                                || has_embedded_palette(pq, &cogs[0], &treq.bands)
                                || !crate::engine::cogs_share_base_grid(&cogs);
                            if needs_general_path {
                                let custom_lut = resolve_custom_lut(pq, &cogs[0], &treq.bands)?;
                                let cf = pq.parse_color_formula()?;
                                let out_dim = (treq.tile_size as f32 + 2.0 * pq.buffer).round() as u32;
                                let bbox_3857 = web_mercator_buffered_3857_bbox(
                                    z,
                                    x,
                                    y,
                                    pq.buffer,
                                    treq.tile_size,
                                );
                                let data = render_mercator_bbox(&engine.tiler,
                                    &cogs,
                                    bbox_3857,
                                    out_dim,
                                    out_dim,
                                    &treq.bands,
                                    treq.resample,
                                    treq.format,
                                    pq.nodata,
                                    custom_lut.as_ref(),
                                    cf.as_ref(),
                                    pq.return_mask,
                                    pq.unscale,
                                )
                                .await?;
                                let data = wrap_geotiff_fmt(
                                    data,
                                    ct,
                                    treq.format,
                                    out_dim,
                                    out_dim,
                                    bbox_3857,
                                    3857,
                                    pq.return_mask,
                                    pq.geotiff_write_options(),
                                );
                                Ok((data, ct, auto_etag))
                            } else if (pq.color_formula.is_some() || !pq.return_mask)
                                && !matches!(treq.format, OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64)
                            {
                                let cf = pq.parse_color_formula()?;
                                let orig_format = treq.format;
                                treq.format = OutputFormat::RawRgba;
                                let raw = engine.tiler.render_multi_cog_tile(&cogs, &treq).await?;
                                let dim = treq.tile_size as usize;
                                let data = if let Some(cf) = cf {
                                    let mut buf = raw.to_vec();
                                    cf.apply_buffer_in_place(&mut buf, 4);
                                    encode_rgba_output(dim, dim, &buf, orig_format, pq.return_mask)
                                } else {
                                    encode_rgba_output(dim, dim, &raw, orig_format, pq.return_mask)
                                };
                                let (min_x, min_y, max_x, max_y) = tile_bounds_3857(treq.tile);
                                let data = wrap_geotiff_fmt(
                                    data,
                                    ct,
                                    orig_format,
                                    treq.tile_size,
                                    treq.tile_size,
                                    [min_x, min_y, max_x, max_y],
                                    3857,
                                    pq.return_mask,
                                    pq.geotiff_write_options(),
                                );
                                Ok((data, ct, auto_etag))
                            } else {
                                let (min_x, min_y, max_x, max_y) = tile_bounds_3857(treq.tile);
                                let b = engine.tiler.render_multi_cog_tile(&cogs, &treq).await?;
                                let b = wrap_geotiff_fmt(
                                    b,
                                    ct,
                                    treq.format,
                                    treq.tile_size,
                                    treq.tile_size,
                                    [min_x, min_y, max_x, max_y],
                                    3857,
                                    pq.return_mask,
                                    pq.geotiff_write_options(),
                                );
                                Ok((b, ct, auto_etag))
                            }
                        })
                        .await;
                    let mut resp = to_http_response_cached(&engine, cached, if_none_match.as_deref());
                    attach_tile_geo_headers(&mut resp, "WebMercatorQuad", z, x, y, sc, &pq);
                    return Ok(resp);
                }
            }
            _ => Err(EngineError::BadRequest(
                "expected /tiles/{dataset}/{z}/{x}/{y}.{png|webp|f32}".to_string(),
            )),
        };
        return Ok(to_http_response(&engine, res, if_none_match.as_deref()));
    }

    // ------------------------------------------------------------------------
    // TiTiler ColorMaps Router: GET /colorMaps, GET /colorMaps/{colorMapId}
    // ------------------------------------------------------------------------
    if method == Method::GET && segs.first() == Some(&"colorMaps") {
        let res = match segs.as_slice() {
            ["colorMaps"] => Ok((
                Bytes::from(list_colormaps_json(&host).to_string()),
                "application/json",
            )),
            ["colorMaps", id] => {
                let negotiated_fmt: Option<&str> = pq.format_param.as_deref().or_else(|| {
                    req.headers()
                        .get(hyper::header::ACCEPT)
                        .and_then(|v| v.to_str().ok())
                        .and_then(html::negotiate_colormap_accept)
                });
                match negotiated_fmt {
                    None | Some("json") | Some("html") => {
                        get_colormap_json(id).map(|v| (Bytes::from(v.to_string()), "application/json"))
                    }
                    Some("npy") => get_colormap_image(
                        id,
                        OutputFormat::Npy,
                        pq.orientation_vertical,
                        pq.width,
                        pq.height,
                    )
                    .map(|b| (b, "application/x-binary")),
                    Some("png") => get_colormap_image(
                        id,
                        OutputFormat::Png,
                        pq.orientation_vertical,
                        pq.width,
                        pq.height,
                    )
                    .map(|b| (b, "image/png")),
                    Some("jpg" | "jpeg") => get_colormap_image(
                        id,
                        OutputFormat::Jpeg { quality: pq.jpeg_quality },
                        pq.orientation_vertical,
                        pq.width,
                        pq.height,
                    )
                    .map(|b| (b, "image/jpeg")),
                    Some("webp") => get_colormap_image(
                        id,
                        OutputFormat::Webp { quality: pq.webp_quality },
                        pq.orientation_vertical,
                        pq.width,
                        pq.height,
                    )
                    .map(|b| (b, "image/webp")),
                    Some(other) => Err(EngineError::BadRequest(format!(
                        "unsupported colormap format '{other}' (use json, html, npy, png, jpg, or webp)"
                    ))),
                }
            }
            _ => Err(EngineError::NotFound(path.clone())),
        };
        return Ok(to_http_response(&engine, res, if_none_match.as_deref()));
    }

    // ------------------------------------------------------------------------
    // TiTiler OGC TileMatrixSets Router: /tileMatrixSets, /tileMatrixSets/{id}
    // ------------------------------------------------------------------------
    if method == Method::GET && segs.first() == Some(&"tileMatrixSets") {
        let res = match segs.as_slice() {
            ["tileMatrixSets"] => Ok((
                Bytes::from(list_tms_json(&host).to_string()),
                "application/json",
            )),
            ["tileMatrixSets", id] => {
                get_tms_json(id).map(|v| (Bytes::from(v.to_string()), "application/json"))
            }
            _ => Err(EngineError::NotFound(path.clone())),
        };
        return Ok(to_http_response(&engine, res, if_none_match.as_deref()));
    }

    // ------------------------------------------------------------------------
    // TiTiler AlgorithmFactory Router: /algorithms, /algorithms/{algorithmId}
    // ------------------------------------------------------------------------
    if method == Method::GET && segs.first() == Some(&"algorithms") {
        let res = match segs.as_slice() {
            ["algorithms"] => Ok((
                Bytes::from(list_algorithms_json(&host).to_string()),
                "application/json",
            )),
            ["algorithms", id] => get_algorithm_json(id)
                .map_err(EngineError::from)
                .map(|v| (Bytes::from(v.to_string()), "application/json")),
            _ => Err(EngineError::NotFound(path.clone())),
        };
        return Ok(to_http_response(&engine, res, if_none_match.as_deref()));
    }

    // ------------------------------------------------------------------------
    // Full TiTiler STAC Item Router: /stac/* (MultiBaseTilerFactory compatible!)
    // ------------------------------------------------------------------------
    if segs.first() == Some(&"stac") {
        let sub = &segs[1..];
        let stac_ctx = stac::StacContext {
            prefix: &stac_prefix,
            pgstac_item,
            #[cfg(feature = "pgstac")]
            pgstac_item_extent,
        };
        return Ok(Box::pin(stac::handle(req_ctx, method, sub, pq, stac_ctx, req)).await);
    }

    // ------------------------------------------------------------------------
    // Zarr API: /zarr/* (metadata, introspection, raster, and POST zonal routes)
    // ------------------------------------------------------------------------
    if let query::FamilyParams::Zarr(zp) = req_family {
        let sub = &segs[1..];
        return Ok(Box::pin(zarr::handle(req_ctx, method, sub, pq, *zp, req)).await);
    }

    // ------------------------------------------------------------------------
    // PMTiles API: /pmtiles/* (Raster & Terrain PMTiles v3)
    // ------------------------------------------------------------------------
    if let query::FamilyParams::PmTiles(pp) = req_family {
        let sub = &segs[1..];
        return Ok(Box::pin(pmtiles::handle(req_ctx, method, sub, pq, pp, req)).await);
    }

    // ------------------------------------------------------------------------
    // Full TiTiler Drop-In API: /cog/* (all 19 TiTiler TilerFactory routes!)
    // ------------------------------------------------------------------------
    if segs.first() == Some(&"cog") {
        let sub = &segs[1..];
        return Ok(Box::pin(cog::handle(req_ctx, method, sub, pq, req)).await);
    }

    // 405 Method Not Allowed when a known route is requested with an unsupported HTTP verb
    if matches!(
        path.as_str(),
        "/" | "/index.html"
            | "/healthz"
            | "/readyz"
            | "/metrics"
            | "/conformance"
            | "/conformance/"
            | "/openapi.json"
            | "/api"
            | "/docs"
            | "/api.html"
    ) || matches!(
        segs.first().copied(),
        Some("algorithms" | "colorMaps" | "tileMatrixSets" | "mosaicjson" | "mosaic")
    ) {
        let norm = normalize_mosaic_segs(segs.as_slice());
        let allow = if matches!(norm.as_ref(), ["mosaic", "register"] | ["mosaicjson" | "mosaic", "validate" | "feature" | "points" | "profile", ..]) {
            "POST"
        } else if matches!(norm.as_ref(), ["mosaicjson" | "mosaic", "statistics"]) {
            "GET, POST, HEAD"
        } else {
            "GET, HEAD"
        };
        return Ok(method_not_allowed_resp(allow));
    }

    Ok(json_error_resp(StatusCode::NOT_FOUND, &path))
}

