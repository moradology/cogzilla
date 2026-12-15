use crate::engine::TileEngine;
use crate::http::array_resolve::array_asked;
use crate::http::ogc::method_not_allowed_resp;
use crate::http::parsing::{
    normalize_mosaic_segs, parse_tile_path, route_applies_algorithm,
    route_supports_pixel_selection, validate_query,
};
#[cfg(feature = "pgstac")]
use crate::http::pgstac;
use crate::http::query::ParsedQuery;
#[cfg(feature = "pgstac")]
use crate::http::query::QueryErrorKind;
#[cfg(feature = "pgstac")]
use crate::http::request_helpers::read_limited_body;
use crate::http::request_helpers::{CogSource, plain_resp};
#[cfg(feature = "pgstac")]
use crate::http::responses::pgstac_cacheable;
use crate::http::responses::{
    fastapi_detail_resp, json_error_resp, to_http_response, to_http_response_tagged,
};
use crate::http::{
    RequestCtx, Resp, build_git_sha, cog, html, metrics, mosaicjson, pmtiles, query, stac, zarr,
};
use crate::stac::{
    StacItem, get_colormap_image, get_colormap_json, get_tms_json, list_colormaps_json,
    list_tms_json,
};
use crate::stats::{get_algorithm_json, list_algorithms_json};
use bytes::Bytes;
use cogzilla_tiler::OutputFormat;
#[cfg(feature = "pgstac")]
use cogzilla_tiler::Selection;
use cogzilla_tiler::TilerError;
use hyper::header::{CACHE_CONTROL, HeaderValue, IF_NONE_MATCH};
use hyper::{Method, Request, StatusCode};
use std::convert::Infallible;
use std::sync::Arc;

fn extract_host_and_prefix(
    engine: &TileEngine,
    uri: &hyper::Uri,
    headers: &hyper::HeaderMap,
    extensions: &hyper::http::Extensions,
) -> (String, String) {
    let trust_proxy_headers = engine.trust_proxy_headers();
    if let Some(base) = engine
        .public_url()
        .and_then(crate::config::split_public_url)
    {
        return base;
    }
    let hdr = |name: &str| headers.get(name).and_then(|v| v.to_str().ok());
    let is_http = |s: &&str| s.eq_ignore_ascii_case("https") || s.eq_ignore_ascii_case("http");
    let proto = if trust_proxy_headers {
        hdr("x-forwarded-proto")
            .and_then(|s| s.split(',').next())
            .map(str::trim)
            .filter(is_http)
            .or_else(|| uri.scheme_str().filter(is_http))
    } else {
        uri.scheme_str().filter(is_http)
    }
    .map(|s| {
        if s.eq_ignore_ascii_case("https") {
            "https"
        } else {
            "http"
        }
    })
    .unwrap_or("http");
    let valid_host = |s: &&str| {
        !s.is_empty() && !s.contains('@') && s.parse::<hyper::http::uri::Authority>().is_ok()
    };
    let host_raw = if trust_proxy_headers {
        hdr("x-forwarded-host")
            .and_then(|s| s.split(',').next())
            .map(str::trim)
            .filter(valid_host)
            .or_else(|| hdr("host").map(str::trim).filter(valid_host))
    } else {
        hdr("host").map(str::trim).filter(valid_host)
    }
    .or_else(|| uri.authority().map(|a| a.as_str()))
    .unwrap_or("127.0.0.1:8080");
    let forwarded_prefix = match extensions.get::<super::TrustedPathPrefix>() {
        Some(prefix) => Some(prefix.0.as_str()),
        None if trust_proxy_headers => hdr("x-forwarded-prefix"),
        None => None,
    }
    .map(|s| s.trim().trim_end_matches('/'))
    .filter(|s| {
        !s.is_empty()
            && s.starts_with('/')
            && !s.contains("//")
            && !s.contains("..")
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~'))
    })
    .map(str::to_string)
    .unwrap_or_default();
    (
        format!("{proto}://{host_raw}{forwarded_prefix}"),
        forwarded_prefix,
    )
}

/// Append host/proxy-header `Vary` tokens on responses whose links depend on request headers.
///
/// When `public_url` is configured, URLs are fixed and independent of request headers, so no
/// host-based `Vary` tokens are added.
fn append_host_vary(headers: &mut hyper::HeaderMap, engine: &TileEngine) {
    if engine.public_url().is_some() {
        return;
    }
    if engine.trust_proxy_headers() {
        super::finalize::append_vary_tokens(
            headers,
            &[
                "Host",
                "X-Forwarded-Host",
                "X-Forwarded-Proto",
                "X-Forwarded-Prefix",
            ],
        );
    } else {
        super::finalize::append_vary_tokens(headers, &["Host"]);
    }
}

/// Whether a route may read `host` or `forwarded_prefix` (e.g. TileJSON, WMTS, OGC tilesets,
/// HTML viewers, landing/collection links). Hot raster/vector/data routes return `false` so
/// `extract_host_and_prefix` is skipped completely on the hot path.
fn route_needs_host_and_prefix(segs: &[&str]) -> bool {
    let norm = normalize_mosaic_segs(segs);
    match norm.as_ref() {
        [
            "cog" | "stac" | "mosaicjson" | "mosaic" | "zarr" | "pmtiles",
            "tiles",
            _,
            _,
            ..,
        ] => false,
        [
            "cog" | "stac" | "mosaicjson" | "mosaic" | "zarr" | "pmtiles",
            "bbox" | "point" | "points" | "profile" | "statistics" | "asset_statistics"
            | "contours" | "info" | "info.geojson" | "bounds" | "validate" | "metadata" | "assets"
            | "map" | "stac" | "variables",
            ..,
        ] => false,
        ["cog" | "stac" | "mosaicjson" | "mosaic" | "zarr", first, ..]
            if *first == "preview"
                || first.starts_with("viewshed")
                || first.starts_with("preview.")
                || *first == "feature"
                || first.starts_with("feature.") =>
        {
            false
        }
        ["tiles", _, _, _, _] => false,
        [
            "colorMaps" | "colorMaps2d" | "tileMatrixSets" | "algorithms",
            _,
            ..,
        ] => false,
        _ => true,
    }
}

fn no_store_text(status: StatusCode, body: &'static [u8]) -> Resp {
    let mut resp = plain_resp(status, Bytes::from_static(body), "text/plain");
    resp.headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

/// Constant-time byte slice equality to prevent timing side-channels when validating
/// `COGZILLA_ADMIN_TOKEN`.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = (a.len() ^ b.len()) as u64;
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let ab = a.get(i).copied().unwrap_or(0);
        let bb = b.get(i).copied().unwrap_or(0);
        diff |= u64::from(ab ^ bb);
    }
    std::hint::black_box(diff) == 0
}

/// Authorize mutating admin/control-plane routes (`POST /admin/clear-cache`,
/// `POST /mosaic/register`, `DELETE /mosaic/{name}`) against an optional configured
/// `COGZILLA_ADMIN_TOKEN`.
///
/// Security model:
/// - When `expected_token` is `Some(token)` (non-empty), callers must supply either
///   `Authorization: Bearer <token>` or `X-Admin-Token: <token>`, compared in constant time.
/// - When `expected_token` is `None` (unset), the endpoint remains open for local development
///   and differential oracle testing (`W103`).
fn is_admin_authorized(headers: &hyper::HeaderMap, expected_token: Option<&str>) -> bool {
    let Some(expected) = expected_token.filter(|t| !t.is_empty()) else {
        return true;
    };
    if let Some(auth) = headers
        .get(hyper::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        let trimmed = auth.trim();
        if trimmed.len() >= 7
            && trimmed[..7].eq_ignore_ascii_case("bearer ")
            && constant_time_eq(trimmed[7..].trim().as_bytes(), expected.as_bytes())
        {
            return true;
        }
    }
    if let Some(tok) = headers.get("x-admin-token").and_then(|v| v.to_str().ok())
        && constant_time_eq(tok.trim().as_bytes(), expected.as_bytes())
    {
        return true;
    }
    false
}

/// Return a `401 Unauthorized` response (with `WWW-Authenticate: Bearer` and
/// `Cache-Control: no-store`) when `expected_token` is configured and the request headers do not
/// carry a valid bearer or `X-Admin-Token` secret; otherwise return `None`.
pub(super) fn check_admin_auth(
    headers: &hyper::HeaderMap,
    expected_token: Option<&str>,
) -> Option<Resp> {
    if is_admin_authorized(headers, expected_token) {
        return None;
    }
    let mut resp = json_error_resp(StatusCode::UNAUTHORIZED, "unauthorized");
    resp.headers_mut().insert(
        hyper::header::WWW_AUTHENTICATE,
        HeaderValue::from_static("Bearer"),
    );
    resp.headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    Some(resp)
}

fn admin_clear_cache_response(
    engine: &TileEngine,
    headers: &hyper::HeaderMap,
    expected_token: Option<&str>,
) -> Resp {
    if let Some(resp) = check_admin_auth(headers, expected_token) {
        return resp;
    }
    engine.clear_caches();
    plain_resp(StatusCode::OK, Bytes::from_static(b"cleared"), "text/plain")
}

fn js_str_literal(s: &str) -> String {
    serde_json::to_string(s)
        .unwrap_or_else(|_| "\"\"".to_string())
        .replace("</", "<\\/")
}

const CONFORMANCE_JSON: &str = concat!(
    r#"{"conformsTo":["#,
    r#""http://www.opengis.net/spec/ogcapi-common-1/1.0/conf/core","#,
    r#""http://www.opengis.net/spec/ogcapi-common-1/1.0/conf/landing-page","#,
    r#""http://www.opengis.net/spec/ogcapi-common-1/1.0/conf/oas30","#,
    r#""http://www.opengis.net/spec/ogcapi-common-1/1.0/conf/json","#,
    r#""http://www.opengis.net/spec/ogcapi-common-1/1.0/conf/html","#,
    r#""http://www.opengis.net/spec/ogcapi-tiles-1/1.0/conf/core","#,
    r#""http://www.opengis.net/spec/ogcapi-tiles-1/1.0/conf/tileset","#,
    r#""http://www.opengis.net/spec/ogcapi-tiles-1/1.0/conf/tilesets-list","#,
    r#""http://www.opengis.net/spec/ogcapi-tiles-1/1.0/conf/dataset-tilesets","#,
    r#""http://www.opengis.net/spec/ogcapi-tiles-1/1.0/conf/geodata-tilesets","#,
    r#""http://www.opengis.net/spec/ogcapi-tiles-1/1.0/conf/png","#,
    r#""http://www.opengis.net/spec/ogcapi-tiles-1/1.0/conf/jpeg","#,
    r#""http://www.opengis.net/spec/ogcapi-tiles-1/1.0/conf/tiff","#,
    r#""http://www.opengis.net/spec/ogcapi-maps-1/1.0/conf/core","#,
    r#""http://www.opengis.net/spec/ogcapi-maps-1/1.0/conf/crs","#,
    r#""http://www.opengis.net/spec/ogcapi-maps-1/1.0/conf/scaling","#,
    r#""http://www.opengis.net/spec/ogcapi-maps-1/1.0/conf/spatial-subsetting","#,
    r#""http://www.opengis.net/spec/ogcapi-maps-1/1.0/conf/png","#,
    r#""http://www.opengis.net/spec/ogcapi-maps-1/1.0/conf/jpeg","#,
    r#""http://www.opengis.net/spec/ogcapi-maps-1/1.0/conf/tiff","#,
    r#""http://www.opengis.net/spec/ogcapi-coverages-1/1.0/conf/subsetting","#,
    r#""http://www.opengis.net/spec/ogcapi-coverages-1/1.0/conf/geotiff","#,
    r#""http://www.opengis.net/spec/ogcapi-coverages-1/1.0/conf/png","#,
    r#""http://www.opengis.net/spec/tms/2.0/conf/tilematrixset","#,
    r#""http://www.opengis.net/spec/tms/2.0/conf/json-tilematrixset","#,
    r#""http://www.opengis.net/spec/tms/2.0/conf/tilematrixsetlimits"]}"#
);

fn render_landing_response(
    path: &str,
    raw_query: &str,
    host: &str,
    forwarded_prefix: &str,
    accept: Option<&str>,
    disable_html_ui: bool,
) -> Resp {
    let wants_json = raw_query.split('&').any(|kv| kv == "f=json")
        || (path == "/"
            && accept.is_some_and(|a| a.contains("application/json") && !a.contains("text/html")));
    if !wants_json && disable_html_ui {
        return html::html_ui_disabled_resp();
    }
    let mut resp = if wants_json {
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
        plain_resp(
            StatusCode::OK,
            Bytes::from(landing.to_string()),
            "application/json",
        )
    } else {
        let html = include_str!("../landing.html")
            .replace(
                "/* TERRAIN_LAYER_MODULE */",
                include_str!("../terrain-layer.mjs"),
            )
            .replace("{{VERSION}}", env!("CARGO_PKG_VERSION"))
            .replace("{{BASE_PATH}}", forwarded_prefix)
            .replace("{{BASE_PATH_JS}}", &js_str_literal(forwarded_prefix))
            .replace(
                "{{GIT_SHA_JS}}",
                &js_str_literal(&build_git_sha().unwrap_or_default()),
            );
        plain_resp(
            StatusCode::OK,
            Bytes::from(html),
            "text/html; charset=utf-8",
        )
    };
    if wants_json || path == "/" {
        super::finalize::append_vary_accept(resp.headers_mut());
    }
    resp
}

async fn handle_registered_tile(
    engine: &Arc<TileEngine>,
    path: &str,
    raw_query: &str,
    segs: &[&str],
    pq: &ParsedQuery,
    if_none_match: Option<&str>,
) -> Resp {
    let ds = segs[1];
    let parsed_xyz = parse_tile_path(segs[2], segs[3], segs[4]);
    let Some((z, ..)) = parsed_xyz else {
        return to_http_response(
            engine,
            Err(TilerError::BadRequest(
                "expected /tiles/{dataset}/{z}/{x}/{y}.{png|webp|f32}".into(),
            )),
            if_none_match,
        );
    };
    if z > 30 {
        return to_http_response(
            engine,
            Err(TilerError::BadRequest(format!(
                "invalid zoom level z={z} (expected 0..=30)"
            ))),
            if_none_match,
        );
    }
    if engine.tile_cache.max_bytes() > 0
        && let Some(dem_url) = pq.dem_url.as_deref()
        && let Err(e) =
            crate::http::request_helpers::ensure_sources_fresh_for_cache(engine, &[], Some(dem_url))
                .await
    {
        return to_http_response(engine, Err(TilerError::Io(e)), if_none_match);
    }
    let cogs: Vec<Arc<cogzilla_tiler::OpenedCog>> = match engine.get_scene_fresh(ds) {
        Ok(Some(scene)) => scene,
        Ok(None) => match engine.store.get_registered_fresh(ds) {
            Ok(Some(cog)) => vec![cog],
            Ok(None) => {
                if let Some(custom) = engine.custom_dataset(ds) {
                    let parsed = super::parsing::parse_tile_path(segs[2], segs[3], segs[4]);
                    return super::custom_dataset::handle_registered_dataset_tile_cached(
                        engine,
                        &custom,
                        "WebMercatorQuad",
                        parsed,
                        pq,
                        path,
                        raw_query,
                        if_none_match,
                    )
                    .await;
                }
                return to_http_response(
                    engine,
                    Err(TilerError::NotFound(ds.to_string())),
                    if_none_match,
                );
            }
            Err(e) => {
                engine.sync_tile_cache_epoch();
                return to_http_response(engine, Err(TilerError::Io(e)), if_none_match);
            }
        },
        Err(e) => {
            engine.sync_tile_cache_epoch();
            return to_http_response(engine, Err(e), if_none_match);
        }
    };
    engine.sync_tile_cache_epoch();
    let req = cog::CogTileReq {
        tms: "WebMercatorQuad",
        parsed_xyz,
        path,
        raw_query,
        if_none_match,
    };
    cog::handle_cog_tile(
        engine,
        pq,
        &req,
        array_asked(pq, segs.last()),
        CogSource::Registered(&cogs),
    )
    .await
}

async fn handle_control_plane(
    engine: &TileEngine,
    method: &Method,
    uri: &hyper::Uri,
    headers: &hyper::HeaderMap,
    extensions: &hyper::http::Extensions,
    raw_query: &str,
) -> Option<Resp> {
    let path = uri.path();
    if *method == Method::OPTIONS {
        return Some(super::finalize::preflight_response());
    }

    if *method == Method::GET {
        if engine.disable_html_ui()
            && (html::is_dedicated_html_ui_path(path)
                || (html::offers_html(path)
                    && html::explicit_format(raw_query).as_deref() == Some("html")))
        {
            return Some(html::html_ui_disabled_resp());
        }
        match path {
            "/healthz" => {
                return Some(plain_resp(
                    StatusCode::OK,
                    Bytes::from_static(b"ok"),
                    "text/plain",
                ));
            }
            "/readyz" => {
                #[cfg(feature = "pgstac")]
                if let Some(pg) = engine.pgstac() {
                    match tokio::time::timeout(std::time::Duration::from_secs(3), pg.version())
                        .await
                    {
                        Ok(Ok(_)) => {}
                        Ok(Err(e)) => {
                            tracing::warn!(error = %e, "readiness check failed: pgSTAC unreachable");
                            return Some(no_store_text(
                                StatusCode::SERVICE_UNAVAILABLE,
                                b"not ready: pgSTAC unreachable",
                            ));
                        }
                        Err(_) => {
                            tracing::warn!("readiness check failed: pgSTAC timed out");
                            return Some(no_store_text(
                                StatusCode::SERVICE_UNAVAILABLE,
                                b"not ready: pgSTAC timed out",
                            ));
                        }
                    }
                }
                return Some(no_store_text(StatusCode::OK, b"ok"));
            }
            "/conformance" | "/conformance/" => {
                return Some(plain_resp(
                    StatusCode::OK,
                    Bytes::from_static(CONFORMANCE_JSON.as_bytes()),
                    "application/json",
                ));
            }
            "/" | "/index.html" => {
                if path == "/index.html" && engine.disable_html_ui() {
                    return Some(html::html_ui_disabled_resp());
                }
                let (host, forwarded_prefix) =
                    extract_host_and_prefix(engine, uri, headers, extensions);
                let accept = crate::http::accept::joined_accept(headers);
                let mut resp = render_landing_response(
                    path,
                    raw_query,
                    &host,
                    &forwarded_prefix,
                    accept.as_deref(),
                    engine.disable_html_ui(),
                );
                append_host_vary(resp.headers_mut(), engine);
                return Some(resp);
            }
            "/openapi.json" | "/api" => {
                let ct = if path == "/api" {
                    "application/vnd.oai.openapi+json;version=3.1"
                } else {
                    "application/json"
                };
                #[cfg(not(feature = "pgstac"))]
                let body = crate::openapi::openapi_json_bytes();
                #[cfg(feature = "pgstac")]
                let body = {
                    // Both parts are static. Build the served document once so
                    // serialization cannot block other streams on the executor.
                    static SPEC: std::sync::OnceLock<Bytes> = std::sync::OnceLock::new();
                    SPEC.get_or_init(|| {
                        let mut spec = crate::openapi::build_openapi_spec();
                        if let (Some(paths), serde_json::Value::Object(extra)) =
                            (spec["paths"].as_object_mut(), pgstac::openapi_paths())
                        {
                            paths.extend(extra);
                        }
                        Bytes::from(spec.to_string())
                    })
                    .clone()
                };
                return Some(plain_resp(StatusCode::OK, body, ct));
            }
            "/docs" | "/api.html" => {
                if engine.disable_html_ui() {
                    return Some(html::html_ui_disabled_resp());
                }
                let (_, forwarded_prefix) =
                    extract_host_and_prefix(engine, uri, headers, extensions);
                let spec_url_js = js_str_literal(&format!("{forwarded_prefix}/openapi.json"));
                let html = format!(
                    "<!DOCTYPE html>\n<html><head><title>cogzilla API Docs</title>\n\
                     <link rel=\"stylesheet\" href=\"https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui.css\" integrity=\"sha384-z/AtSaOHGn5MJ5auAHXUypohywlIWLBZo1jeGmhdpVIbCnFhxAH92cwdV41oyINc\" crossorigin=\"anonymous\"/>\n\
                     </head><body><div id=\"swagger-ui\"></div>\n\
                     <script src=\"https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui-bundle.js\" integrity=\"sha384-fUpRgC19yPykTqzdrUbdAg8NTiu16NEKf9U12J+IJWCg8/1mEI8f2+PEIz60Wyd+\" crossorigin=\"anonymous\"></script>\n\
                     <script>SwaggerUIBundle({{url:{spec_url_js},dom_id:'#swagger-ui'}});</script>\n\
                     </body></html>"
                );
                let mut resp = plain_resp(
                    StatusCode::OK,
                    Bytes::from(html),
                    "text/html; charset=utf-8",
                );
                html::apply_security_headers(resp.headers_mut(), html::SWAGGER_UI_CSP);
                append_host_vary(resp.headers_mut(), engine);
                return Some(resp);
            }
            "/stats" => {
                return Some(plain_resp(
                    StatusCode::OK,
                    Bytes::from(metrics::render_stats_json(engine)),
                    "application/json",
                ));
            }
            "/metrics" => {
                return Some(plain_resp(
                    StatusCode::OK,
                    Bytes::from(metrics::render_prometheus_metrics(engine)),
                    "text/plain; version=0.0.4; charset=utf-8",
                ));
            }
            _ => {}
        }
    }

    if *method == Method::POST && path == "/admin/clear-cache" {
        return Some(admin_clear_cache_response(
            engine,
            headers,
            engine.admin_token(),
        ));
    }

    None
}

fn handle_catalog_route<B>(
    req_ctx: RequestCtx<'_>,
    segs: &[&str],
    pq: &ParsedQuery,
    req: &Request<B>,
) -> Resp {
    let res = match segs {
        ["colorMaps"] => {
            let mut doc = list_colormaps_json(req_ctx.host);
            let custom_names = req_ctx.engine.custom_colormap_names();
            if !custom_names.is_empty()
                && let Some(arr) = doc
                    .get_mut("colormaps")
                    .and_then(serde_json::Value::as_array_mut)
            {
                let origin = crate::api::normalize_http_origin(req_ctx.host);
                for name in custom_names {
                    let already = arr
                        .iter()
                        .any(|e| e.get("id").and_then(|v| v.as_str()) == Some(name.as_str()));
                    if !already {
                        arr.push(serde_json::json!({
                            "id": name,
                            "links": [{
                                "href": format!("{origin}/colorMaps/{name}"),
                                "rel": "item",
                                "type": "application/json",
                                "title": format!("Definition of {name} ColorMap"),
                            }],
                        }));
                    }
                }
            }
            Ok((Bytes::from(doc.to_string()), "application/json"))
        }
        ["colorMaps", id] => {
            let fmt = pq.format_param.as_deref().or_else(|| {
                crate::http::accept::joined_accept(req.headers())
                    .as_deref()
                    .and_then(html::negotiate_colormap_accept)
            });
            match fmt {
                None | Some("json" | "html") => {
                    match get_colormap_json(id) {
                        Ok(v) => Ok((Bytes::from(v.to_string()), "application/json")),
                        Err(_) if req_ctx.engine.custom_colormap(id).is_some() => {
                            let Some(cmap) = req_ctx.engine.custom_colormap(id) else {
                                unreachable!()
                            };
                            let lut = cmap.to_rgba_lut();
                            let mut map = serde_json::Map::with_capacity(256);
                            for (i, [r, g, b, a]) in lut.iter().enumerate() {
                                map.insert(i.to_string(), serde_json::json!([r, g, b, a]));
                            }
                            Ok((Bytes::from(serde_json::Value::Object(map).to_string()), "application/json"))
                        }
                        Err(e) => Err(e),
                    }
                }
                Some(f) => match f {
                    "npy" => Ok((OutputFormat::Npy, crate::api::representation::NPY.media_type)),
                    "png" => Ok((OutputFormat::Png, "image/png")),
                    "jpg" | "jpeg" => Ok((OutputFormat::Jpeg { quality: pq.jpeg_quality }, "image/jpeg")),
                    "webp" => Ok((
                        OutputFormat::Webp {
                            quality: if pq.quality_lossless { None } else { pq.webp_quality },
                        },
                        "image/webp",
                    )),
                    #[cfg(feature = "avif-encode")]
                    "avif" => Ok((
                        OutputFormat::Avif {
                            quality: 65,
                            speed: 8,
                        },
                        "image/avif",
                    )),
                    "jxl" if cogzilla_tiler::JXL_ENCODE_ENABLED => {
                        let eff_q = if pq.quality_lossless { None } else { pq.jxl_quality };
                        Ok((
                            OutputFormat::jxl(eff_q, pq.quality_lossless || eff_q.is_none()),
                            "image/jxl",
                        ))
                    }
                    other => Err(TilerError::BadRequest(format!(
                        "unsupported colormap format '{other}' (use json, html, npy, png, jpg, webp, avif, or jxl)"
                    ))),
                }
                .and_then(|(of, ct)| {
                    match get_colormap_image(id, of, pq.orientation_vertical, pq.width, pq.height) {
                        Ok(b) => Ok((b, ct)),
                        Err(_) if req_ctx.engine.custom_colormap(id).is_some() => {
                            let Some(cmap) = req_ctx.engine.custom_colormap(id) else {
                                unreachable!()
                            };
                            let lut = cmap.to_rgba_lut();
                            let (def_w, def_h) = if pq.orientation_vertical { (16, 256) } else { (256, 16) };
                            let (w, h) = (
                                pq.width.unwrap_or(def_w).clamp(1, 4096) as usize,
                                pq.height.unwrap_or(def_h).clamp(1, 4096) as usize,
                            );
                            let mut rgba = vec![0u8; w * h * 4];
                            for y in 0..h {
                                for x in 0..w {
                                    let idx = if pq.orientation_vertical {
                                        ((h - 1 - y) * 255) / h.max(1).saturating_sub(1).max(1)
                                    } else {
                                        (x * 255) / w.max(1).saturating_sub(1).max(1)
                                    };
                                    let off = (y * w + x) * 4;
                                    rgba[off..off + 4].copy_from_slice(&lut[idx.min(255)]);
                                }
                            }
                            Ok((cogzilla_tiler::encode_rgba_output(w, h, &rgba, of, true), ct))
                        }
                        Err(e) => Err(e),
                    }
                }),
            }
        }
        ["colorMaps2d"] => Ok((
            Bytes::from(crate::api::list_colormaps_2d_json(req_ctx.host).to_string()),
            "application/json",
        )),
        ["colorMaps2d", id] => id
            .strip_suffix(".png")
            .unwrap_or(id)
            .parse::<cogzilla_tiler::Colormap2dName>()
            .map_err(|e| TilerError::NotFound(e.to_string()))
            .and_then(|name| {
                cogzilla_tiler::render_legend_png(name.lut(), pq.width.unwrap_or(256))
                    .map_err(TilerError::BadRequest)
            })
            .map(|png| (png, "image/png")),
        ["tileMatrixSets"] => Ok((
            Bytes::from(list_tms_json(req_ctx.host).to_string()),
            "application/json",
        )),
        ["tileMatrixSets", id] => {
            get_tms_json(id).map(|v| (Bytes::from(v.to_string()), "application/json"))
        }
        ["algorithms"] => {
            let mut doc = list_algorithms_json(req_ctx.host);
            let custom_names = req_ctx.engine.custom_algorithm_names();
            if !custom_names.is_empty()
                && let Some(arr) = doc
                    .get_mut("algorithms")
                    .and_then(serde_json::Value::as_array_mut)
            {
                let origin = crate::api::normalize_http_origin(req_ctx.host);
                for name in custom_names {
                    let already = arr
                        .iter()
                        .any(|e| e.get("id").and_then(|v| v.as_str()) == Some(name.as_str()));
                    if !already {
                        let title = req_ctx
                            .engine
                            .custom_algorithm(&name)
                            .and_then(|a| a.description().map(str::to_string))
                            .unwrap_or_else(|| name.clone());
                        arr.push(serde_json::json!({
                            "id": name,
                            "title": title,
                            "links": [{
                                "href": format!("{origin}/algorithms/{name}"),
                                "rel": "self",
                                "type": "application/json",
                            }],
                        }));
                    }
                }
            }
            Ok((Bytes::from(doc.to_string()), "application/json"))
        }
        ["algorithms", id] => match get_algorithm_json(id) {
            Ok(v) => Ok((Bytes::from(v.to_string()), "application/json")),
            Err(_) if req_ctx.engine.custom_algorithm(id).is_some() => {
                let Some(alg) = req_ctx.engine.custom_algorithm(id) else {
                    unreachable!()
                };
                let doc = serde_json::json!({
                    "id": alg.name(),
                    "title": alg.description().unwrap_or_else(|| alg.name()),
                    "inputs": { "nbands": alg.input_nbands() },
                    "outputs": { "nbands": alg.output_nbands(), "dtype": "float32" },
                    "parameters": {},
                });
                Ok((Bytes::from(doc.to_string()), "application/json"))
            }
            Err(e) => Err(e),
        },
        _ => Err(TilerError::NotFound(req_ctx.path.to_string())),
    };
    let mut resp = to_http_response_tagged(res, req_ctx.if_none_match);
    if matches!(segs, ["colorMaps", _])
        && pq.format_param.is_none()
        && (resp.status().is_success() || resp.status() == StatusCode::NOT_MODIFIED)
    {
        super::finalize::append_vary_accept(resp.headers_mut());
    }
    resp
}

#[cfg(feature = "pgstac")]
enum PgStacItemOutcome<B> {
    Done(Resp),
    Continue(Request<B>),
    RewriteToStac {
        req: Request<B>,
        item: Arc<StacItem>,
        extent: Option<pgstac::ItemExtent>,
        stac_prefix: String,
        item_preview: Option<String>,
    },
}

#[cfg(feature = "pgstac")]
async fn resolve_pgstac_item_route<B>(
    req_ctx: RequestCtx<'_>,
    method: &Method,
    segs: &[&str],
    pq: &mut ParsedQuery,
    req: Request<B>,
) -> PgStacItemOutcome<B>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let ["collections", c, "items", i, rest @ ..] = segs else {
        return PgStacItemOutcome::Continue(req);
    };
    if rest.is_empty() {
        return PgStacItemOutcome::Continue(req);
    }

    let ctx = pgstac::Ctx::from_request(req_ctx);
    if *method == Method::POST && rest == ["statistics"] {
        let body = match read_limited_body(req.into_body()).await {
            Ok(body) => body,
            Err(e) => return PgStacItemOutcome::Done(pgstac::engine_error(&e)),
        };
        let resp =
            match Box::pin(pgstac::item_route(&ctx, method, c, i, rest, pq, Some(body))).await {
                pgstac::ItemRoute::Done(resp) => resp,
                pgstac::ItemRoute::Stac(..) => pgstac::bad_request(
                    "an item's statistics of a posted feature are worked out from the item alone"
                        .into(),
                ),
            };
        return PgStacItemOutcome::Done(resp);
    }

    match Box::pin(pgstac::item_route(&ctx, method, c, i, rest, pq, None)).await {
        pgstac::ItemRoute::Done(resp) => PgStacItemOutcome::Done(pgstac_cacheable(resp, method)),
        pgstac::ItemRoute::Stac(item, extent) => {
            pq.keys
                .retain(|k| k != "pixel_selection" && !pgstac::item_passes_over(method, rest, k));
            pq.errors.retain(|e| {
                e.kind != QueryErrorKind::UnsupportedPixelSelection
                    && !pgstac::item_passes_over_error(method, rest, e)
            });
            if pgstac::item_passes_over(method, rest, "algorithm") {
                (pq.algorithm, pq.algorithm_error, pq.algorithm_params_unread) = (None, None, None);
            }
            pq.pixel_selection = Selection::First;
            match pgstac::item_asset_options(rest, req_ctx.query_pairs) {
                Err(resp) => return PgStacItemOutcome::Done(resp),
                Ok(Some((per_asset, own))) => {
                    pq.bidx = own;
                    pq.asset_bidx = per_asset;
                    pq.forget_asset_entries();
                }
                Ok(None) => {}
            }
            let has_asset_math = pgstac::asset_math_asked(req_ctx.query_pairs);
            if (pgstac::item_preview_route(rest) || matches!(rest, ["statistics"]))
                && pq.asset_entries.iter().any(|e| e.listed)
            {
                pq.asset_entries.retain(|e| e.listed);
                pq.assets = pq.asset_entries.iter().map(|e| e.name.clone()).collect();
            }
            if matches!(rest, ["point", _]) && has_asset_math {
                pgstac::point_asset_math_reads(pq, req_ctx.query_pairs);
            }
            if matches!(rest, ["point", _]) && pq.expr_raw.take().is_some() {
                pq.bidx.clear();
            }
            let item_preview = pgstac::item_preview_by_query(rest, pq);
            PgStacItemOutcome::RewriteToStac {
                req,
                item,
                extent,
                stac_prefix: format!("collections/{c}/items/{i}"),
                item_preview,
            }
        }
    }
}

pub(super) fn is_viewshed_route(segs: &[&str]) -> bool {
    matches!(segs, ["cog", v] if *v == "viewshed" || v.starts_with("viewshed."))
}

fn validate_request_query(
    segs: &[&str],
    pq: &ParsedQuery,
    dialect: query::QueryDialect,
    is_pgstac_item: bool,
) -> Option<Resp> {
    if let Err(err) = validate_query(segs, pq) {
        if segs.first() == Some(&"zarr") && err.is_invalid_param_in(&["decode_times", "show_times"])
        {
            return Some(json_error_resp(StatusCode::BAD_REQUEST, &err.message));
        }
        if !is_pgstac_item {
            let loc: &[&str] = match err.param_name() {
                Some(name) => &["query", name],
                None => &["query"],
            };
            return Some(fastapi_detail_resp(
                "value_error",
                loc,
                &err.message,
                None,
                None,
            ));
        }
        if !(segs.get(1) == Some(&"point") && err.param_name() == Some("expression")) {
            #[cfg(feature = "pgstac")]
            return Some(pgstac::bad_request(err.message));
            #[cfg(not(feature = "pgstac"))]
            return Some(json_error_resp(StatusCode::BAD_REQUEST, &err.message));
        }
    }

    // Never advertise a vector URL that the tile handler cannot render.
    if let Some(ext) = pq.tile_format.as_deref()
        && cogzilla_tiler::vector::VectorTileFormat::from_ext(ext).is_some()
    {
        match segs.first().copied() {
            Some("mosaicjson" | "mosaic") => {
                return Some(json_error_resp(
                    StatusCode::BAD_REQUEST,
                    "mosaics require a raster tile format",
                ));
            }
            Some("cog" | "stac" | "zarr") => {
                if let Err(error) =
                    cogzilla_tiler::vector::VectorExtractMode::from_contours_route_algorithm(
                        pq.algorithm.as_deref(),
                    )
                {
                    return Some(json_error_resp(StatusCode::BAD_REQUEST, &error.to_string()));
                }
            }
            _ => {}
        }
    }

    // pgSTAC search/collection routes perform their own pixel_selection and algorithm checks.
    #[cfg(feature = "pgstac")]
    if dialect.is_strict() && matches!(segs.first(), Some(&("searches" | "collections"))) {
        return None;
    }
    #[cfg(not(feature = "pgstac"))]
    {
        let _ = dialect;
        if matches!(segs.first(), Some(&("searches" | "collections"))) {
            return None;
        }
    }

    let supports_ps = route_supports_pixel_selection(segs)
        || (pq.has_temporal_windows()
            && matches!(
                segs,
                ["mosaicjson" | "mosaic", "point", _] | ["mosaic", _, "point", _]
            ));
    if pq.keys.iter().any(|k| {
        matches!(
            k.as_str(),
            "pixel_selection"
                | "pixel_selection_a"
                | "pixel_selection_b"
                | "pixel_selection_c"
                | "pixel_selection_d"
        )
    }) && !supports_ps
    {
        return Some(json_error_resp(
            StatusCode::BAD_REQUEST,
            "parameter 'pixel_selection' is only supported on mosaic tiles, bbox, feature, and statistics routes",
        ));
    }
    if pq.keys.iter().any(|k| k == "quality_expr") && !supports_ps {
        return Some(json_error_resp(
            StatusCode::BAD_REQUEST,
            "parameter 'quality_expr' is only supported on mosaic tiles, bbox, feature, and statistics routes",
        ));
    }
    if supports_ps {
        if pq.has_temporal_windows() {
            match pq.temporal_windows() {
                Ok(windows) => {
                    if let Err(msg) =
                        super::mosaic_bitemporal::validate_bitemporal_quality_selection(
                            pq,
                            windows.len(),
                        )
                    {
                        return Some(json_error_resp(StatusCode::BAD_REQUEST, &msg));
                    }
                }
                Err(e) => return Some(crate::http::responses::error_to_http_response(&e)),
            }
        } else if pq.quality_expr.is_none() && pq.pixel_selection.requires_quality_expr() {
            return Some(json_error_resp(
                StatusCode::BAD_REQUEST,
                &format!(
                    "pixel_selection={} requires ?quality_expr=...",
                    pq.pixel_selection.name()
                ),
            ));
        } else if (pq.quality_expr.is_some() || pq.keys.iter().any(|k| k == "quality_expr"))
            && !pq.pixel_selection.accepts_quality_expr()
        {
            return Some(json_error_resp(
                StatusCode::BAD_REQUEST,
                &format!(
                    "quality_expr requires pixel_selection=quality_high or quality_low (got {})",
                    pq.pixel_selection.name()
                ),
            ));
        }
    }

    if route_applies_algorithm(segs) {
        if let Some(input) = &pq.algorithm_params_unread {
            return Some(crate::http::query::invalid_algorithm_params_422(input));
        }
        if let Some(msg) = pq.algorithm_error.as_deref() {
            return Some(json_error_resp(StatusCode::BAD_REQUEST, msg));
        }
    }

    None
}

fn method_not_allowed_or_not_found(path: &str, segs: &[&str]) -> Resp {
    if matches!(
        path,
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
        Some(
            "algorithms" | "colorMaps" | "colorMaps2d" | "tileMatrixSets" | "mosaicjson" | "mosaic"
        )
    ) {
        let norm = normalize_mosaic_segs(segs);
        let allow = if matches!(
            norm.as_ref(),
            ["mosaic", "register"]
                | [
                    "mosaicjson" | "mosaic",
                    "validate" | "feature" | "points" | "profile",
                    ..
                ]
        ) {
            "POST"
        } else if matches!(norm.as_ref(), ["mosaicjson" | "mosaic", "statistics"]) {
            "GET, POST, HEAD"
        } else if matches!(segs, ["mosaic", name] if *name != "register" && *name != "tiles") {
            "GET, HEAD, DELETE"
        } else {
            "GET, HEAD"
        };
        return method_not_allowed_resp(allow);
    }

    json_error_resp(StatusCode::NOT_FOUND, path)
}

async fn dispatch_family_route<B>(
    req_ctx: RequestCtx<'_>,
    method: Method,
    segs: &[&str],
    pq: ParsedQuery,
    req_family: query::FamilyParams,
    stac_ctx: stac::StacContext<'_>,
    req: Request<B>,
) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    match (segs.first().copied(), req_family) {
        (Some("searches" | "collections"), _) => {
            #[cfg(feature = "pgstac")]
            {
                let list = matches!(segs, ["searches"] | ["searches", "" | "list"]);
                let is_get = method == Method::GET;
                let mut resp = Box::pin(pgstac::handle(req_ctx, method, segs, pq, req)).await;
                if list && is_get && resp.status() == StatusCode::OK {
                    resp.headers_mut()
                        .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
                }
                if is_get && !list {
                    pgstac_cacheable(resp, &Method::GET)
                } else {
                    resp
                }
            }
            #[cfg(not(feature = "pgstac"))]
            json_error_resp(
                StatusCode::NOT_IMPLEMENTED,
                "pgSTAC routes (/searches, /collections) are disabled in this build (pgstac feature off)",
            )
        }
        (Some("mosaicjson" | "mosaic"), _) => {
            Box::pin(mosaicjson::handle(req_ctx, method, segs, pq, req)).await
        }
        (Some("tiles"), _) if method == Method::GET && segs.len() == 5 => {
            Box::pin(handle_registered_tile(
                req_ctx.engine,
                req_ctx.path,
                req_ctx.raw_query,
                segs,
                &pq,
                req_ctx.if_none_match,
            ))
            .await
        }
        (Some("colorMaps" | "colorMaps2d" | "tileMatrixSets" | "algorithms"), _)
            if method == Method::GET =>
        {
            handle_catalog_route(req_ctx, segs, &pq, &req)
        }
        (Some("stac"), _) => {
            Box::pin(stac::handle(req_ctx, method, &segs[1..], pq, stac_ctx, req)).await
        }
        (Some("zarr"), query::FamilyParams::Zarr(zp)) => {
            Box::pin(zarr::handle(req_ctx, method, &segs[1..], pq, *zp, req)).await
        }
        (Some("pmtiles"), query::FamilyParams::PmTiles(pp)) => {
            Box::pin(pmtiles::handle(req_ctx, method, &segs[1..], pq, *pp, req)).await
        }
        (Some("cog"), _) => Box::pin(cog::handle(req_ctx, method, &segs[1..], pq, req)).await,
        (Some("datasets"), _) => {
            Box::pin(super::custom_dataset::handle(
                req_ctx,
                method,
                &segs[1..],
                pq,
            ))
            .await
        }
        _ => method_not_allowed_or_not_found(req_ctx.path, segs),
    }
}

/// Resolve any custom colormaps (`?colormap_name=...`) and custom pixel algorithms
/// (`?algorithm=...`) registered on `engine` before query validation runs.
fn resolve_engine_extensions(engine: &TileEngine, pq: &mut ParsedQuery) {
    if let Some(ref name) = pq.custom_colormap_name
        && let Some(cmap) = engine.custom_colormap(name)
    {
        pq.registered_colormap = Some(cmap);
        pq.colormap_explicit = true;
        pq.colormap_name_set = true;
        pq.custom_colormap_json = None;
        pq.errors
            .retain(|e| e.kind != crate::api::parsing::QueryErrorKind::UnknownColormapName);
    }

    if let Some(ref alg_name) = pq.algorithm
        && cogzilla_tiler::algorithms::lookup_algorithm(alg_name).is_none()
        && let Some(alg) = engine.custom_algorithm(alg_name)
    {
        if pq.rescale.is_empty()
            && let Some((lo, hi)) = alg.default_rescale()
        {
            pq.rescale
                .push(crate::http::query::RescaleSpec::Numeric(lo, hi));
        }
        if pq.algorithm_params_unread.is_none()
            && pq.algorithm_error.as_deref() != Some("algorithm_params should be a JSON object")
        {
            pq.algorithm_error = None;
        }
        pq.registered_algorithm = Some(alg);
    }
}

pub(super) async fn handle_request_inner<B>(
    engine: &Arc<TileEngine>,
    req: Request<B>,
    is_head: bool,
) -> Result<Resp, Infallible>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let method = if is_head {
        Method::GET
    } else {
        req.method().clone()
    };
    let uri = req.uri().clone();
    let path = uri.path();
    let raw_query_orig = uri.query().unwrap_or("");

    if let Some(resp) = handle_control_plane(
        engine,
        &method,
        &uri,
        req.headers(),
        req.extensions(),
        raw_query_orig,
    )
    .await
    {
        return Ok(resp);
    }

    // The query is repeated in tile URL templates (TileJSON `tiles`, WMTS `ResourceURL`),
    // where a client reads `{z}` as a placeholder. A brace sent unencoded is percent-encoded
    // here, which every parser decodes to the same value.
    let raw_query_braced: std::borrow::Cow<'_, str> = if raw_query_orig.contains(['{', '}']) {
        std::borrow::Cow::Owned(raw_query_orig.replace('{', "%7B").replace('}', "%7D"))
    } else {
        std::borrow::Cow::Borrowed(raw_query_orig)
    };
    let raw_query_orig: &str = raw_query_braced.as_ref();

    let if_none_match_joined = (method != Method::POST)
        .then(|| {
            let parts: Vec<&str> = req
                .headers()
                .get_all(IF_NONE_MATCH)
                .iter()
                .filter_map(|v| v.to_str().ok())
                .collect();
            (!parts.is_empty()).then(|| parts.join(", "))
        })
        .flatten();
    let if_none_match = if_none_match_joined.as_deref();

    let segs: Vec<&str> = path.trim_matches('/').split('/').collect();
    let host_and_prefix = route_needs_host_and_prefix(&segs)
        .then(|| extract_host_and_prefix(engine, &uri, req.headers(), req.extensions()));
    let (host, forwarded_prefix) = match &host_and_prefix {
        Some((h, p)) => (h.as_str(), p.as_str()),
        None => ("", ""),
    };
    if method == Method::GET {
        let accept = crate::http::accept::joined_accept(req.headers());
        let routed = if let Some(layer) = super::wms::route_wms_layer(&segs) {
            Some(
                Box::pin(super::wms::handle_route_wms(
                    engine,
                    host,
                    path,
                    raw_query_orig,
                    layer,
                ))
                .await,
            )
        } else if let ["cog" | "zarr", "coverage", rest @ ..] = segs.as_slice() {
            Some(
                Box::pin(super::coverages::handle_coverage(
                    engine,
                    segs[0],
                    rest,
                    raw_query_orig,
                    accept.as_deref(),
                ))
                .await,
            )
        } else {
            None
        };
        if let Some(mut resp) = routed {
            append_host_vary(resp.headers_mut(), engine);
            return Ok(resp);
        }
    }
    #[cfg(feature = "pgstac")]
    let query::FamilyRequestParams {
        common: mut pq,
        family: req_family,
        dialect: req_dialect,
        pairs: req_pairs,
        normalized_query,
    } = query::parse_family_request(path, &segs, raw_query_orig);
    #[cfg(not(feature = "pgstac"))]
    let query::FamilyRequestParams {
        common: mut pq,
        family: req_family,
        dialect: req_dialect,
    } = query::parse_family_request(path, &segs, raw_query_orig);
    #[cfg(feature = "pgstac")]
    let raw_query: &str = normalized_query.as_deref().unwrap_or(raw_query_orig);
    #[cfg(not(feature = "pgstac"))]
    let raw_query: &str = raw_query_orig;
    resolve_engine_extensions(engine, &mut pq);
    // Opt-in `Accept` negotiation (`COGZILLA_ACCEPT_NEGOTIATION=true` on extensionless tiles, or
    // explicit `?format=auto` on negotiable raster routes): picks AVIF / JXL / WebP only when
    // explicitly accepted; the cache key (built from `path`) is salted with the winner.
    let explicit_auto = pq.format_param.as_deref() == Some("auto")
        && crate::http::accept::is_negotiable_auto_path(&segs);
    if explicit_auto {
        pq.format_param = None;
    }
    let negotiable = explicit_auto
        || (engine.accept_negotiation()
            && pq.format_param.is_none()
            && crate::http::accept::is_negotiable_tile_path(&segs));
    let accept = negotiable
        .then(|| crate::http::accept::joined_accept(req.headers()))
        .flatten();
    let negotiation =
        crate::http::accept::Negotiation::resolve(negotiable, explicit_auto, accept.as_deref());
    if let Some(fmt) = negotiation.chosen_format() {
        pq.format_param = Some(fmt.to_string());
    }
    pq.negotiation = negotiation;
    let salted_path =
        crate::http::accept::TileVariantKey::new(path, &negotiation, None).salted_path();
    let path: &str = &salted_path;
    if is_viewshed_route(&segs) {
        // `/cog/viewshed` reads `radius` as metres, not as the 1..=64 algorithm pixel radius.
        pq.errors.retain(|e| e.param.as_deref() != Some("radius"));
    }
    let mut resp = 'resp: {
        let req_ctx = RequestCtx {
            engine,
            path,
            raw_query,
            #[cfg(feature = "pgstac")]
            query_pairs: &req_pairs,
            host,
            forwarded_prefix,
            if_none_match,
        };

        #[cfg(feature = "pgstac")]
        let item_preview_holder: Option<String>;
        #[cfg(feature = "pgstac")]
        let item_prefix: String;
        #[cfg(feature = "pgstac")]
        let (req, segs, pgstac_item, pgstac_item_extent, route_mode) =
            match resolve_pgstac_item_route(req_ctx, &method, &segs, &mut pq, req).await {
                PgStacItemOutcome::Done(resp) => break 'resp resp,
                PgStacItemOutcome::Continue(req) => {
                    (req, segs, None, None, stac::StacRouteMode::Stac)
                }
                PgStacItemOutcome::RewriteToStac {
                    req,
                    item,
                    extent,
                    stac_prefix: prefix,
                    item_preview,
                } => {
                    item_preview_holder = item_preview;
                    let mut as_stac = vec!["stac"];
                    match &item_preview_holder {
                        Some(preview) => as_stac.push(preview.as_str()),
                        None => as_stac.extend_from_slice(&segs[4..]),
                    }
                    item_prefix = prefix;
                    (
                        req,
                        as_stac,
                        Some(item),
                        extent,
                        stac::StacRouteMode::PgstacItem(&item_prefix),
                    )
                }
            };
        #[cfg(not(feature = "pgstac"))]
        let (pgstac_item, route_mode) = (None::<Arc<StacItem>>, stac::StacRouteMode::Stac);

        if let Some(resp) = validate_request_query(&segs, &pq, req_dialect, pgstac_item.is_some()) {
            break 'resp resp;
        }

        let stac_ctx = stac::StacContext {
            route_mode,
            pgstac_item,
            #[cfg(feature = "pgstac")]
            pgstac_item_extent,
        };
        dispatch_family_route(req_ctx, method, &segs, pq, req_family, stac_ctx, req).await
    };
    // The one exit for every negotiable response (200, 304, errors, early returns).
    if let Some(v) = negotiation.vary() {
        super::finalize::append_vary_tokens(resp.headers_mut(), &[v]);
    }
    if host_and_prefix.is_some() {
        append_host_vary(resp.headers_mut(), engine);
    }
    Ok(resp)
}

#[cfg(test)]
mod tests;
