
use cogzilla_tiler::deps::proj::TileCoord;
use cogzilla_tiler::RenderPlan;
use crate::http::{RequestCtx, Resp, build_git_sha, cog, html, metrics, mosaicjson, pmtiles, query, stac, zarr};
#[cfg(feature = "pgstac")]
use crate::http::pgstac;
#[cfg(feature = "pgstac")]
use crate::http::responses::pgstac_cacheable;
#[cfg(feature = "pgstac")]
use crate::http::request_helpers::read_limited_body;
use bytes::Bytes;
use cogzilla_tiler::deps::kernel::OutputFormat;
use cogzilla_tiler::deps::kernel::pixel_selection::Selection;
use cogzilla_tiler::TilerOutputFormat;
use crate::engine::{EngineError, TileEngine};
use crate::http::array_resolve::finalize_image_output_with_nodata;
use crate::http::cog::effective_nodata_override;
use crate::http::format::{data_band_count, geotiff_render_format, wants_u16_png, widest_sample_type};
use crate::http::ogc::{TileRequestParams, build_tile_request, method_not_allowed_resp, resolve_geotiff_nodata};
use crate::http::parsing::{normalize_mosaic_segs, parse_ext_format, parse_u32_like, parse_u8_like, parse_y_scale_ext, route_applies_algorithm, route_supports_pixel_selection, validate_query};
use crate::http::query::ParsedQuery;
#[cfg(feature = "pgstac")]
use crate::http::query::QueryErrorKind;
use crate::http::request_helpers::{plain_resp, resolve_custom_lut, web_mercator_buffered_3857_bbox};
use crate::http::responses::{attach_tile_geo_headers, json_error_resp, to_http_response, to_http_response_cached};
use crate::stac::{StacItem, get_colormap_image, get_colormap_json, get_tms_json, list_colormaps_json, list_tms_json};
use crate::stats::{get_algorithm_json, list_algorithms_json};
use hyper::{Method, Request, StatusCode};
use hyper::header::{CACHE_CONTROL, HeaderValue, IF_NONE_MATCH};
use std::convert::Infallible;
use std::sync::Arc;
fn extract_host_and_prefix(
    uri: &hyper::Uri,
    headers: &hyper::HeaderMap,
    trust_proxy_headers: bool,
    public_url: Option<&str>,
) -> (String, String) {
    if let Some(base) = public_url.and_then(crate::config::split_public_url) {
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
    .map(|s| if s.eq_ignore_ascii_case("https") { "https" } else { "http" })
    .unwrap_or("http");
    let valid_host = |s: &&str| !s.is_empty() && !s.contains('@') && s.parse::<hyper::http::uri::Authority>().is_ok();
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
    let forwarded_prefix = if trust_proxy_headers {
        hdr("x-forwarded-prefix")
            .map(|s| s.trim().trim_end_matches('/'))
            .filter(|s| {
                !s.is_empty()
                    && s.starts_with('/')
                    && !s.contains("//")
                    && !s.contains("..")
                    && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~'))
            })
            .map(str::to_string)
            .unwrap_or_default()
    } else {
        String::new()
    };
    (format!("{proto}://{host_raw}{forwarded_prefix}"), forwarded_prefix)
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
        html::append_vary_tokens(
            headers,
            &["Host", "X-Forwarded-Host", "X-Forwarded-Proto", "X-Forwarded-Prefix"],
        );
    } else {
        html::append_vary_tokens(headers, &["Host"]);
    }
}

/// Whether a route may read `host` or `forwarded_prefix` (e.g. TileJSON, WMTS, OGC tilesets,
/// HTML viewers, landing/collection links). Hot raster/vector/data routes return `false` so
/// `extract_host_and_prefix` is skipped completely on the hot path.
fn route_needs_host_and_prefix(segs: &[&str]) -> bool {
    let norm = normalize_mosaic_segs(segs);
    match norm.as_ref() {
        ["cog" | "stac" | "mosaicjson" | "mosaic" | "zarr" | "pmtiles", "tiles", _, _, ..] => false,
        [
            "cog" | "stac" | "mosaicjson" | "mosaic" | "zarr" | "pmtiles",
            "bbox" | "point" | "points" | "profile" | "statistics" | "asset_statistics"
            | "contours" | "info" | "info.geojson" | "bounds" | "validate" | "metadata"
            | "assets" | "map" | "stac" | "variables",
            ..,
        ] => false,
        ["cog" | "stac" | "mosaicjson" | "mosaic" | "zarr", first, ..]
            if *first == "preview"
                || first.starts_with("preview.")
                || *first == "feature"
                || first.starts_with("feature.") =>
        {
            false
        }
        ["tiles", _, _, _, _] => false,
        ["colorMaps" | "tileMatrixSets" | "algorithms", _, ..] => false,
        _ => true,
    }
}

fn no_store_text(status: StatusCode, body: &'static [u8]) -> Resp {
    let mut resp = plain_resp(status, Bytes::from_static(body), "text/plain");
    resp.headers_mut().insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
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
    if let Some(auth) = headers.get(hyper::header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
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
pub(super) fn check_admin_auth(headers: &hyper::HeaderMap, expected_token: Option<&str>) -> Option<Resp> {
    if is_admin_authorized(headers, expected_token) {
        return None;
    }
    let mut resp = json_error_resp(StatusCode::UNAUTHORIZED, "unauthorized");
    resp.headers_mut().insert(hyper::header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    resp.headers_mut().insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    Some(resp)
}

fn admin_clear_cache_response(engine: &TileEngine, headers: &hyper::HeaderMap, expected_token: Option<&str>) -> Resp {
    if let Some(resp) = check_admin_auth(headers, expected_token) {
        return resp;
    }
    engine.clear_caches();
    plain_resp(StatusCode::OK, Bytes::from_static(b"cleared"), "text/plain")
}

fn js_str_literal(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string()).replace("</", "<\\/")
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
        || (path == "/" && accept.is_some_and(|a| a.contains("application/json") && !a.contains("text/html")));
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
        plain_resp(StatusCode::OK, Bytes::from(landing.to_string()), "application/json")
    } else {
        let html = include_str!("../landing.html")
            .replace("{{VERSION}}", env!("CARGO_PKG_VERSION"))
            .replace("{{BASE_PATH}}", forwarded_prefix)
            .replace("{{BASE_PATH_JS}}", &js_str_literal(forwarded_prefix))
            .replace("{{GIT_SHA_JS}}", &js_str_literal(&build_git_sha().unwrap_or_default()));
        plain_resp(StatusCode::OK, Bytes::from(html), "text/html; charset=utf-8")
    };
    if wants_json || path == "/" {
        resp.headers_mut().insert(hyper::header::VARY, HeaderValue::from_static("Accept"));
    }
    resp
}

async fn handle_registered_tile(
    engine: &TileEngine,
    path: &str,
    raw_query: &str,
    segs: &[&str],
    pq: &ParsedQuery,
    if_none_match: Option<&str>,
) -> Resp {
    let ds = segs[1];
    let (Some(z), Some(x), Some((y, sc, ext))) = (parse_u8_like(segs[2]), parse_u32_like(segs[3]), parse_y_scale_ext(segs[4])) else {
        return to_http_response(engine, Err(EngineError::BadRequest("expected /tiles/{dataset}/{z}/{x}/{y}.{png|webp|f32}".into())), if_none_match);
    };
    if z > 30 {
        return to_http_response(engine, Err(EngineError::BadRequest(format!("invalid zoom level z={z} (expected 0..=30)"))), if_none_match);
    }
    let cogs: Vec<Arc<cogzilla_tiler::deps::io::OpenedCog>> = match engine.get_scene_fresh(ds) {
        Ok(Some(scene)) => scene,
        Ok(None) => match engine.store.get_registered_fresh(ds) {
            Ok(Some(cog)) => vec![cog],
            Ok(None) => {
                return to_http_response(engine, Err(EngineError::NotFound(ds.to_string())), if_none_match);
            }
            Err(e) => {
                engine.sync_tile_cache_epoch();
                return to_http_response(engine, Err(EngineError::Io(e)), if_none_match);
            }
        },
        Err(e) => {
            engine.sync_tile_cache_epoch();
            return to_http_response(engine, Err(e), if_none_match);
        }
    };
    engine.sync_tile_cache_epoch();
    let cache_key = format!("{path}?{raw_query}");
    let cached = engine.tile_cache.get_or_render_with_etag(cache_key, || async {
        let db = if cogs.len() > 1 { cogs.len() as u16 } else { data_band_count(cogs[0].index.full_res()) };
        let st = widest_sample_type(&cogs);
        let mut pq_tile = pq.clone();
        let auto_etag = if pq_tile.has_percentile_rescale() {
            let ext_eff = ext.or(pq_tile.format_param.as_deref()).unwrap_or("png");
            let _ = parse_ext_format(ext_eff, pq_tile.webp_quality, pq_tile.jpeg_quality)?;
            crate::stats::auto_rescale::resolve_cog_rescale(engine, &mut pq_tile, &cogs, None, db, st).await?
        } else {
            None
        };
        let pq = &pq_tile;
        let (mut treq, ct) = build_tile_request(Some(engine), pq, &TileRequestParams { tile: TileCoord { z, x, y }, scale_opt: sc, ext_opt: ext, default_bands: db, sample_type: st }, false, Some(&cogs[0]))?;
        if matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy) {
            treq.format = geotiff_render_format(treq.format, ct, pq, Some(&cogs[0]), &treq.style, st, true);
        }
        let auto_fmt = ext.is_none() && pq.format_param.is_none();
        if auto_fmt {
            treq.format = OutputFormat::RawRgba;
        } else if wants_u16_png(treq.format, ct, pq, Some(&cogs[0]), &treq.style, st) {
            treq.format = cogzilla_tiler::output::select::u16_png_render_format(Some(&cogs[0]), pq.return_mask);
        }
        let custom_lut = resolve_custom_lut(pq, &cogs[0], &treq.style)?;
        let cf = pq.parse_color_formula()?;
        let tms_def = cogzilla_tiler::deps::tms::lookup_tms("WebMercatorQuad")
            .ok_or_else(|| EngineError::BadRequest("unsupported TMS 'WebMercatorQuad'".into()))?;
        let oob = || EngineError::NotFound(format!("Tile {z}/{x}/{y} is outside WebMercatorQuad matrix"));
        let (geobox, buffer_px, out_dim, out_bbox) = if pq.buffer.fract() == 0.0 {
            let gb = cogzilla_tiler::deps::tms::GeoBox::from_tms_tile(tms_def, z, x, y, Some(treq.tile_size)).map_err(|_| oob())?;
            let buf_px = pq.buffer as u32;
            let (dim, bbox) = if buf_px == 0 {
                (treq.tile_size, gb.bounds())
            } else {
                let p = gb.pad_pixels(buf_px)?;
                (p.width, p.bounds())
            };
            (gb, buf_px, dim, bbox)
        } else {
            let out_dim = (treq.tile_size as f32 + 2.0 * pq.buffer).round() as u32;
            let bbox_3857 = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, treq.tile_size);
            (cogzilla_tiler::deps::tms::GeoBox::from_bbox(bbox_3857, cogzilla_tiler::deps::proj::CrsModel::Epsg3857, out_dim, out_dim)?, 0, out_dim, bbox_3857)
        };
        let out_fmt = treq.format;
        let mut plan = RenderPlan {
            style: treq.style,
            format: if auto_fmt { TilerOutputFormat::Auto } else { TilerOutputFormat::Raster(out_fmt) },
            resample: treq.resample,
            unscale: pq.unscale,
            nodata_override: effective_nodata_override(&cogs, pq.nodata),
            return_mask: pq.return_mask,
            buffer_px,
            custom_colormap: custom_lut,
            color_formula: cf,
            ortho: pq.ortho_options(),
        };
        if auto_fmt
            && cogs.len() == 1
            && let Some(out) = cogzilla_tiler::CogReader::from_opened(Arc::clone(&engine.tiler), Arc::clone(&cogs[0]))
                .try_auto_jpeg_passthrough(&geobox, &plan)
                .await?
        {
            return Ok((out.bytes, out.content_type, auto_etag));
        }
        if auto_fmt {
            plan.format = TilerOutputFormat::Raster(out_fmt);
        }
        let geotiff_nodata = resolve_geotiff_nodata(pq, cogs.first().map(Arc::as_ref));
        let raw_data = if cogs.len() == 1 {
            use cogzilla_tiler::DatasetReader;
            cogzilla_tiler::CogReader::from_opened(Arc::clone(&engine.tiler), Arc::clone(&cogs[0]))
                .render(&geobox, &plan)
                .await?
                .bytes
        } else {
            let _ = crate::engine::cogs_share_base_grid;
            use cogzilla_tiler::DatasetReader;
            cogzilla_tiler::MultiCogReader::new(Arc::clone(&engine.tiler), cogs)
                .render(&geobox, &plan)
                .await?
                .bytes
        };
        let (data, out_ct) = finalize_image_output_with_nodata(
            raw_data, ct, out_fmt, auto_fmt, out_dim, out_dim, out_bbox, 3857,
            pq.jpeg_quality, pq.return_mask, geotiff_nodata.as_deref(), pq.geotiff_write_options(),
        );
        Ok((data, out_ct, auto_etag))
    }).await;
    let mut resp = to_http_response_cached(engine, cached, if_none_match);
    attach_tile_geo_headers(&mut resp, "WebMercatorQuad", z, x, y, sc, pq);
    resp
}

async fn handle_control_plane(
    engine: &TileEngine,
    method: &Method,
    uri: &hyper::Uri,
    headers: &hyper::HeaderMap,
    path: &str,
    raw_query: &str,
) -> Option<Resp> {
    if *method == Method::OPTIONS {
        let mut resp = plain_resp(StatusCode::NO_CONTENT, Bytes::new(), "text/plain");
        resp.headers_mut().insert(hyper::header::ACCESS_CONTROL_ALLOW_METHODS, HeaderValue::from_static("GET, POST, DELETE, HEAD, OPTIONS"));
        resp.headers_mut().insert(hyper::header::ACCESS_CONTROL_ALLOW_HEADERS, HeaderValue::from_static("Content-Type, If-None-Match, Authorization, X-Admin-Token, X-Request-Id"));
        return Some(resp);
    }

    if *method == Method::GET {
        if engine.disable_html_ui()
            && (html::is_dedicated_html_ui_path(path)
                || (html::offers_html(path) && html::explicit_format(raw_query).as_deref() == Some("html")))
        {
            return Some(html::html_ui_disabled_resp());
        }
        match path {
            "/healthz" => return Some(plain_resp(StatusCode::OK, Bytes::from_static(b"ok"), "text/plain")),
            "/readyz" => {
                #[cfg(feature = "pgstac")]
                if let Some(pg) = engine.pgstac() {
                    match tokio::time::timeout(std::time::Duration::from_secs(3), pg.version()).await {
                        Ok(Ok(_)) => {}
                        Ok(Err(e)) => {
                            tracing::warn!(error = %e, "readiness check failed: pgSTAC unreachable");
                            return Some(no_store_text(StatusCode::SERVICE_UNAVAILABLE, b"not ready: pgSTAC unreachable"));
                        }
                        Err(_) => {
                            tracing::warn!("readiness check failed: pgSTAC timed out");
                            return Some(no_store_text(StatusCode::SERVICE_UNAVAILABLE, b"not ready: pgSTAC timed out"));
                        }
                    }
                }
                return Some(no_store_text(StatusCode::OK, b"ok"));
            }
            "/conformance" | "/conformance/" => {
                return Some(plain_resp(StatusCode::OK, Bytes::from_static(CONFORMANCE_JSON.as_bytes()), "application/json"));
            }
            "/" | "/index.html" => {
                if path == "/index.html" && engine.disable_html_ui() {
                    return Some(html::html_ui_disabled_resp());
                }
                let (host, forwarded_prefix) = extract_host_and_prefix(
                    uri,
                    headers,
                    engine.trust_proxy_headers(),
                    engine.public_url(),
                );
                let accept = headers.get("accept").and_then(|v| v.to_str().ok());
                let mut resp = render_landing_response(
                    path,
                    raw_query,
                    &host,
                    &forwarded_prefix,
                    accept,
                    engine.disable_html_ui(),
                );
                append_host_vary(resp.headers_mut(), engine);
                return Some(resp);
            }
            "/openapi.json" | "/api" => {
                let ct = if path == "/api" { "application/vnd.oai.openapi+json;version=3.1" } else { "application/json" };
                let body = crate::openapi::openapi_json_bytes();
                #[cfg(feature = "pgstac")]
                let body = if let Ok(mut spec) = serde_json::from_slice::<serde_json::Value>(&body)
                    && let (Some(paths), serde_json::Value::Object(extra)) = (spec["paths"].as_object_mut(), pgstac::openapi_paths())
                {
                    paths.extend(extra);
                    Bytes::from(spec.to_string())
                } else {
                    body
                };
                return Some(plain_resp(StatusCode::OK, body, ct));
            }
            "/docs" | "/api.html" => {
                if engine.disable_html_ui() {
                    return Some(html::html_ui_disabled_resp());
                }
                let (_, forwarded_prefix) = extract_host_and_prefix(
                    uri,
                    headers,
                    engine.trust_proxy_headers(),
                    engine.public_url(),
                );
                let spec_url_js = js_str_literal(&format!("{forwarded_prefix}/openapi.json"));
                let html = format!(
                    "<!DOCTYPE html>\n<html><head><title>cogzilla API Docs</title>\n\
                     <link rel=\"stylesheet\" href=\"https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui.css\" integrity=\"sha384-z/AtSaOHGn5MJ5auAHXUypohywlIWLBZo1jeGmhdpVIbCnFhxAH92cwdV41oyINc\" crossorigin=\"anonymous\"/>\n\
                     </head><body><div id=\"swagger-ui\"></div>\n\
                     <script src=\"https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui-bundle.js\" integrity=\"sha384-fUpRgC19yPykTqzdrUbdAg8NTiu16NEKf9U12J+IJWCg8/1mEI8f2+PEIz60Wyd+\" crossorigin=\"anonymous\"></script>\n\
                     <script>SwaggerUIBundle({{url:{spec_url_js},dom_id:'#swagger-ui'}});</script>\n\
                     </body></html>"
                );
                let mut resp = plain_resp(StatusCode::OK, Bytes::from(html), "text/html; charset=utf-8");
                html::apply_security_headers(resp.headers_mut(), html::SWAGGER_UI_CSP);
                append_host_vary(resp.headers_mut(), engine);
                return Some(resp);
            }
            "/stats" => return Some(plain_resp(StatusCode::OK, Bytes::from(metrics::render_stats_json(engine)), "application/json")),
            "/metrics" => return Some(plain_resp(StatusCode::OK, Bytes::from(metrics::render_prometheus_metrics(engine)), "text/plain; version=0.0.4; charset=utf-8")),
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

fn handle_catalog_route<B>(req_ctx: RequestCtx<'_>, segs: &[&str], pq: &ParsedQuery, req: &Request<B>) -> Resp {
    let res = match segs {
        ["colorMaps"] => Ok((Bytes::from(list_colormaps_json(req_ctx.host).to_string()), "application/json")),
        ["colorMaps", id] => {
            let fmt = pq.format_param.as_deref().or_else(|| {
                req.headers().get(hyper::header::ACCEPT).and_then(|v| v.to_str().ok()).and_then(html::negotiate_colormap_accept)
            });
            match fmt {
                None | Some("json" | "html") => {
                    get_colormap_json(id).map(|v| (Bytes::from(v.to_string()), "application/json"))
                }
                Some(f) => match f {
                    "npy" => Ok((OutputFormat::Npy, "application/x-binary")),
                    "png" => Ok((OutputFormat::Png, "image/png")),
                    "jpg" | "jpeg" => Ok((OutputFormat::Jpeg { quality: pq.jpeg_quality }, "image/jpeg")),
                    "webp" => Ok((OutputFormat::Webp { quality: pq.webp_quality }, "image/webp")),
                    other => Err(EngineError::BadRequest(format!(
                        "unsupported colormap format '{other}' (use json, html, npy, png, jpg, or webp)"
                    ))),
                }
                .and_then(|(of, ct)| {
                    get_colormap_image(id, of, pq.orientation_vertical, pq.width, pq.height).map(|b| (b, ct))
                }),
            }
        }
        ["tileMatrixSets"] => Ok((Bytes::from(list_tms_json(req_ctx.host).to_string()), "application/json")),
        ["tileMatrixSets", id] => get_tms_json(id).map(|v| (Bytes::from(v.to_string()), "application/json")),
        ["algorithms"] => Ok((Bytes::from(list_algorithms_json(req_ctx.host).to_string()), "application/json")),
        ["algorithms", id] => get_algorithm_json(id).map(|v| (Bytes::from(v.to_string()), "application/json")),
        _ => Err(EngineError::NotFound(req_ctx.path.to_string())),
    };
    to_http_response(req_ctx.engine, res, req_ctx.if_none_match)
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
        let resp = match Box::pin(pgstac::item_route(&ctx, method, c, i, rest, pq, Some(body))).await {
            pgstac::ItemRoute::Done(resp) => resp,
            pgstac::ItemRoute::Stac(..) => pgstac::bad_request(
                "an item's statistics of a posted feature are worked out from the item alone".into(),
            ),
        };
        return PgStacItemOutcome::Done(resp);
    }

    match Box::pin(pgstac::item_route(&ctx, method, c, i, rest, pq, None)).await {
        pgstac::ItemRoute::Done(resp) => PgStacItemOutcome::Done(pgstac_cacheable(resp, method)),
        pgstac::ItemRoute::Stac(item, extent) => {
            pq.keys.retain(|k| k != "pixel_selection" && !pgstac::item_passes_over(method, rest, k));
            pq.errors.retain(|e| e.kind != QueryErrorKind::UnsupportedPixelSelection && !pgstac::item_passes_over_error(method, rest, e));
            if pgstac::item_passes_over(method, rest, "algorithm") {
                (pq.algorithm, pq.algorithm_error, pq.algorithm_params_unread) = (None, None, None);
            }
            pq.pixel_selection = Selection::First;
            match pgstac::item_asset_options(rest, req_ctx.raw_query) {
                Err(resp) => return PgStacItemOutcome::Done(resp),
                Ok(Some((per_asset, own))) => {
                    pq.bidx = own;
                    pq.asset_bidx = per_asset;
                    pq.forget_asset_entries();
                }
                Ok(None) => {}
            }
            let pairs = pgstac::query_pairs(req_ctx.raw_query);
            let has_asset_math = pgstac::asset_math_asked(&pairs);
            if (pgstac::item_preview_route(rest) || matches!(rest, ["statistics"]))
                && pq.asset_entries.iter().any(|e| e.listed)
            {
                pq.asset_entries.retain(|e| e.listed);
                pq.assets = pq.asset_entries.iter().map(|e| e.name.clone()).collect();
            }
            if matches!(rest, ["point", _]) && has_asset_math {
                pgstac::point_asset_math_reads(pq, req_ctx.raw_query);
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

fn validate_request_query(segs: &[&str], pq: &ParsedQuery, is_pgstac_item: bool) -> Option<Resp> {
    if let Err(err) = validate_query(segs, pq) {
        if !is_pgstac_item {
            let loc = match err.param_name() {
                Some(name) => serde_json::json!(["query", name]),
                None => serde_json::json!(["query"]),
            };
            let body = serde_json::json!({ "detail": [{ "type": "value_error", "loc": loc, "msg": err.message }] }).to_string();
            return Some(plain_resp(StatusCode::UNPROCESSABLE_ENTITY, Bytes::from(body), "application/json"));
        }
        if !(segs.get(1) == Some(&"point") && err.param_name() == Some("expression")) {
            #[cfg(feature = "pgstac")]
            return Some(pgstac::bad_request(err.message));
            #[cfg(not(feature = "pgstac"))]
            return Some(json_error_resp(StatusCode::BAD_REQUEST, &err.message));
        }
    }

    // pgSTAC search/collection routes perform their own pixel_selection and algorithm checks.
    if matches!(segs.first(), Some(&("searches" | "collections"))) {
        return None;
    }

    let supports_ps = route_supports_pixel_selection(segs)
        || (pq.has_temporal_windows() && matches!(segs, ["mosaicjson" | "mosaic", "point", _] | ["mosaic", _, "point", _]));
    if pq.keys.iter().any(|k| matches!(k.as_str(), "pixel_selection" | "pixel_selection_a" | "pixel_selection_b" | "pixel_selection_c" | "pixel_selection_d"))
        && !supports_ps
    {
        return Some(json_error_resp(
            StatusCode::BAD_REQUEST,
            "parameter 'pixel_selection' is only supported on mosaic tiles, bbox, feature, and statistics routes",
        ));
    }
    let all_ps = [Some(pq.pixel_selection), pq.pixel_selection_a, pq.pixel_selection_b, pq.pixel_selection_c, pq.pixel_selection_d];
    if pq.keys.iter().any(|k| k == "quality_expr") {
        if !supports_ps {
            return Some(json_error_resp(
                StatusCode::BAD_REQUEST,
                "parameter 'quality_expr' is only supported on mosaic tiles, bbox, feature, and statistics routes",
            ));
        }
        if !all_ps.into_iter().flatten().any(Selection::accepts_quality_expr) {
            return Some(json_error_resp(
                StatusCode::BAD_REQUEST,
                &format!("quality_expr requires pixel_selection=quality_high or quality_low (got {})", pq.pixel_selection.name()),
            ));
        }
    } else if supports_ps && all_ps.into_iter().flatten().any(Selection::requires_quality_expr) {
        return Some(json_error_resp(
            StatusCode::BAD_REQUEST,
            &format!("pixel_selection={} requires ?quality_expr=...", pq.pixel_selection.name()),
        ));
    }

    if route_applies_algorithm(segs) {
        if let Some(input) = &pq.algorithm_params_unread {
            let body = serde_json::json!({"detail": [{
                "type": "value_error", "loc": ["query", "algorithm_params"],
                "msg": "Value error, invalid JSON content", "input": input,
            }]});
            return Some(plain_resp(StatusCode::UNPROCESSABLE_ENTITY, Bytes::from(body.to_string()), "application/json"));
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
        "/" | "/index.html" | "/healthz" | "/readyz" | "/metrics" | "/conformance" | "/conformance/"
            | "/openapi.json" | "/api" | "/docs" | "/api.html"
    ) || matches!(segs.first().copied(), Some("algorithms" | "colorMaps" | "tileMatrixSets" | "mosaicjson" | "mosaic"))
    {
        let norm = normalize_mosaic_segs(segs);
        let allow = if matches!(norm.as_ref(), ["mosaic", "register"] | ["mosaicjson" | "mosaic", "validate" | "feature" | "points" | "profile", ..]) {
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
                    resp.headers_mut().insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
                }
                if is_get && !list { pgstac_cacheable(resp, &Method::GET) } else { resp }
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
            handle_registered_tile(req_ctx.engine, req_ctx.path, req_ctx.raw_query, segs, &pq, req_ctx.if_none_match).await
        }
        (Some("colorMaps" | "tileMatrixSets" | "algorithms"), _) if method == Method::GET => {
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
        (Some("cog"), _) => {
            Box::pin(cog::handle(req_ctx, method, &segs[1..], pq, req)).await
        }
        _ => method_not_allowed_or_not_found(req_ctx.path, segs),
    }
}

pub(super) async fn handle_request_inner<B>(
    engine: Arc<TileEngine>,
    req: Request<B>,
    is_head: bool,
) -> Result<Resp, Infallible>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let method = if is_head { Method::GET } else { req.method().clone() };
    let uri = req.uri().clone();
    let path = uri.path();
    let raw_query_orig = uri.query().unwrap_or("");

    if let Some(resp) = handle_control_plane(&engine, &method, &uri, req.headers(), path, raw_query_orig).await {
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
    #[cfg(feature = "pgstac")]
    let raw_query_cow: std::borrow::Cow<'_, str> = if path.starts_with("/searches/") || path.starts_with("/collections/") {
        std::borrow::Cow::Owned(pgstac::plain_numbers(raw_query_orig))
    } else {
        std::borrow::Cow::Borrowed(raw_query_orig)
    };
    #[cfg(feature = "pgstac")]
    let raw_query: &str = raw_query_cow.as_ref();
    #[cfg(not(feature = "pgstac"))]
    let raw_query: &str = raw_query_orig;

    let if_none_match_hv = (method != Method::POST)
        .then(|| req.headers().get(IF_NONE_MATCH).cloned())
        .flatten();
    let if_none_match = if_none_match_hv.as_ref().and_then(|v| v.to_str().ok());

    let segs: Vec<&str> = path.trim_matches('/').split('/').collect();
    let host_and_prefix = route_needs_host_and_prefix(&segs).then(|| {
        extract_host_and_prefix(
            &uri,
            req.headers(),
            engine.trust_proxy_headers(),
            engine.public_url(),
        )
    });
    let (host, forwarded_prefix) = match &host_and_prefix {
        Some((h, p)) => (h.as_str(), p.as_str()),
        None => ("", ""),
    };
    #[cfg(feature = "pgstac")]
    let query::FamilyRequestParams { common: mut pq, family: req_family } =
        query::parse_family_request(segs.first().copied(), raw_query);
    #[cfg(not(feature = "pgstac"))]
    let query::FamilyRequestParams { common: pq, family: req_family } =
        query::parse_family_request(segs.first().copied(), raw_query);
    let req_ctx = RequestCtx {
        engine: &engine, path, raw_query, host,
        forwarded_prefix, if_none_match,
    };

    #[cfg(feature = "pgstac")]
    let item_preview_holder: Option<String>;
    #[cfg(feature = "pgstac")]
    let (req, segs, pgstac_item, pgstac_item_extent, stac_prefix) =
        match resolve_pgstac_item_route(req_ctx, &method, &segs, &mut pq, req).await {
            PgStacItemOutcome::Done(mut resp) => {
                if host_and_prefix.is_some() {
                    append_host_vary(resp.headers_mut(), &engine);
                }
                return Ok(resp);
            }
            PgStacItemOutcome::Continue(req) => (
                req,
                segs,
                None,
                None,
                std::borrow::Cow::Borrowed("stac"),
            ),
            PgStacItemOutcome::RewriteToStac { req, item, extent, stac_prefix: prefix, item_preview } => {
                item_preview_holder = item_preview;
                let mut as_stac = vec!["stac"];
                match &item_preview_holder {
                    Some(preview) => as_stac.push(preview.as_str()),
                    None => as_stac.extend_from_slice(&segs[4..]),
                }
                (req, as_stac, Some(item), extent, std::borrow::Cow::Owned(prefix))
            }
        };
    #[cfg(not(feature = "pgstac"))]
    let (pgstac_item, stac_prefix): (Option<Arc<StacItem>>, std::borrow::Cow<'_, str>) =
        (None, std::borrow::Cow::Borrowed("stac"));

    if let Some(resp) = validate_request_query(&segs, &pq, pgstac_item.is_some()) {
        return Ok(resp);
    }

    let stac_ctx = stac::StacContext {
        prefix: stac_prefix.as_ref(),
        pgstac_item,
        #[cfg(feature = "pgstac")]
        pgstac_item_extent,
    };
    let mut resp = dispatch_family_route(req_ctx, method, &segs, pq, req_family, stac_ctx, req).await;
    if host_and_prefix.is_some() {
        append_host_vary(resp.headers_mut(), &engine);
    }
    Ok(resp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyper::header::{AUTHORIZATION, HeaderMap, WWW_AUTHENTICATE};

    #[test]
    fn admin_clear_cache_auth_enforces_token_and_stays_open_when_unset() {
        let engine = TileEngine::new(1024 * 1024);
        let dummy_item = Arc::new(cogzilla_tiler::stac_item_from_json(
            &serde_json::json!({"type": "Feature", "id": "sentinel", "assets": {}}),
            "/tmp/sentinel.json",
        ));

        // 1. Token configured: missing / wrong headers return 401 and leave caches intact.
        engine.stac_cache.insert("k".into(), Arc::clone(&dummy_item));
        let resp_missing = admin_clear_cache_response(&engine, &HeaderMap::new(), Some("s3cr3t"));
        assert_eq!(resp_missing.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(resp_missing.headers().get(WWW_AUTHENTICATE).unwrap(), "Bearer");
        assert_eq!(resp_missing.headers().get(CACHE_CONTROL).unwrap(), "no-store");
        assert_eq!(engine.stac_cache.len(), 1, "unauthorized request must not clear caches");

        let mut wrong_hdrs = HeaderMap::new();
        wrong_hdrs.insert(AUTHORIZATION, HeaderValue::from_static("Bearer wrong"));
        let resp_wrong = admin_clear_cache_response(&engine, &wrong_hdrs, Some("s3cr3t"));
        assert_eq!(resp_wrong.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(engine.stac_cache.len(), 1);

        let mut prefix_hdrs = HeaderMap::new();
        prefix_hdrs.insert(AUTHORIZATION, HeaderValue::from_static("Bearer s3cr3"));
        assert_eq!(
            admin_clear_cache_response(&engine, &prefix_hdrs, Some("s3cr3t")).status(),
            StatusCode::UNAUTHORIZED
        );

        // 2. Valid Authorization: Bearer <token> returns 200 and clears caches.
        let mut bearer_hdrs = HeaderMap::new();
        bearer_hdrs.insert(AUTHORIZATION, HeaderValue::from_static("Bearer s3cr3t"));
        let resp_bearer = admin_clear_cache_response(&engine, &bearer_hdrs, Some("s3cr3t"));
        assert_eq!(resp_bearer.status(), StatusCode::OK);
        assert!(engine.stac_cache.is_empty());

        // 3. Valid X-Admin-Token: <token> also returns 200 and clears caches.
        engine.stac_cache.insert("k".into(), Arc::clone(&dummy_item));
        let mut xtok_hdrs = HeaderMap::new();
        xtok_hdrs.insert("x-admin-token", HeaderValue::from_static("s3cr3t"));
        let resp_xtok = admin_clear_cache_response(&engine, &xtok_hdrs, Some("s3cr3t"));
        assert_eq!(resp_xtok.status(), StatusCode::OK);
        assert!(engine.stac_cache.is_empty());

        // 4. Unset token keeps endpoint open for local dev / differential oracle.
        engine.stac_cache.insert("k".into(), dummy_item);
        let resp_open = admin_clear_cache_response(&engine, &HeaderMap::new(), None);
        assert_eq!(resp_open.status(), StatusCode::OK);
        assert!(engine.stac_cache.is_empty());
    }

    #[tokio::test]
    async fn validate_request_query_preserves_status_and_loc_across_message_rewording() {
        use crate::http::query::{QueryErrorKind, QueryParseError};
        use http_body_util::BodyExt;

        let mut pq = query::parse_query(None);
        pq.errors.push(QueryParseError::invalid_value(
            "width",
            "completely reworded diagnostic without any prefix",
        ));
        let resp = validate_request_query(&["cog", "preview.png"], &pq, false).unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["detail"][0]["loc"], serde_json::json!(["query", "width"]));
        assert_eq!(
            body["detail"][0]["msg"],
            serde_json::json!("completely reworded diagnostic without any prefix")
        );

        // Unattributed errors (e.g. minzoom > maxzoom or unknown TMS) keep loc=["query"].
        let mut pq_range = query::parse_query(None);
        pq_range.errors.push(QueryParseError::unattributed(
            QueryErrorKind::InvalidRange,
            "reworded range failure",
        ));
        let resp_range = validate_request_query(&["cog", "WebMercatorQuad", "tilejson.json"], &pq_range, false).unwrap();
        assert_eq!(resp_range.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes_range = resp_range.into_body().collect().await.unwrap().to_bytes();
        let body_range: serde_json::Value = serde_json::from_slice(&bytes_range).unwrap();
        assert_eq!(body_range["detail"][0]["loc"], serde_json::json!(["query"]));

        // pgSTAC item point route skips expression parameter errors regardless of message wording.
        let mut pq_expr = query::parse_query(None);
        pq_expr.errors.push(QueryParseError::with_kind(
            "expression",
            QueryErrorKind::UnsupportedParam,
            "reworded without the word in quotes",
        ));
        assert!(validate_request_query(&["stac", "point", "0,0"], &pq_expr, true).is_none());

        // Non-expression errors on pgSTAC item point route still return 400 Bad Request.
        let mut pq_other = query::parse_query(None);
        pq_other.errors.push(QueryParseError::invalid_value(
            "nodata",
            "contains 'expression' as a red herring",
        ));
        let resp_other = validate_request_query(&["stac", "point", "0,0"], &pq_other, true).unwrap();
        assert_eq!(resp_other.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn registered_tile_geotiff_propagates_nodata_tag() {
        use cogzilla_tiler::deps::raster::SampleType;
        use cogzilla_tiler::deps::tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};
        use http_body_util::{BodyExt, Full};

        let path = std::env::temp_dir().join(format!(
            "cogzilla_dispatch_registered_nodata_{}.tif",
            std::process::id()
        ));
        let tif = write_geotiff_typed_f64(
            &[10.0, 20.0, 30.0, 40.0],
            1,
            SampleType::Int64,
            GeoTiffGridSpec::uncompressed(2, 2, [-10.0, -10.0, 10.0, 10.0], 4326, false),
        );
        std::fs::write(&path, tif.as_ref()).unwrap();

        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        engine.store.register_local("demo_nodata", &path).unwrap();

        let req = Request::builder()
            .method(Method::GET)
            .uri("/tiles/demo_nodata/0/0/0.tif?nodata=9007199254740993&return_mask=false")
            .body(Full::new(Bytes::new()))
            .unwrap();
        let resp = crate::http::router::handle_request(Arc::clone(&engine), req)
            .await
            .unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers().get(hyper::header::CONTENT_TYPE).unwrap(),
            crate::http::format::GEOTIFF_CONTENT_TYPE
        );
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let idx = cogzilla_tiler::deps::tiff::parse_cog(&bytes).expect("parse registered tile geotiff");
        assert_eq!(idx.nodata_i64, Some(9_007_199_254_740_993));
    }
}
