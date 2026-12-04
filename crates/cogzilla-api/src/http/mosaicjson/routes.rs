//! Thin registration, metadata, bbox, feature, point, and dynamic `/mosaic/tiles` handlers
//! backed by [`MosaicReader`](cogzilla_tiler::MosaicReader) (`DatasetReader`).

use cogzilla_tiler::mosaic::catalog_ops::{ResolvedMosaic, flatten_grouped_hrefs};
use crate::http::mosaic_render::filter_params_from_pq;
use crate::http::mosaicjson::{MosaicEndpoint, mosaic_reader, query_scenes_wgs84, tiles};
use cogzilla_tiler::deps::proj::TileCoord;
use bytes::Bytes;
use cogzilla_tiler::deps::kernel::OutputFormat;
use cogzilla_tiler::deps::proj::mercator::lonlat_deg_to_mercator;
use crate::engine::{EngineError, RegisterCatalogError, TileEngine};
use crate::http::Resp;
use crate::http::array_resolve::{array_asked, finalize_image_output_with_nodata, mosaic_array_in_its_type};
use crate::http::format::{data_band_count, geotiff_render_format, wants_u16_png};
use crate::http::geo::{bbox_to_wgs84, coord_to_lonlat};
use crate::http::mosaic_composite::{MosaicCompositeTarget, render_mosaic_scenes_bbox_composite};
use crate::http::mosaic_render::{prepare_mosaic_pq, render_mosaic_tile_styled, validate_mosaic_tile_params};
use crate::http::ogc::{OgcTilesetParams, TileRequestParams, apply_point_filters, build_ogc_tileset_json, build_ogc_tilesets_list, build_tile_request, strip_null_object_fields};
use crate::http::parsing::{apply_info_bounds_crs, apply_tilejson_overrides, filter_tile_template_query, parse_bbox4, parse_ext_format, parse_point_coord, parse_u32_like, parse_u8_like, parse_y_scale_ext, resolve_input_bbox, resolve_zoom_range};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{ensure_sources_fresh_for_cache, open_first_mosaic_cog, plain_resp, read_limited_body, web_mercator_buffered_3857_bbox};
use crate::http::responses::{attach_tile_geo_headers, error_to_http_response, json_error_resp, to_http_response, to_http_response_cached};
use crate::http::stac_helpers::{parse_dims_and_ext, resolve_bbox_dst_crs};
use crate::stats::{PolygonMask, WmtsParams, build_map_html, build_wmts_capabilities_multi};
use crate::tile_cache::{TileHeaders, attach_cached_headers};
use hyper::{Request, StatusCode};
use std::sync::Arc;
use crate::api::build_register_response_json;
use cogzilla_tiler::mosaic::catalog_ops::{
    build_mosaic_bounds_json, build_mosaic_info_geojson,
    extract_geoparquet_register_spec, query_mosaic_point_assets, query_mosaic_tile_assets,
    resolve_catalog_from_register_spec, resolve_geoparquet_catalog_cached,
    resolve_mosaic_bbox_grid, resolve_mosaic_feature_grid, validate_catalog_name,
    validate_dynamic_mosaic_tile_urls, validate_mosaicjson_bytes,
};
use cogzilla_tiler::{DatasetReader, PointOpts};

/// Build base TileJSON 3.0.0 object for a mosaic.
fn build_mosaic_tilejson(
    doc_version: &str,
    bounds: [f64; 4],
    minzoom: u8,
    maxzoom: u8,
) -> serde_json::Value {
    serde_json::json!({
        "tilejson": "3.0.0",
        "version": doc_version,
        "scheme": "xyz",
        "tiles": [],
        "minzoom": minzoom,
        "maxzoom": maxzoom,
        "bounds": bounds,
        "center": [0.5 * (bounds[0] + bounds[2]), 0.5 * (bounds[1] + bounds[3]), minzoom],
        "raster_layers": {},
    })
}


fn has_json_content_type(headers: &hyper::HeaderMap) -> bool {
    headers
        .get(hyper::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.split(';').next())
        .map(str::trim)
        .is_some_and(|mt| mt.eq_ignore_ascii_case("application/json"))
}

pub(super) async fn handle_register<B>(engine: &TileEngine, forwarded_prefix: &str, req: Request<B>) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    if let Some(resp) = crate::http::dispatch::check_admin_auth(req.headers(), engine.admin_token()) {
        return resp;
    }
    if !has_json_content_type(req.headers()) {
        return json_error_resp(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Content-Type must be application/json",
        );
    }
    let body_bytes = match read_limited_body(req.into_body()).await {
        Ok(b) => b,
        Err(e) => return error_to_http_response(&e),
    };
    let spec: serde_json::Value = match serde_json::from_slice(&body_bytes) {
        Ok(v) => v,
        Err(e) => return error_to_http_response(&EngineError::BadRequest(format!("invalid JSON body: {e}"))),
    };
    let name = match validate_catalog_name(&spec) {
        Ok(n) => n,
        Err(e) => return error_to_http_response(&e),
    };
    if engine.is_startup_mosaic(&name) && !engine.allow_overwrite_startup_mosaics() {
        return json_error_resp(
            StatusCode::FORBIDDEN,
            &format!("mosaic catalog '{name}' is protected (registered at startup)"),
        );
    }
    let gp_source = extract_geoparquet_register_spec(&spec);
    let catalog = if let Some((ref gp_url, ref opts)) = gp_source {
        let cat = match resolve_geoparquet_catalog_cached(
            &engine.geoparquet_cache,
            &engine.store,
            gp_url,
            opts.clone(),
        )
        .await
        {
            Ok(c) => c as Arc<dyn cogzilla_tiler::deps::catalog::catalog::SceneCatalog>,
            Err(e) => return error_to_http_response(&e),
        };
        if cat.is_empty() {
            return error_to_http_response(&EngineError::BadRequest(
                "catalog contains no scenes".into(),
            ));
        }
        cat
    } else {
        match resolve_catalog_from_register_spec(&engine.store, &spec).await {
            Ok(c) => c,
            Err(e) => return error_to_http_response(&e),
        }
    };
    let (count, bounds) = (catalog.len(), catalog.bounds_wgs84());
    let approx_bytes = (body_bytes.len() as u64)
        .max((count as u64).saturating_mul(256))
        .max(1);
    let register_res = match gp_source {
        Some((gp_url, opts)) => engine.register_dynamic_geoparquet_catalog(
            name.clone(),
            gp_url,
            opts,
            catalog,
            approx_bytes,
        ),
        None => engine.register_dynamic_catalog(name.clone(), catalog, approx_bytes),
    };
    let replaced = match register_res {
        Ok(replaced) => replaced,
        Err(RegisterCatalogError::StartupProtected) => {
            return json_error_resp(
                StatusCode::FORBIDDEN,
                &format!("mosaic catalog '{name}' is protected (registered at startup)"),
            );
        }
        Err(RegisterCatalogError::MaxCatalogsReached { limit }) => {
            return json_error_resp(
                StatusCode::BAD_REQUEST,
                &format!("maximum registered mosaic catalogs ({limit}) reached"),
            );
        }
        Err(RegisterCatalogError::MemoryBudgetExceeded { requested_bytes, current_bytes, max_bytes }) => {
            return json_error_resp(
                StatusCode::INSUFFICIENT_STORAGE,
                &format!(
                    "registered mosaic catalog memory budget exceeded ({requested_bytes} bytes requested, {current_bytes}/{max_bytes} bytes used)"
                ),
            );
        }
    };
    if replaced {
        engine.tile_cache.clear();
    }
    let mut resp = plain_resp(
        StatusCode::OK,
        Bytes::from(build_register_response_json(&name, count, bounds, forwarded_prefix).to_string()),
        "application/json",
    );
    resp.headers_mut().insert(
        hyper::header::CACHE_CONTROL,
        hyper::header::HeaderValue::from_static("no-store"),
    );
    resp
}

pub(super) fn handle_delete(engine: &TileEngine, name: &str, headers: &hyper::HeaderMap) -> Resp {
    if let Some(resp) = crate::http::dispatch::check_admin_auth(headers, engine.admin_token()) {
        return resp;
    }
    match engine.unregister_dynamic_catalog(name) {
        Ok(true) => {
            let body = serde_json::json!({ "name": name, "deleted": true }).to_string();
            let mut resp = plain_resp(StatusCode::OK, Bytes::from(body), "application/json");
            resp.headers_mut().insert(
                hyper::header::CACHE_CONTROL,
                hyper::header::HeaderValue::from_static("no-store"),
            );
            resp
        }
        Ok(false) => json_error_resp(StatusCode::NOT_FOUND, &format!("mosaic catalog '{name}'")),
        Err(RegisterCatalogError::StartupProtected) => json_error_resp(
            StatusCode::FORBIDDEN,
            &format!("mosaic catalog '{name}' is protected (registered at startup)"),
        ),
        Err(
            RegisterCatalogError::MaxCatalogsReached { .. }
            | RegisterCatalogError::MemoryBudgetExceeded { .. },
        ) => unreachable!("unregister_dynamic_catalog only returns StartupProtected on Err"),
    }
}

pub(super) async fn handle_dynamic_mosaic_tiles(
    engine: &Arc<TileEngine>, segs: &[&str], pq: &ParsedQuery, path: &str, raw_query: &str, if_none_match: Option<&str>,
) -> Resp {
    let parsed = match segs {
        ["mosaic", "tiles", tms, zs, xs, ys] => Some((*tms, *zs, *xs, *ys)),
        ["mosaic", "tiles", zs, xs, ys] => Some(("WebMercatorQuad", *zs, *xs, *ys)),
        _ => None,
    }.map(|(tms, zs, xs, ys)| (tms, zs, xs, ys, parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys)));
    if pq.urls.len() == 1 && cogzilla_tiler::deps::catalog::geoparquet::is_geoparquet_catalog_uri(&pq.urls[0])
        && let Some((tms, zs, xs, ys, Some(_), Some(_), Some(_))) = parsed
    {
        return tiles::render_mosaic_endpoint_tile(
            engine,
            &MosaicEndpoint::StatelessGeoParquet { url: pq.urls[0].clone() },
            &tiles::MosaicTileReq { tms, zs, xs, ys, path, raw_query, last_seg: segs.last().copied(), if_none_match },
            pq,
        ).await;
    }
    let Some(("WebMercatorQuad", _, _, _, Some(z), Some(x), Some((y, sc, ext)))) = parsed else {
        return to_http_response(engine, Err(EngineError::BadRequest("invalid /mosaic/tiles coordinate path".into())), if_none_match);
    };
    if let Err(e) = validate_dynamic_mosaic_tile_urls(z, &pq.urls) { return to_http_response(engine, Err(e), if_none_match); }
    if let Err(e) = ensure_sources_fresh_for_cache(engine, &pq.urls, pq.dem_url.as_deref()).await
        && !matches!(e.root(), cogzilla_tiler::deps::io::IoError::Fs(io) if io.kind() == std::io::ErrorKind::NotFound)
    {
        return to_http_response(engine, Err(EngineError::Io(e)), if_none_match);
    }

    let cached = engine.tile_cache.get_or_render_with_headers(format!("{path}?{raw_query}"), || async {
        let first_cog = open_first_mosaic_cog(engine, &pq.urls).await?;
        let (db, mut st) = (data_band_count(first_cog.index.full_res()), first_cog.index.full_res().sample_type);
        let (mut treq, ct) = build_tile_request(Some(engine), pq, &TileRequestParams { tile: TileCoord { z, x, y }, scale_opt: sc, ext_opt: ext, default_bands: db, sample_type: st }, false, Some(&first_cog))?;
        validate_mosaic_tile_params(pq, treq.tile_size)?;
        let may_need_u16_png = ct == "image/png"
            && !pq.unscale
            && pq.rescale.is_empty()
            && !pq.colormap_explicit
            && pq.custom_colormap_json.is_none()
            && pq.color_formula.is_none()
            && pq.algorithm.is_none()
            && pq.expr_raw.is_none();
        if pq.urls.len() > 1
            && pq.pixel_selection != cogzilla_tiler::deps::kernel::pixel_selection::Selection::First
            && (matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy)
                || ct == crate::http::format::GEOTIFF_CONTENT_TYPE
                || may_need_u16_png)
        {
            let uris: Vec<String> = pq.urls.iter().skip(1).take(63).cloned().collect();
            st = cogzilla_tiler::mosaic::render_ops::prescan_widest_sample_type(
                &engine.tiler,
                uris,
                Some(st),
            )
            .await
            .unwrap_or(st);
        }
        if matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy)
            || ct == crate::http::format::GEOTIFF_CONTENT_TYPE
        {
            treq.format = geotiff_render_format(treq.format, ct, pq, Some(&first_cog), &treq.style, st, true);
        }
        let auto_fmt = ext.is_none() && pq.format_param.is_none();
        if auto_fmt {
            treq.format = OutputFormat::RawRgba;
        } else if wants_u16_png(treq.format, ct, pq, Some(&first_cog), &treq.style, st) {
            treq.format = OutputFormat::RawF32;
        }
        let (ts, fmt) = (treq.tile_size, treq.format);
        let (out_dim, buf_bbox) = ((ts as f32 + 2.0 * pq.buffer).round() as u32, web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, ts));
        let mut failed = Vec::new();
        let b = render_mosaic_tile_styled(engine, &pq.urls, treq, pq, first_cog.index.color_map.is_some(), &mut failed).await?;
        let mut extra_headers = TileHeaders::new();
        extra_headers.push_failed_assets(&failed);
        let ok_assets: Vec<String> = pq.urls.iter().filter(|a| !failed.contains(a)).cloned().collect();
        extra_headers.push_assets(&ok_assets);
        let geotiff_nodata = crate::http::ogc::resolve_geotiff_nodata(pq, Some(&first_cog));
        let (data, out_ct) = finalize_image_output_with_nodata(b, ct, fmt, auto_fmt, out_dim, out_dim, buf_bbox, 3857, pq.jpeg_quality, pq.return_mask, geotiff_nodata.as_deref(), pq.geotiff_write_options());
        Ok((mosaic_array_in_its_type(engine, array_asked(pq, segs.last()), &pq.urls, pq.pixel_selection, data).await, out_ct, extra_headers))
    }).await;

    let extra_headers = cached.as_ref().ok().map(|t| (Arc::clone(&t.extra_headers), t.has_failed_assets()));
    let mut resp = to_http_response_cached(engine, cached, if_none_match);
    if let Some((extra, has_failed)) = extra_headers {
        attach_cached_headers(&mut resp, &extra, has_failed);
    }
    attach_tile_geo_headers(&mut resp, "WebMercatorQuad", z, x, y, sc, pq);
    resp
}

pub(super) async fn handle_validate<B>(req: Request<B>) -> Result<(Bytes, &'static str), EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let raw = validate_mosaicjson_bytes(&read_limited_body(req.into_body()).await?)?;
    Ok((Bytes::from(strip_null_object_fields(raw).to_string()), "application/json"))
}

struct MosaicCompositeReq<'a> {
    out_bbox: [f64; 4],
    dst_crs: &'a cogzilla_tiler::deps::proj::CrsModel,
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    mask: Option<&'a PolygonMask>,
    ext: &'a str,
    last_seg: Option<&'a str>,
}

async fn composite_and_attach(
    engine: &TileEngine,
    scenes: &[Vec<String>],
    req: &MosaicCompositeReq<'_>,
    pq: &ParsedQuery,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
    x_assets: &mut Vec<String>,
) -> Result<(Bytes, &'static str), EngineError> {
    let MosaicCompositeReq { out_bbox, dst_crs, dst_epsg, out_w, out_h, mask, ext, last_seg } = *req;
    let (fmt, ct) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality)?;
    let (data, used, _failed) = render_mosaic_scenes_bbox_composite(
        engine,
        scenes,
        &MosaicCompositeTarget { bbox: out_bbox, dst_crs, out_w, out_h, poly_mask: mask, fmt, ct, epsg: dst_epsg },
        pq,
    ).await?;
    let data = mosaic_array_in_its_type(engine, array_asked(pq, last_seg.as_ref()), &used, pq.pixel_selection, data).await;
    *x_assets = used;
    *geo_meta = Some((out_bbox, Some(dst_epsg), false));
    Ok((data, ct))
}

#[derive(Debug, Clone, Copy)]
pub(super) struct MosaicFeaturePath<'a> {
    pub(super) dims_ext_opt: Option<&'a str>,
    pub(super) feat_ext_opt: Option<&'a str>,
    pub(super) last_seg: Option<&'a str>,
}

pub(super) async fn handle_mosaic_feature<B>(
    engine: &TileEngine, endpoint: &MosaicEndpoint, pq: &ParsedQuery, path: &MosaicFeaturePath<'_>,
    req: Request<B>, geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>, x_assets: &mut Vec<String>,
) -> Result<(Bytes, &'static str), EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let (explicit_dims, ext_opt) = parse_dims_and_ext(path.dims_ext_opt, path.feat_ext_opt)?;
    let mosaic = endpoint.resolve(engine).await?;
    let geojson: serde_json::Value = serde_json::from_slice(&read_limited_body(req.into_body()).await?).map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    let (mask, bbox) = PolygonMask::from_geojson_in_crs(&geojson, pq.coord_crs.as_ref())?;
    let (_, scenes) = query_scenes_wgs84(&mosaic, bbox, pq, None).await?;
    let (dst_crs, dst_epsg, out_bbox, out_w, out_h) = resolve_mosaic_feature_grid(&mask, bbox, resolve_bbox_dst_crs(pq), pq.coord_crs_epsg, explicit_dims, pq.max_size, pq.width, pq.height)?;
    composite_and_attach(
        engine,
        &scenes,
        &MosaicCompositeReq { out_bbox, dst_crs: &dst_crs, dst_epsg, out_w, out_h, mask: pq.shape_mask.then_some(&mask), ext: ext_opt.or(pq.format_param.as_deref()).unwrap_or("png"), last_seg: path.last_seg },
        pq, geo_meta, x_assets,
    ).await
}

#[derive(Debug, Clone, Copy)]
struct MosaicBboxPath<'a> {
    bbox_seg: &'a str,
    dims_ext_opt: Option<&'a str>,
    last_seg: Option<&'a str>,
}

async fn handle_mosaic_bbox(
    engine: &TileEngine, endpoint: &MosaicEndpoint, pq: &ParsedQuery, path: &MosaicBboxPath<'_>,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>, x_assets: &mut Vec<String>,
) -> Result<(Bytes, &'static str), EngineError> {
    let Some((raw_bbox, bbox_ext)) = parse_bbox4(path.bbox_seg) else { return Err(EngineError::BadRequest("invalid bbox".into())); };
    let (bbox, (explicit_dims, ext_opt)) = (resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?, parse_dims_and_ext(path.dims_ext_opt, bbox_ext)?);
    let (mosaic, wgs_bbox) = (endpoint.resolve(engine).await?, bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?);
    let (_, scenes) = query_scenes_wgs84(&mosaic, wgs_bbox, pq, None).await?;
    let (dst_crs, dst_epsg, out_bbox, out_w, out_h) = resolve_mosaic_bbox_grid(bbox, wgs_bbox, resolve_bbox_dst_crs(pq), pq.coord_crs_epsg, pq.coord_crs_3857, explicit_dims, pq.max_size, pq.width, pq.height)?;
    composite_and_attach(
        engine,
        &scenes,
        &MosaicCompositeReq { out_bbox, dst_crs: &dst_crs, dst_epsg, out_w, out_h, mask: None, ext: ext_opt.or(pq.format_param.as_deref()).unwrap_or("png"), last_seg: path.last_seg },
        pq, geo_meta, x_assets,
    ).await
}

async fn handle_tile_assets(engine: &TileEngine, endpoint: &MosaicEndpoint, pq: &ParsedQuery, tms: &str, (zs, xs, ys): (&str, &str, &str)) -> Result<(Bytes, &'static str), EngineError> {
    let mosaic = endpoint.resolve(engine).await?;
    let (Some(z), Some(x), Some(y)) = (parse_u8_like(zs), parse_u32_like(xs), parse_u32_like(ys)) else { return Err(EngineError::BadRequest("invalid z/x/y tile coord".into())); };
    Ok((Bytes::from(serde_json::json!(query_mosaic_tile_assets(&mosaic, tms, z, x, y, pq.buffer, 256, &filter_params_from_pq(pq)).await?).to_string()), "application/json"))
}

pub(super) async fn handle_mosaic_get(
    ctx: crate::http::RequestCtx<'_>, endpoint: &MosaicEndpoint, sub: &[&str], pq: &ParsedQuery,
    last_seg: Option<&str>, geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>, x_assets: &mut Vec<String>,
) -> Result<(Bytes, &'static str), EngineError> {
    let crate::http::RequestCtx { engine, path, raw_query, host, forwarded_prefix, .. } = ctx;
    let prefix = endpoint.prefix();
    match sub {
        [] => match endpoint.resolve(engine).await? {
            ResolvedMosaic::MosaicJson(mj) => Ok((Bytes::from(strip_null_object_fields(mj.raw_json.clone()).to_string()), "application/json")),
            ResolvedMosaic::Catalog { catalog } => Ok((Bytes::from(catalog.info_json().to_string()), "application/json")),
        },
        ["viewer"] | [_, "map.html"] | ["map.html"] => {
            let tms = if sub.len() == 2 { sub[0] } else { "WebMercatorQuad" };
            if let MosaicEndpoint::NamedCatalog { ref name } = *endpoint && engine.get_catalog(name).is_none() {
                return Err(EngineError::NotFound(format!("mosaic catalog '{name}'")));
            }
            Ok((Bytes::from(build_map_html(&format!("{forwarded_prefix}/{prefix}/{tms}/tilejson.json?{raw_query}"))), "text/html; charset=utf-8"))
        }
        ["info"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let mut info = mosaic.info_json();
            if let Some(b) = mosaic.bounds_wgs84() { apply_info_bounds_crs(&mut info, b, pq.bounds_crs.as_ref())?; }
            Ok((Bytes::from(info.to_string()), "application/json"))
        }
        ["info.geojson"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let reader = mosaic_reader(engine, &mosaic, pq);
            let (mut props, b) = (mosaic.info_json(), reader.info().bounds_wgs84);
            apply_info_bounds_crs(&mut props, b, pq.bounds_crs.as_ref())?;
            Ok((Bytes::from(build_mosaic_info_geojson(b, props).to_string()), "application/geo+json"))
        }
        ["assets"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let wgs_bbox = match pq.bbox_param {
                Some(b) => bbox_to_wgs84(resolve_input_bbox(b, pq.coord_crs.as_ref())?, pq.coord_crs.as_ref())?,
                None => mosaic_reader(engine, &mosaic, pq).info().bounds_wgs84,
            };
            let mut params = filter_params_from_pq(pq);
            params.allow_coverage_pruning = false;
            let (_, grouped) = cogzilla_tiler::mosaic::catalog_ops::query_scenes_wgs84(&mosaic, wgs_bbox, &params, None).await?;
            Ok((Bytes::from(serde_json::json!(flatten_grouped_hrefs(&grouped)).to_string()), "application/json"))
        }
        ["bounds"] => Ok((Bytes::from(build_mosaic_bounds_json(&endpoint.resolve(engine).await?, pq.bounds_crs.as_ref().map(|(c, epsg)| (c, *epsg)))?.to_string()), "application/json")),
        ["bbox", bbox_seg] => handle_mosaic_bbox(engine, endpoint, pq, &MosaicBboxPath { bbox_seg, dims_ext_opt: None, last_seg }, geo_meta, x_assets).await,
        ["bbox", bbox_seg, "assets"] => {
            let Some((raw_bbox, _)) = parse_bbox4(bbox_seg) else { return Err(EngineError::BadRequest("invalid bbox".into())); };
            let (mosaic, wgs_bbox) = (endpoint.resolve(engine).await?, bbox_to_wgs84(resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?, pq.coord_crs.as_ref())?);
            let mut params = filter_params_from_pq(pq);
            params.allow_coverage_pruning = false;
            let (_, grouped) = cogzilla_tiler::mosaic::catalog_ops::query_scenes_wgs84(&mosaic, wgs_bbox, &params, None).await?;
            Ok((Bytes::from(serde_json::json!(flatten_grouped_hrefs(&grouped)).to_string()), "application/json"))
        }
        ["bbox", bbox_seg, dims_ext] => handle_mosaic_bbox(engine, endpoint, pq, &MosaicBboxPath { bbox_seg, dims_ext_opt: Some(dims_ext), last_seg }, geo_meta, x_assets).await,
        ["tiles"] => Ok((Bytes::from(build_ogc_tilesets_list(host, forwarded_prefix, &prefix, raw_query, endpoint.resolve_optional(engine).await?.and_then(|m| m.bounds_wgs84())).to_string()), "application/json")),
        ["tiles", tms] => {
            let tms_def = cogzilla_tiler::deps::tms::lookup_tms(tms).ok_or_else(|| EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
            let (bounds, minz, maxz) = match endpoint.resolve_optional(engine).await? {
                Some(m) => {
                    let info = mosaic_reader(engine, &m, pq).info();
                    (m.bounds_wgs84(), pq.minzoom.or(Some(info.minzoom)), pq.maxzoom.or(Some(info.maxzoom)))
                }
                None => (None, pq.minzoom, pq.maxzoom),
            };
            Ok((
                Bytes::from(
                    build_ogc_tileset_json(&OgcTilesetParams {
                        host,
                        forwarded_prefix,
                        route_prefix: &prefix,
                        tms_def,
                        raw_query,
                        bounds,
                        minzoom: minz,
                        maxzoom: maxz,
                    })
                    .to_string(),
                ),
                "application/json",
            ))
        }
        ["point", coord] => {
            let mosaic = endpoint.resolve(engine).await?;
            let Some((x, y)) = parse_point_coord(coord) else { return Err(EngineError::BadRequest(format!("expected /{prefix}/point/{{lon}},{{lat}}"))); };
            let (lon, lat) = coord_to_lonlat(x, y, pq.coord_crs.as_ref())?;
            let (mx, my) = if pq.coord_crs_3857 { (x, y) } else { lonlat_deg_to_mercator(lon, lat) };
            let eff_pq = prepare_mosaic_pq(pq)?;
            let reader = mosaic_reader(engine, &mosaic, &eff_pq);
            let opts = PointOpts { unscale: pq.unscale, nodata_override: pq.nodata, ortho: cogzilla_tiler::ortho::OrthoOptions::default() };
            let raw_pts = reader.point_assets(lon, lat, mx, my, &opts).await?;
            let mut assets_out = Vec::with_capacity(raw_pts.len());
            for ap in raw_pts {
                let mut pt = serde_json::json!({
                    "values": ap.values,
                    "band_names": ap.band_names,
                    "band_descriptions": ap.band_descriptions,
                });
                apply_point_filters(&mut pt, eff_pq.expr_raw.as_deref(), &pq.bidx)?;
                let vals = pt["values"].clone();
                let names = pt["band_names"].clone();
                let descs = pt.get("band_descriptions").cloned().unwrap_or_else(|| names.clone());
                assets_out.push(serde_json::json!({
                    "name": ap.name,
                    "values": vals,
                    "band_names": names,
                    "band_descriptions": descs,
                }));
            }
            let body = serde_json::json!({ "coordinates": [x, y], "assets": assets_out });
            Ok((Bytes::from(body.to_string()), "application/json"))
        }
        ["point", coord, "assets"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let Some((x, y)) = parse_point_coord(coord) else { return Err(EngineError::BadRequest(format!("expected /{prefix}/point/{{lon}},{{lat}}/assets"))); };
            let (lon, lat) = coord_to_lonlat(x, y, pq.coord_crs.as_ref())?;
            Ok((Bytes::from(serde_json::json!(query_mosaic_point_assets(&mosaic, lon, lat, &filter_params_from_pq(pq)).await?).to_string()), "application/json"))
        }
        [_, "WMTSCapabilities.xml"] | ["WMTSCapabilities.xml"] => {
            let explicit_tms = (sub.len() == 2).then_some(sub[0]);
            if let Some(tms) = explicit_tms && cogzilla_tiler::deps::tms::lookup_tms(tms).is_none() { return Err(EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'"))); }
            let mosaic = endpoint.resolve(engine).await?;
            let reader = mosaic_reader(engine, &mosaic, pq);
            let info = reader.info();
            let (bounds, (minz, maxz)) = (info.bounds_wgs84, resolve_zoom_range(info.minzoom, info.maxzoom, pq.minzoom, pq.maxzoom));
            let (fmt, scale, tile_q, title) = (pq.tile_format.as_deref().unwrap_or("png"), pq.tile_scale.unwrap_or(1), filter_tile_template_query(raw_query), endpoint.wmts_title());
            let xml = if let Some(tms) = explicit_tms {
                crate::http::dataset::serve_dataset_wmts_with_zooms(
                    &reader,
                    &crate::http::dataset::DatasetWmtsRequest {
                        host,
                        prefix: &prefix,
                        tms_id: tms,
                        layer_title: title,
                        minzoom: Some(minz),
                        maxzoom: Some(maxz),
                        tile_format: fmt,
                        tile_scale: scale,
                        tile_query: &tile_q,
                        capabilities_query: raw_query,
                        use_epsg: pq.use_epsg,
                    },
                )
            } else {
                let entries: Vec<(&str, u8, u8)> = cogzilla_tiler::deps::tms::ALL_TMS.iter().map(|t| (t.id, minz, maxz)).collect();
                build_wmts_capabilities_multi(
                    &entries,
                    None,
                    &WmtsParams {
                        host,
                        family: &prefix,
                        title,
                        bounds,
                        tile_format: fmt,
                        tile_scale: scale,
                        tile_query: &tile_q,
                        capabilities_query: raw_query,
                        use_epsg: pq.use_epsg,
                    },
                )
            };
            Ok((Bytes::from(xml), "application/xml"))
        }
        [_, "tilejson.json"] | ["tilejson.json"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let info = mosaic_reader(engine, &mosaic, pq).info();
            let mut tj = build_mosaic_tilejson(mosaic.doc_version(), info.bounds_wgs84, info.minzoom, info.maxzoom);
            apply_tilejson_overrides(&mut tj, pq, host, &prefix, if sub.len() == 2 { sub[0] } else { "WebMercatorQuad" }, raw_query);
            Ok((Bytes::from(tj.to_string()), "application/json"))
        }
        ["tiles", tms, zs, xs, ys, "assets"] => handle_tile_assets(engine, endpoint, pq, tms, (zs, xs, ys)).await,
        ["tiles", zs, xs, ys, "assets"] | [zs, xs, ys, "assets"] => handle_tile_assets(engine, endpoint, pq, "WebMercatorQuad", (zs, xs, ys)).await,
        _ => Err(EngineError::NotFound(path.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::handle_bytes_request;
    use cogzilla_tiler::deps::catalog::catalog::MosaicJsonCatalog;
    use hyper::Method;
    use hyper::header::{AUTHORIZATION, CONTENT_TYPE, WWW_AUTHENTICATE};

    fn sample_mosaic_payload(name: &str) -> Bytes {
        Bytes::from(
            serde_json::json!({
                "name": name,
                "catalog": {
                    "mosaicjson": "0.0.3",
                    "version": "1.0.0",
                    "minzoom": 0,
                    "maxzoom": 4,
                    "quadkey_zoom": 0,
                    "bounds": [-180.0, -85.0, 180.0, 85.0],
                    "tiles": { "0": ["https://example.com/a.tif"] }
                }
            })
            .to_string(),
        )
    }

    fn dummy_startup_catalog() -> Arc<dyn cogzilla_tiler::deps::catalog::catalog::SceneCatalog> {
        Arc::new(
            MosaicJsonCatalog::from_json_str(
                r#"{"mosaicjson":"0.0.2","version":"1.0.0","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"bounds":[-180,-85,180,85],"tiles":{"0":["https://example.com/startup.tif"]}}"#,
            )
            .expect("valid startup MosaicJSON"),
        )
    }

    async fn send_req(
        engine: &Arc<TileEngine>,
        method: Method,
        uri: &str,
        headers: &[(&str, &str)],
        body: Bytes,
    ) -> (StatusCode, hyper::HeaderMap, Bytes) {
        let mut builder = Request::builder().method(method).uri(uri);
        for &(k, v) in headers {
            builder = builder.header(k, v);
        }
        let req = builder.body(body).unwrap();
        let resp = handle_bytes_request(Arc::clone(engine), req).await;
        let status = resp.status();
        let hdrs = resp.headers().clone();
        let bytes = resp.into_body();
        (status, hdrs, bytes)
    }

    #[tokio::test]
    async fn mosaic_register_and_delete_enforce_admin_token_and_json_content_type() {
        let engine = Arc::new(
            TileEngine::new(1024 * 1024).with_admin_token(Some("s3cr3t".into())),
        );

        // 1. Missing token -> 401 Unauthorized.
        let (st, hdrs, _) = send_req(
            &engine,
            Method::POST,
            "/mosaic/register",
            &[("content-type", "application/json")],
            sample_mosaic_payload("m1"),
        )
        .await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        assert_eq!(hdrs.get(WWW_AUTHENTICATE).unwrap(), "Bearer");
        assert!(engine.get_catalog("m1").is_none());

        // 2. Wrong token -> 401 Unauthorized.
        let (st, _, _) = send_req(
            &engine,
            Method::POST,
            "/mosaic/register",
            &[
                ("authorization", "Bearer wrong"),
                ("content-type", "application/json"),
            ],
            sample_mosaic_payload("m1"),
        )
        .await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);

        // 3. Valid token + text/plain (CSRF simple request) -> 415 Unsupported Media Type.
        let (st, _, _) = send_req(
            &engine,
            Method::POST,
            "/mosaic/register",
            &[
                ("authorization", "Bearer s3cr3t"),
                ("content-type", "text/plain"),
            ],
            sample_mosaic_payload("m1"),
        )
        .await;
        assert_eq!(st, StatusCode::UNSUPPORTED_MEDIA_TYPE);
        assert!(engine.get_catalog("m1").is_none());

        // 4. Valid token + missing Content-Type -> 415 Unsupported Media Type.
        let (st, _, _) = send_req(
            &engine,
            Method::POST,
            "/mosaic/register",
            &[("authorization", "Bearer s3cr3t")],
            sample_mosaic_payload("m1"),
        )
        .await;
        assert_eq!(st, StatusCode::UNSUPPORTED_MEDIA_TYPE);

        // 5. Valid Bearer token + application/json -> 200 OK.
        let (st, _, body) = send_req(
            &engine,
            Method::POST,
            "/mosaic/register",
            &[
                (AUTHORIZATION.as_str(), "Bearer s3cr3t"),
                (CONTENT_TYPE.as_str(), "application/json"),
            ],
            sample_mosaic_payload("m1"),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "body: {}", String::from_utf8_lossy(&body));
        assert!(engine.get_catalog("m1").is_some());

        // 6. Valid X-Admin-Token + application/json; charset=utf-8 -> 200 OK.
        let (st, _, _) = send_req(
            &engine,
            Method::POST,
            "/mosaic/register",
            &[
                ("x-admin-token", "s3cr3t"),
                ("content-type", "application/json; charset=utf-8"),
            ],
            sample_mosaic_payload("m2"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(engine.get_catalog("m2").is_some());

        // 7. DELETE without token -> 401 Unauthorized (catalog stays).
        let (st, _, _) = send_req(&engine, Method::DELETE, "/mosaic/m1", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        assert!(engine.get_catalog("m1").is_some());

        // 8. DELETE with valid token -> 200 OK, catalog removed; second DELETE -> 404.
        let (st, _, _) = send_req(
            &engine,
            Method::DELETE,
            "/mosaic/m1",
            &[("x-admin-token", "s3cr3t")],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(engine.get_catalog("m1").is_none());

        let (st, _, _) = send_req(
            &engine,
            Method::DELETE,
            "/mosaic/m1",
            &[("x-admin-token", "s3cr3t")],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn startup_mosaic_is_protected_unless_explicitly_opted_in() {
        let engine = Arc::new(TileEngine::new(1024 * 1024));
        engine.register_catalog("boot_cat", dummy_startup_catalog());
        assert!(engine.is_startup_mosaic("boot_cat"));

        // Overwrite attempt over HTTP -> 403 Forbidden.
        let (st, _, _) = send_req(
            &engine,
            Method::POST,
            "/mosaic/register",
            &[("content-type", "application/json")],
            sample_mosaic_payload("boot_cat"),
        )
        .await;
        assert_eq!(st, StatusCode::FORBIDDEN);

        // Delete attempt over HTTP -> 403 Forbidden, catalog remains intact.
        let (st, _, _) =
            send_req(&engine, Method::DELETE, "/mosaic/boot_cat", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::FORBIDDEN);
        assert!(engine.get_catalog("boot_cat").is_some());

        // Opt-in engine allows overwriting and deleting startup catalogs.
        let opt_in = Arc::new(
            TileEngine::new(1024 * 1024).with_allow_overwrite_startup_mosaics(true),
        );
        opt_in.register_catalog("boot_cat", dummy_startup_catalog());

        let (st, _, _) = send_req(
            &opt_in,
            Method::POST,
            "/mosaic/register",
            &[("content-type", "application/json")],
            sample_mosaic_payload("boot_cat"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);

        let (st, _, _) =
            send_req(&opt_in, Method::DELETE, "/mosaic/boot_cat", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::OK);
        assert!(opt_in.get_catalog("boot_cat").is_none());
    }

    #[tokio::test]
    async fn registering_new_mosaic_preserves_tile_cache_while_replace_clears_it() {
        let engine = Arc::new(TileEngine::with_store_and_tile_cache(
            Arc::new(cogzilla_tiler::deps::io::CogStore::new(1024 * 1024)),
            1024 * 1024,
        ));
        engine.tile_cache.insert(
            "/cog/tiles/WebMercatorQuad/0/0/0.png?url=a.tif".into(),
            Bytes::from_static(b"cached-tile"),
            "image/png",
        );
        assert!(engine.tile_cache.get("/cog/tiles/WebMercatorQuad/0/0/0.png?url=a.tif").is_some());

        // Registering a brand-new mosaic must NOT flush tile_cache.
        let (st, _, _) = send_req(
            &engine,
            Method::POST,
            "/mosaic/register",
            &[("content-type", "application/json")],
            sample_mosaic_payload("fresh_cat"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(
            engine
                .tile_cache
                .get("/cog/tiles/WebMercatorQuad/0/0/0.png?url=a.tif")
                .is_some(),
            "registering a new mosaic must not wipe existing tile_cache entries"
        );

        // Replacing an existing dynamic mosaic clears tile_cache to avoid serving stale tiles.
        let (st, _, _) = send_req(
            &engine,
            Method::POST,
            "/mosaic/register",
            &[("content-type", "application/json")],
            sample_mosaic_payload("fresh_cat"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(
            engine
                .tile_cache
                .get("/cog/tiles/WebMercatorQuad/0/0/0.png?url=a.tif")
                .is_none(),
            "replacing an existing mosaic should invalidate cached tiles"
        );
    }

    #[tokio::test]
    async fn dynamic_mosaic_registry_enforces_byte_budget_and_reclaims_on_delete() {
        let payload = sample_mosaic_payload("cat_a");
        let budget = (payload.len() as u64).max(256) + 128;
        let engine = Arc::new(
            TileEngine::new(1024 * 1024).with_max_registered_mosaic_bytes(budget),
        );

        // First registration fits within budget.
        let (st, _, _) = send_req(
            &engine,
            Method::POST,
            "/mosaic/register",
            &[("content-type", "application/json")],
            payload,
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let used = engine.registered_mosaic_bytes();
        assert!(used > 0 && used <= budget);

        // Second distinct catalog pushes total over budget -> 507 Insufficient Storage.
        let (st, _, _) = send_req(
            &engine,
            Method::POST,
            "/mosaic/register",
            &[("content-type", "application/json")],
            sample_mosaic_payload("cat_b"),
        )
        .await;
        assert_eq!(st, StatusCode::INSUFFICIENT_STORAGE);
        assert!(engine.get_catalog("cat_b").is_none());
        assert_eq!(engine.registered_mosaic_bytes(), used);

        // Replacing cat_a in place reuses its own budget slice -> 200 OK.
        let (st, _, _) = send_req(
            &engine,
            Method::POST,
            "/mosaic/register",
            &[("content-type", "application/json")],
            sample_mosaic_payload("cat_a"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(engine.registered_mosaic_bytes(), used);

        // Deleting cat_a frees its bytes so cat_b can now register.
        let (st, _, _) =
            send_req(&engine, Method::DELETE, "/mosaic/cat_a", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(engine.registered_mosaic_bytes(), 0);

        let (st, _, _) = send_req(
            &engine,
            Method::POST,
            "/mosaic/register",
            &[("content-type", "application/json")],
            sample_mosaic_payload("cat_b"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(engine.get_catalog("cat_b").is_some());
    }

    #[test]
    fn build_mosaic_tilejson_schema_and_fields() {
        let bounds = [-122.5, 37.5, -121.5, 38.5];
        let tj = build_mosaic_tilejson("1.2.3", bounds, 4, 14);

        assert_eq!(tj["tilejson"], "3.0.0");
        assert_eq!(tj["version"], "1.2.3");
        assert_eq!(tj["scheme"], "xyz");
        assert_eq!(tj["tiles"], serde_json::json!([]));
        assert_eq!(tj["minzoom"], 4);
        assert_eq!(tj["maxzoom"], 14);
        assert_eq!(tj["bounds"], serde_json::json!([-122.5, 37.5, -121.5, 38.5]));
        assert_eq!(tj["center"], serde_json::json!([-122.0, 38.0, 4]));
        assert_eq!(tj["raster_layers"], serde_json::json!({}));
    }

    #[test]
    fn build_mosaic_tilejson_center_uses_midpoint_and_minzoom() {
        let bounds = [-180.0, -85.0, 180.0, 85.0];
        let tj = build_mosaic_tilejson("0.0.1", bounds, 0, 22);

        assert_eq!(tj["tilejson"], "3.0.0");
        assert_eq!(tj["version"], "0.0.1");
        assert_eq!(tj["minzoom"], 0);
        assert_eq!(tj["maxzoom"], 22);
        assert_eq!(tj["center"], serde_json::json!([0.0, 0.0, 0]));

        let asym = build_mosaic_tilejson("2.0.0", [10.0, -20.0, 30.0, 40.0], 6, 12);
        assert_eq!(asym["center"], serde_json::json!([20.0, 10.0, 6]));
    }

    fn engine_with_demo_catalog() -> Arc<TileEngine> {
        let engine = Arc::new(TileEngine::new(1024 * 1024).with_trust_proxy_headers(true));
        let cat = Arc::new(
            MosaicJsonCatalog::from_json_str(
                r#"{"mosaicjson":"0.0.3","version":"1.0.0","minzoom":1,"maxzoom":6,"quadkey_zoom":0,"bounds":[-10.0,-5.0,10.0,5.0],"tiles":{"":["https://example.com/demo.tif"]}}"#,
            )
            .expect("valid demo MosaicJSON"),
        );
        engine.register_catalog("demo", cat);
        engine
    }

    #[test]
    fn has_json_content_type_handles_case_parameters_and_missing_headers() {
        let mut hdrs = hyper::HeaderMap::new();
        assert!(!has_json_content_type(&hdrs));

        hdrs.insert(CONTENT_TYPE, hyper::header::HeaderValue::from_static("application/json"));
        assert!(has_json_content_type(&hdrs));

        hdrs.insert(CONTENT_TYPE, hyper::header::HeaderValue::from_static("APPLICATION/JSON; charset=utf-8"));
        assert!(has_json_content_type(&hdrs));

        hdrs.insert(CONTENT_TYPE, hyper::header::HeaderValue::from_static("text/plain"));
        assert!(!has_json_content_type(&hdrs));
    }

    #[tokio::test]
    async fn register_validation_errors_and_response_shape() {
        let engine = Arc::new(TileEngine::new(1024 * 1024).with_trust_proxy_headers(true));

        // Invalid JSON body -> 400 Bad Request.
        let (st, _, _) = send_req(
            &engine,
            Method::POST,
            "/mosaic/register",
            &[("content-type", "application/json")],
            Bytes::from_static(b"{not-json"),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);

        // Missing or invalid catalog names -> 400 Bad Request.
        for bad_body in [
            serde_json::json!({}),
            serde_json::json!({"name": "../escape"}),
            serde_json::json!({"name": "register"}),
            serde_json::json!({"name": "tiles"}),
        ] {
            let (st, _, _) = send_req(
                &engine,
                Method::POST,
                "/mosaic/register",
                &[("content-type", "application/json")],
                Bytes::from(bad_body.to_string()),
            )
            .await;
            assert_eq!(st, StatusCode::BAD_REQUEST, "body={bad_body}");
        }

        // Valid registration respects X-Forwarded-Prefix when proxy headers are trusted.
        let (st, hdrs, body) = send_req(
            &engine,
            Method::POST,
            "/mosaic/register",
            &[
                ("content-type", "application/json"),
                ("x-forwarded-prefix", "/proxy"),
            ],
            sample_mosaic_payload("reg_ok"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "application/json");
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["name"], "reg_ok");
        assert!(v.to_string().contains("/proxy/mosaic/reg_ok"));

        // DELETE returns Cache-Control: no-store and deleted=true JSON body.
        let (st, hdrs, body) =
            send_req(&engine, Method::DELETE, "/mosaic/reg_ok", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(hdrs.get(hyper::header::CACHE_CONTROL).unwrap(), "no-store");
        let del: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(del, serde_json::json!({ "name": "reg_ok", "deleted": true }));
    }

    #[tokio::test]
    async fn validate_endpoint_accepts_valid_mosaicjson_and_rejects_invalid_payloads() {
        let engine = engine_with_demo_catalog();
        let valid_with_null = Bytes::from(
            serde_json::json!({
                "mosaicjson": "0.0.3",
                "name": null,
                "version": "1.0.0",
                "minzoom": 0,
                "maxzoom": 4,
                "quadkey_zoom": 0,
                "bounds": [-180.0, -85.0, 180.0, 85.0],
                "tiles": { "0": ["https://example.com/a.tif"] }
            })
            .to_string(),
        );

        for uri in ["/mosaicjson/validate", "/mosaic/demo/validate"] {
            let (st, hdrs, body) = send_req(
                &engine,
                Method::POST,
                uri,
                &[("content-type", "application/json")],
                valid_with_null.clone(),
            )
            .await;
            assert_eq!(st, StatusCode::OK, "uri={uri}");
            assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "application/json");
            let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(v["mosaicjson"], "0.0.3");
            assert!(v.get("name").is_none(), "null fields should be stripped");
        }

        // Invalid JSON -> 400.
        let (st, _, _) = send_req(
            &engine,
            Method::POST,
            "/mosaicjson/validate",
            &[("content-type", "application/json")],
            Bytes::from_static(b"not json"),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);

        // Missing required MosaicJSON fields -> 400.
        let (st, _, _) = send_req(
            &engine,
            Method::POST,
            "/mosaicjson/validate",
            &[("content-type", "application/json")],
            Bytes::from_static(br#"{"hello":"world"}"#),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);

        // GET /mosaicjson/validate -> 405 Method Not Allowed with Allow: POST.
        let (st, hdrs, _) = send_req(&engine, Method::GET, "/mosaicjson/validate", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(hdrs.get(hyper::header::ALLOW).unwrap(), "POST");
    }

    #[tokio::test]
    async fn info_root_and_info_geojson_routes_offline() {
        let engine = engine_with_demo_catalog();

        // Root catalog endpoint.
        let (st, hdrs, body) = send_req(&engine, Method::GET, "/mosaic/demo", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "application/json");
        let root: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(root["bounds"], serde_json::json!([-10.0, -5.0, 10.0, 5.0]));

        // /info default WGS84.
        let (st, _, body) = send_req(&engine, Method::GET, "/mosaic/demo/info", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::OK);
        let info: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(info["minzoom"], 1);
        assert_eq!(info["maxzoom"], 6);
        assert_eq!(info["bounds"], serde_json::json!([-10.0, -5.0, 10.0, 5.0]));

        // /info with crs=EPSG:3857 reprojects bounds.
        let (st, _, body) = send_req(
            &engine,
            Method::GET,
            "/mosaic/demo/info?crs=EPSG:3857",
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let info_3857: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let b = info_3857["bounds"].as_array().unwrap();
        assert!(b[0].as_f64().unwrap() < -1_000_000.0);
        assert!(b[2].as_f64().unwrap() > 1_000_000.0);

        // /info.geojson returns GeoJSON Feature with Polygon geometry.
        let (st, hdrs, body) =
            send_req(&engine, Method::GET, "/mosaic/demo/info.geojson", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "application/geo+json");
        let gj: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(gj["type"], "Feature");
        assert_eq!(gj["geometry"]["type"], "Polygon");
        assert_eq!(gj["properties"]["minzoom"], 1);

        // Missing catalog -> 404; /mosaicjson/info without ?url= -> 400.
        let (st, _, _) = send_req(&engine, Method::GET, "/mosaic/missing/info", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::NOT_FOUND);
        let (st, _, _) = send_req(&engine, Method::GET, "/mosaicjson/info", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn bounds_route_default_and_custom_crs_and_404() {
        let engine = engine_with_demo_catalog();

        let (st, hdrs, body) = send_req(&engine, Method::GET, "/mosaic/demo/bounds", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "application/json");
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["bounds"], serde_json::json!([-10.0, -5.0, 10.0, 5.0]));

        let (st, _, body) = send_req(
            &engine,
            Method::GET,
            "/mosaic/demo/bounds?crs=EPSG:3857",
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let v3857: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let b = v3857["bounds"].as_array().unwrap();
        assert!(b[0].as_f64().unwrap() < -1_000_000.0);
        assert!(b[2].as_f64().unwrap() > 1_000_000.0);

        let (st, _, _) = send_req(&engine, Method::GET, "/mosaic/missing/bounds", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn tilejson_routes_default_explicit_tms_overrides_and_404() {
        let engine = engine_with_demo_catalog();

        let (st, hdrs, body) = send_req(
            &engine,
            Method::GET,
            "/mosaic/demo/tilejson.json",
            &[("host", "tiles.test")],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "application/json");
        let tj: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(tj["tilejson"], "3.0.0");
        assert_eq!(tj["minzoom"], 1);
        assert_eq!(tj["maxzoom"], 6);
        assert!(tj["tiles"][0]
            .as_str()
            .unwrap()
            .contains("/mosaic/demo/tiles/WebMercatorQuad/{z}/{x}/{y}"));

        let (st, _, body) = send_req(
            &engine,
            Method::GET,
            "/mosaic/demo/WorldCRS84Quad/tilejson.json?minzoom=2&maxzoom=5",
            &[("host", "tiles.test")],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let tj_crs84: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(tj_crs84["minzoom"], 2);
        assert_eq!(tj_crs84["maxzoom"], 5);
        assert!(tj_crs84["tiles"][0]
            .as_str()
            .unwrap()
            .contains("/mosaic/demo/tiles/WorldCRS84Quad/{z}/{x}/{y}"));

        let (st, _, _) =
            send_req(&engine, Method::GET, "/mosaic/missing/tilejson.json", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn wmts_capabilities_routes_multi_tms_explicit_tms_and_errors() {
        let engine = engine_with_demo_catalog();

        let (st, hdrs, body) = send_req(
            &engine,
            Method::GET,
            "/mosaic/demo/WMTSCapabilities.xml",
            &[("host", "tiles.test")],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "application/xml");
        let xml = String::from_utf8_lossy(&body);
        assert!(xml.contains("<Capabilities"));
        assert!(xml.contains("demo"));

        let (st, hdrs, body) = send_req(
            &engine,
            Method::GET,
            "/mosaic/demo/WebMercatorQuad/WMTSCapabilities.xml",
            &[("host", "tiles.test")],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "application/xml");
        let xml = String::from_utf8_lossy(&body);
        assert!(xml.contains("WebMercatorQuad"));
        assert!(xml.contains("demo"));

        let (st, _, _) = send_req(
            &engine,
            Method::GET,
            "/mosaic/demo/UnknownTMS/WMTSCapabilities.xml",
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);

        let (st, _, _) = send_req(
            &engine,
            Method::GET,
            "/mosaic/missing/WMTSCapabilities.xml",
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn map_html_and_viewer_routes_and_missing_catalog_404() {
        let engine = engine_with_demo_catalog();

        for uri in ["/mosaic/demo/map.html", "/mosaic/demo/viewer"] {
            let (st, hdrs, body) = send_req(&engine, Method::GET, uri, &[], Bytes::new()).await;
            assert_eq!(st, StatusCode::OK, "uri={uri}");
            assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "text/html; charset=utf-8");
            let html = String::from_utf8_lossy(&body);
            assert!(html.contains("/mosaic/demo/WebMercatorQuad/tilejson.json"));
        }

        let (st, _, body) = send_req(
            &engine,
            Method::GET,
            "/mosaic/demo/WorldCRS84Quad/map.html?bidx=1",
            &[("x-forwarded-prefix", "/app")],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let html = String::from_utf8_lossy(&body);
        assert!(html.contains("/app/mosaic/demo/WorldCRS84Quad/tilejson.json?bidx=1"));

        // Unknown named catalog -> 404.
        let (st, _, _) = send_req(&engine, Method::GET, "/mosaic/missing/map.html", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::NOT_FOUND);

        // /mosaicjson/map.html works without ?url= (renders viewer pointing at tilejson).
        let (st, _, body) = send_req(&engine, Method::GET, "/mosaicjson/map.html", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::OK);
        assert!(String::from_utf8_lossy(&body).contains("/mosaicjson/WebMercatorQuad/tilejson.json"));
    }

    #[tokio::test]
    async fn ogc_tilesets_list_and_single_tms_routes() {
        let engine = engine_with_demo_catalog();

        let (st, hdrs, body) = send_req(&engine, Method::GET, "/mosaic/demo/tiles", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "application/json");
        let list: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(list["tilesets"].as_array().is_some_and(|a| !a.is_empty()));

        let (st, _, body) = send_req(
            &engine,
            Method::GET,
            "/mosaic/demo/tiles/WebMercatorQuad",
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let ts: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(ts.get("tileMatrixSetURI").is_some() || ts.get("crs").is_some());

        let (st, _, _) =
            send_req(&engine, Method::GET, "/mosaic/demo/tiles/NoSuchTms", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);

        // /mosaicjson/tiles and /mosaicjson/tiles/{tms} tolerate missing ?url= via resolve_optional.
        let (st, _, body) = send_req(&engine, Method::GET, "/mosaicjson/tiles", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::OK);
        let mj_list: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(mj_list["tilesets"].as_array().is_some_and(|a| !a.is_empty()));

        let (st, _, _) = send_req(
            &engine,
            Method::GET,
            "/mosaicjson/tiles/WebMercatorQuad",
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
    }

    #[tokio::test]
    async fn asset_listing_and_query_error_routes_offline() {
        let engine = engine_with_demo_catalog();

        for uri in [
            "/mosaic/demo/assets",
            "/mosaic/demo/assets?bbox=-10,-5,10,5",
            "/mosaic/demo/bbox/-10,-5,10,5/assets",
            "/mosaic/demo/point/0,0/assets",
            "/mosaic/demo/tiles/0/0/0/assets",
            "/mosaic/demo/tiles/WebMercatorQuad/0/0/0/assets",
            "/mosaic/demo/0/0/0/assets",
        ] {
            let (st, hdrs, body) = send_req(&engine, Method::GET, uri, &[], Bytes::new()).await;
            assert_eq!(st, StatusCode::OK, "uri={uri}, body={}", String::from_utf8_lossy(&body));
            assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "application/json");
            let arr: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(arr, serde_json::json!(["https://example.com/demo.tif"]), "uri={uri}");
        }

        for bad_uri in [
            "/mosaic/demo/bbox/not_a_bbox/assets",
            "/mosaic/demo/point/not_a_coord/assets",
            "/mosaic/demo/tiles/badz/0/0/assets",
        ] {
            let (st, _, _) = send_req(&engine, Method::GET, bad_uri, &[], Bytes::new()).await;
            assert_eq!(st, StatusCode::BAD_REQUEST, "bad_uri={bad_uri}");
        }
    }

    #[tokio::test]
    async fn route_error_404_405_and_dynamic_tiles_validation_paths() {
        let engine = engine_with_demo_catalog();

        // Unknown subroute -> 404.
        let (st, _, _) =
            send_req(&engine, Method::GET, "/mosaic/demo/no_such_route", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::NOT_FOUND);

        // Malformed point/bbox coordinates and invalid feature JSON -> 400.
        let (st, _, _) =
            send_req(&engine, Method::GET, "/mosaic/demo/point/bad_coord", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);

        let (st, _, _) =
            send_req(&engine, Method::GET, "/mosaic/demo/bbox/bad_bbox", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);

        let (st, _, _) = send_req(
            &engine,
            Method::POST,
            "/mosaic/demo/feature",
            &[("content-type", "application/json")],
            Bytes::from_static(b"{invalid-geojson"),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);

        // Dynamic /mosaic/tiles coordinate and missing-url validation -> 400.
        let (st, _, _) =
            send_req(&engine, Method::GET, "/mosaic/tiles/bad/path", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);

        let (st, _, _) =
            send_req(&engine, Method::GET, "/mosaic/tiles/0/0/0.png", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);

        // Wrong HTTP method on GET route -> 405 with Allow header.
        let (st, hdrs, _) =
            send_req(&engine, Method::POST, "/mosaic/demo/bounds", &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(hdrs.get(hyper::header::ALLOW).unwrap(), "GET, HEAD");
    }

    #[tokio::test]
    async fn geoparquet_polar_mosaic_geographic_endpoints_and_polar_tms_1884() {
        use cogzilla_catalog::geoparquet::test_fixtures::build_custom_stac_geoparquet;
        use cogzilla_tiler::deps::raster::SampleType;
        use cogzilla_tiler::deps::tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "cogzilla-polar-mosaic-1884-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let make_tif = |path: &std::path::Path, bbox: [f64; 4], fill: f64| {
            let vals = vec![fill; 16 * 16];
            let bytes = write_geotiff_typed_f64(
                &vals,
                1,
                SampleType::Uint8,
                GeoTiffGridSpec::uncompressed(16, 16, bbox, 4326, false),
            );
            std::fs::write(path, bytes).unwrap();
            path.to_str().unwrap().to_string()
        };

        let north_tif = make_tif(&dir.join("north.tif"), [-20.0, 86.0, 20.0, 88.0], 117.0);
        let south_tif = make_tif(&dir.join("south.tif"), [-20.0, -88.0, 20.0, -86.0], 42.0);
        let mid_tif = make_tif(&dir.join("mid.tif"), [-10.0, 40.0, 10.0, 45.0], 77.0);
        let dl_east_tif = make_tif(&dir.join("dl_east.tif"), [172.0, 86.0, 179.0, 88.0], 91.0);
        let dl_west_tif = make_tif(&dir.join("dl_west.tif"), [-179.0, 86.0, -172.0, 88.0], 92.0);

        let (gp_bytes, _) = build_custom_stac_geoparquet(&[
            ([-20.0, 86.0, 20.0, 88.0], north_tif.as_str()),
            ([-20.0, -88.0, 20.0, -86.0], south_tif.as_str()),
            ([-10.0, 40.0, 10.0, 45.0], mid_tif.as_str()),
            ([172.0, 86.0, 179.0, 88.0], dl_east_tif.as_str()),
            ([-179.0, 86.0, -172.0, 88.0], dl_west_tif.as_str()),
        ]);
        let gp_path = dir.join("polar.parquet");
        std::fs::write(&gp_path, gp_bytes).unwrap();

        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let reg_body = Bytes::from(
            serde_json::json!({
                "name": "polar",
                "geoparquet_url": gp_path.to_str().unwrap(),
                "assets": ["visual"],
            })
            .to_string(),
        );
        let (st, _, body) = send_req(
            &engine,
            Method::POST,
            "/mosaic/register",
            &[("content-type", "application/json")],
            reg_body,
        )
        .await;
        assert_eq!(st, StatusCode::OK, "register failed: {}", String::from_utf8_lossy(&body));

        // 1. North polar point sample -> 200, sample 117 (exact #1884 repro)
        let (st, _, body) = send_req(
            &engine,
            Method::GET,
            "/mosaic/polar/point/0,87?assets=visual",
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "north point failed: {}", String::from_utf8_lossy(&body));
        let pt_json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(pt_json["assets"][0]["values"][0], serde_json::json!(117.0));

        // 2. North polar point/assets -> 200, contains north TIFF href
        let (st, _, body) = send_req(
            &engine,
            Method::GET,
            "/mosaic/polar/point/0,87/assets?assets=visual",
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let pt_assets: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(pt_assets, serde_json::json!([north_tif]));

        // 3. North polar bbox/assets -> 200, contains north TIFF href
        let (st, _, body) = send_req(
            &engine,
            Method::GET,
            "/mosaic/polar/bbox/-10,86.5,10,87.5/assets?assets=visual",
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let bbox_assets: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(bbox_assets, serde_json::json!([north_tif]));

        // 4. North polar bbox .npy -> 200, 64 samples of 117 + full valid mask
        let (st, _, body) = send_req(
            &engine,
            Method::GET,
            "/mosaic/polar/bbox/-10,86.5,10,87.5.npy?assets=visual&width=8&height=8",
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "north bbox npy failed: {}", String::from_utf8_lossy(&body));
        assert!(body.starts_with(b"\x93NUMPY"), "expected NPY magic header");
        // Parse header length for NPY v1.0 (magic 6B + ver 2B + hdr_len u16 LE)
        let hdr_len = u16::from_le_bytes([body[8], body[9]]) as usize;
        let payload = &body[10 + hdr_len..];
        // Data plane (1x8x8 UInt8 = 64 bytes) + validity mask plane (1x8x8 UInt8 = 64 bytes)
        assert_eq!(payload.len(), 128, "expected 64 data + 64 mask bytes, got {}", payload.len());
        assert!(
            payload[..64].iter().all(|&v| v == 117),
            "all 64 north polar samples should equal 117, got {:?}",
            &payload[..64]
        );
        assert!(
            payload[64..128].iter().all(|&m| m == 255),
            "all 64 north polar mask pixels should be valid (255), got {:?}",
            &payload[64..128]
        );

        // 5. South polar point & bbox/assets -> 200, value 42 & south TIFF href
        let (st, _, body) = send_req(
            &engine,
            Method::GET,
            "/mosaic/polar/point/0,-87?assets=visual",
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "south point failed: {}", String::from_utf8_lossy(&body));
        let south_pt: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(south_pt["assets"][0]["values"][0], serde_json::json!(42.0));

        let (st, _, body) = send_req(
            &engine,
            Method::GET,
            "/mosaic/polar/bbox/-10,-87.5,10,-86.5/assets?assets=visual",
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
            serde_json::json!([south_tif])
        );

        // 6. Mid-latitude control -> 200, value 77
        let (st, _, body) = send_req(
            &engine,
            Method::GET,
            "/mosaic/polar/point/0,42?assets=visual",
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let mid_pt: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(mid_pt["assets"][0]["values"][0], serde_json::json!(77.0));

        // 7. Non-intersecting polar queries return 204 / [] / 404
        let (st, _, _) = send_req(
            &engine,
            Method::GET,
            "/mosaic/polar/point/50,87?assets=visual",
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::NO_CONTENT);

        let (st, _, body) = send_req(
            &engine,
            Method::GET,
            "/mosaic/polar/bbox/50,86.5,60,87.5/assets?assets=visual",
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
            serde_json::json!([])
        );

        let (st, _, _) = send_req(
            &engine,
            Method::GET,
            "/mosaic/polar/bbox/50,86.5,60,87.5.npy?assets=visual&width=8&height=8",
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::NOT_FOUND);

        // 8. Dateline-crossing polar bboxes (`e > 180` and `w > e`) return both dateline scenes
        for dl_bbox in ["170,86.5,190,87.5", "170,86.5,-170,87.5"] {
            let (st, _, body) = send_req(
                &engine,
                Method::GET,
                &format!("/mosaic/polar/bbox/{dl_bbox}/assets?assets=visual"),
                &[],
                Bytes::new(),
            )
            .await;
            assert_eq!(st, StatusCode::OK, "dateline bbox {dl_bbox} failed");
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
                serde_json::json!([dl_east_tif, dl_west_tif]),
                "dateline bbox {dl_bbox}"
            );
        }

        // 9. Polar TMS tile asset lookup (`UPSArcticWGS84Quad`)
        let (st, _, body) = send_req(
            &engine,
            Method::GET,
            "/mosaic/polar/tiles/UPSArcticWGS84Quad/0/0/0/assets?assets=visual",
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let tms_assets: Vec<String> = serde_json::from_slice(&body).unwrap();
        assert!(
            tms_assets.contains(&north_tif),
            "UPSArcticWGS84Quad/0/0/0/assets must contain north polar TIFF, got {tms_assets:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn geoparquet_first_valid_preserves_rear_scene_when_return_mask_false_1883() {
        use cogzilla_catalog::geoparquet::test_fixtures::build_custom_stac_geoparquet;
        use cogzilla_tiler::deps::codec::decode_png_rgba;
        use cogzilla_tiler::deps::raster::SampleType;
        use cogzilla_tiler::deps::tiff::geotiff::{
            GeoTiffGridSpec, write_geotiff_typed_f64_with_nodata_and_options,
        };

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "cogzilla-first-return-mask-1883-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let bbox = [-2.0, -2.0, 48.0, 44.0];
        let write_scene = |path: &std::path::Path, kind: SampleType, vals: &[f64]| {
            let bytes = write_geotiff_typed_f64_with_nodata_and_options(
                vals,
                1,
                kind,
                Some(0.0),
                GeoTiffGridSpec::uncompressed(256, 256, bbox, 4326, false),
            );
            std::fs::write(path, bytes).unwrap();
            path.to_str().unwrap().to_string()
        };

        // Top half = 17, bottom half = nodata (NaN -> encoded as 0 with GDAL_NODATA=0).
        let mut half_vals = vec![17.0f64; 256 * 256];
        for v in &mut half_vals[128 * 256..] {
            *v = f64::NAN;
        }
        let full_a_vals = vec![17.0f64; 256 * 256];
        let rear_b_vals = vec![93.0f64; 256 * 256];

        // 1. Float32 catalog: A (half nodata) over B (all 93), one scene per row group.
        let f32_a = write_scene(&dir.join("f32_a.tif"), SampleType::Float32, &half_vals);
        let f32_b = write_scene(&dir.join("f32_b.tif"), SampleType::Float32, &rear_b_vals);
        let (gp_f32_bytes, _) =
            build_custom_stac_geoparquet(&[(bbox, f32_a.as_str()), (bbox, f32_b.as_str())]);
        let gp_f32_path = dir.join("f32.parquet");
        std::fs::write(&gp_f32_path, gp_f32_bytes).unwrap();

        // 2. UInt32 catalog: A (half nodata) over B (all 93), one scene per row group.
        let u32_a = write_scene(&dir.join("u32_a.tif"), SampleType::Uint32, &half_vals);
        let u32_b = write_scene(&dir.join("u32_b.tif"), SampleType::Uint32, &rear_b_vals);
        let (gp_u32_bytes, _) =
            build_custom_stac_geoparquet(&[(bbox, u32_a.as_str()), (bbox, u32_b.as_str())]);
        let gp_u32_path = dir.join("u32.parquet");
        std::fs::write(&gp_u32_path, gp_u32_bytes).unwrap();

        // 3. Positive controls: fully valid front scene A (all 17) over rear scene B (all 93).
        let f32_full_a = write_scene(&dir.join("f32_full_a.tif"), SampleType::Float32, &full_a_vals);
        let (gp_f32_full_bytes, _) =
            build_custom_stac_geoparquet(&[(bbox, f32_full_a.as_str()), (bbox, f32_b.as_str())]);
        let gp_f32_full_path = dir.join("f32_full.parquet");
        std::fs::write(&gp_f32_full_path, gp_f32_full_bytes).unwrap();

        let u32_full_a = write_scene(&dir.join("u32_full_a.tif"), SampleType::Uint32, &full_a_vals);
        let (gp_u32_full_bytes, _) =
            build_custom_stac_geoparquet(&[(bbox, u32_full_a.as_str()), (bbox, u32_b.as_str())]);
        let gp_u32_full_path = dir.join("u32_full.parquet");
        std::fs::write(&gp_u32_full_path, gp_u32_full_bytes).unwrap();

        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        for (name, gp_path) in [
            ("f32_1883", &gp_f32_path),
            ("u32_1883", &gp_u32_path),
            ("f32_full_1883", &gp_f32_full_path),
            ("u32_full_1883", &gp_u32_full_path),
        ] {
            let reg_body = Bytes::from(
                serde_json::json!({
                    "name": name,
                    "geoparquet_url": gp_path.to_str().unwrap(),
                    "assets": ["visual"],
                })
                .to_string(),
            );
            let (st, _, body) = send_req(
                &engine,
                Method::POST,
                "/mosaic/register",
                &[("content-type", "application/json")],
                reg_body,
            )
            .await;
            assert_eq!(st, StatusCode::OK, "register {name} failed: {}", String::from_utf8_lossy(&body));
        }

        let parse_x_assets = |hdrs: &hyper::HeaderMap| -> Vec<String> {
            hdrs.get("x-assets")
                .and_then(|v| v.to_str().ok())
                .map(|s| s.split(',').map(|p| p.trim().to_string()).filter(|p| !p.is_empty()).collect())
                .unwrap_or_default()
        };

        let parse_npy_u32 = |body: &[u8]| -> (String, Vec<u32>) {
            assert!(body.starts_with(b"\x93NUMPY"), "expected NPY magic header");
            let hdr_len = u16::from_le_bytes([body[8], body[9]]) as usize;
            let hdr = std::str::from_utf8(&body[10..10 + hdr_len]).unwrap().to_string();
            let payload = &body[10 + hdr_len..];
            assert_eq!(payload.len() % 4, 0);
            let vals: Vec<u32> = payload
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            (hdr, vals)
        };

        // --- Case 1: Float32 PNG with return_mask=true AND return_mask=false ---
        for return_mask in [true, false] {
            let uri = format!(
                "/mosaic/f32_1883/tiles/WebMercatorQuad/3/4/3.png?assets=visual&pixel_selection=first&resampling=nearest&rescale=0,255&return_mask={return_mask}"
            );
            let (st, hdrs, body) = send_req(&engine, Method::GET, &uri, &[], Bytes::new()).await;
            assert_eq!(st, StatusCode::OK, "f32 PNG return_mask={return_mask} failed");
            let assets = parse_x_assets(&hdrs);
            assert!(
                assets.contains(&f32_a) && assets.contains(&f32_b),
                "f32 PNG return_mask={return_mask} X-Assets must contain both A and B, got {assets:?}"
            );
            let (w, h, rgba) = decode_png_rgba(&body).expect("valid PNG");
            assert_eq!((w, h), (256, 256));
            let count_17 = rgba.chunks_exact(4).filter(|p| p[0] == 17 && p[1] == 17 && p[2] == 17).count();
            let count_93 = rgba.chunks_exact(4).filter(|p| p[0] == 93 && p[1] == 93 && p[2] == 93).count();
            assert!(count_17 > 0 && count_93 > 0, "return_mask={return_mask}: expected both 17 and 93 pixels, got 17={count_17}, 93={count_93}");
            assert_eq!(
                count_17 + count_93,
                256 * 256,
                "return_mask={return_mask}: no black/nodata pixels should remain (17={count_17}, 93={count_93})"
            );
        }

        // --- Case 2: UInt32 NPY with return_mask=true AND return_mask=false ---
        for return_mask in [true, false] {
            let uri = format!(
                "/mosaic/u32_1883/tiles/WebMercatorQuad/3/4/3.npy?assets=visual&pixel_selection=first&resampling=nearest&return_mask={return_mask}"
            );
            let (st, hdrs, body) = send_req(&engine, Method::GET, &uri, &[], Bytes::new()).await;
            assert_eq!(st, StatusCode::OK, "u32 NPY return_mask={return_mask} failed");
            let assets = parse_x_assets(&hdrs);
            assert!(
                assets.contains(&u32_a) && assets.contains(&u32_b),
                "u32 NPY return_mask={return_mask} X-Assets must contain both A and B, got {assets:?}"
            );
            let (hdr, vals) = parse_npy_u32(&body);
            assert!(hdr.contains("<u4"), "expected <u4 dtype, got {hdr}");
            let expected_planes = if return_mask { 2 } else { 1 };
            assert_eq!(
                vals.len(),
                expected_planes * 256 * 256,
                "return_mask={return_mask}: unexpected NPY length for header {hdr}"
            );
            let data = &vals[..256 * 256];
            let count_17 = data.iter().filter(|&&v| v == 17).count();
            let count_93 = data.iter().filter(|&&v| v == 93).count();
            assert!(count_17 > 0 && count_93 > 0, "return_mask={return_mask}: expected both 17 and 93 values, got 17={count_17}, 93={count_93}");
            assert_eq!(
                count_17 + count_93,
                256 * 256,
                "return_mask={return_mask}: no 0/nodata values should remain (17={count_17}, 93={count_93})"
            );
            if return_mask {
                assert!(vals[256 * 256..].iter().all(|&m| m == u32::MAX), "all mask values should be valid");
            }
        }

        // --- Case 3: Positive control — fully valid front scene A avoids reading rear scene B ---
        let (st, hdrs, body) = send_req(
            &engine,
            Method::GET,
            "/mosaic/f32_full_1883/tiles/WebMercatorQuad/3/4/3.png?assets=visual&pixel_selection=first&resampling=nearest&rescale=0,255&return_mask=false",
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let assets = parse_x_assets(&hdrs);
        assert_eq!(
            assets,
            vec![f32_full_a.clone()],
            "fully valid front scene (PNG, return_mask=false) must NOT read rear scene B"
        );
        let (_, _, rgba) = decode_png_rgba(&body).expect("valid PNG");
        assert!(rgba.chunks_exact(4).all(|p| p[0] == 17 && p[1] == 17 && p[2] == 17));

        let (st, hdrs, body) = send_req(
            &engine,
            Method::GET,
            "/mosaic/u32_full_1883/tiles/WebMercatorQuad/3/4/3.npy?assets=visual&pixel_selection=first&resampling=nearest&return_mask=false",
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let assets = parse_x_assets(&hdrs);
        assert_eq!(
            assets,
            vec![u32_full_a.clone()],
            "fully valid front scene (NPY, return_mask=false) must NOT read rear scene B"
        );
        let (hdr, vals) = parse_npy_u32(&body);
        assert!(hdr.contains("<u4"), "expected <u4 dtype, got {hdr}");
        assert_eq!(vals.len(), 256 * 256);
        assert!(vals.iter().all(|&v| v == 17));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
