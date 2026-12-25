//! Thin registration, metadata, bbox, feature, point, and dynamic `/mosaic/tiles` handlers
//! backed by [`MosaicReader`](cogzilla_tiler::MosaicReader) (`DatasetReader`).

use crate::api::build_register_response_json;
use crate::api::ogc_docs::tms_zoom_bounds;
use crate::engine::{RegisterCatalogError, TileEngine};
use crate::http::Resp;
use crate::http::array_resolve::{array_asked, mosaic_array_in_its_type};
use crate::http::format::DefaultBands;
use crate::http::geo::{bbox_to_wgs84, coord_to_lonlat};
use crate::http::mosaic_composite::{
    MosaicCompositeTarget, mosaic_window_sizer, render_mosaic_scenes_bbox_composite,
};
use crate::http::mosaic_render::filter_params_from_pq;
use crate::http::mosaic_render::{
    build_mosaic_tile_request, implicit_style_bands, prepare_mosaic_pq, prepare_mosaic_tile_format,
    render_mosaic_scenes_styled_with_coverage, validate_mosaic_tile_params,
};
use crate::http::mosaicjson::{
    MosaicEndpoint, add_count_halo_scenes, mosaic_reader, query_scenes_wgs84, tiles,
};
use crate::http::ogc::{
    TileRequestParams, apply_source_point_filters, build_wmts_params, lookup_tms_or_404,
    ogc_tileset_resp, ogc_tilesets_list_resp, strip_null_object_fields,
};
use crate::http::parsing::{
    apply_info_bounds_crs, apply_tilejson_overrides, parse_bbox4, parse_point_coord,
    parse_pq_ext_format, parse_u8_like, parse_u32_like, parse_y_scale_ext, resolve_input_bbox,
    resolve_zoom_range, set_info_geojson_footprint_from_properties,
};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{
    TileGridPlan, build_tile_geobox, ensure_sources_fresh_for_cache, open_first_mosaic_cog,
    plain_resp, read_feature_polygon_mask, read_limited_body,
};
use crate::http::responses::{
    MosaicResponseMeta, attach_tile_geo_headers, error_to_http_response, json_error_resp,
    json_payload_ok, to_http_response, to_http_response_cached,
};
use crate::http::stac::helpers::{parse_dims_and_ext, resolve_bbox_dst_crs};
use crate::stats::{PolygonMask, build_wmts_capabilities, build_wmts_capabilities_multi};
use crate::tile_cache::{CachePolicy, TileKey};
use bytes::Bytes;
use cogzilla_tiler::TileCoord;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::lonlat_deg_to_mercator;
use cogzilla_tiler::mosaic::catalog_ops::{ResolvedMosaic, flatten_grouped_hrefs};
use cogzilla_tiler::mosaic::catalog_ops::{
    build_mosaic_bounds_json, build_mosaic_info_geojson, extract_geoparquet_register_spec,
    query_mosaic_point_assets, query_mosaic_tile_assets, resolve_catalog_from_register_spec,
    resolve_geoparquet_catalog_cached, resolve_mosaic_bbox_grid, resolve_mosaic_feature_grid,
    validate_catalog_name, validate_dynamic_mosaic_tile_urls, validate_mosaicjson_bytes,
};
use cogzilla_tiler::point_batch::PointBands;
use cogzilla_tiler::{DatasetReader, PointOpts};
use hyper::{Request, StatusCode};
use std::sync::Arc;

/// Build base TileJSON 3.0.0 object for a mosaic.
fn build_mosaic_tilejson(
    doc_version: &str,
    bounds: [f64; 4],
    minzoom: u8,
    maxzoom: u8,
) -> serde_json::Value {
    crate::api::ogc_docs::build_tilejson_3(crate::api::ogc_docs::TileJsonSpec {
        name: None,
        version: doc_version,
        tiles: Vec::new(),
        minzoom: i64::from(minzoom),
        maxzoom: i64::from(maxzoom),
        bounds,
        center: None,
        extras: vec![("raster_layers", serde_json::json!({}))],
    })
}

/// Default zoom range a mosaic advertises for `tms`, before any query override.
///
/// A mosaic's `minzoom`/`maxzoom` are `WebMercatorQuad` levels, so every other TileMatrixSet
/// reports its own range (as TiTiler does).
fn mosaic_zoom_defaults(tms: &str, minzoom: u8, maxzoom: u8) -> (u8, u8) {
    match cogzilla_tiler::lookup_tms(tms) {
        Some(def) if def.id != "WebMercatorQuad" => tms_zoom_bounds(def),
        _ => (minzoom, maxzoom),
    }
}

fn has_json_content_type(headers: &hyper::HeaderMap) -> bool {
    headers
        .get(hyper::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.split(';').next())
        .map(str::trim)
        .is_some_and(|mt| mt.eq_ignore_ascii_case("application/json"))
}

pub(super) async fn handle_register<B>(
    engine: &TileEngine,
    forwarded_prefix: &str,
    req: Request<B>,
) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    if let Some(resp) = crate::http::dispatch::check_admin_auth(req.headers(), engine.admin_token())
    {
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
        Err(e) => {
            return error_to_http_response(&TilerError::BadRequest(format!(
                "invalid JSON body: {e}"
            )));
        }
    };
    let name = match validate_catalog_name(&spec) {
        Ok(n) => n,
        Err(e) => return error_to_http_response(&e),
    };
    let output_dtype =
        match crate::http::mosaic_render::registered_output_dtype(spec.get("output_dtype")) {
            Ok(dtype) => dtype,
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
            Ok(c) => c as Arc<dyn cogzilla_tiler::SceneCatalog>,
            Err(e) => return error_to_http_response(&e),
        };
        if cat.is_empty() {
            return error_to_http_response(&TilerError::BadRequest(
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
    let register_res = engine.register_dynamic_catalog_with_dtype(
        name.clone(),
        catalog,
        approx_bytes,
        gp_source,
        output_dtype,
    );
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
        Err(RegisterCatalogError::MemoryBudgetExceeded {
            requested_bytes,
            current_bytes,
            max_bytes,
        }) => {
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
    let mut registration = build_register_response_json(&name, count, bounds, forwarded_prefix);
    if let Some(dtype) = output_dtype {
        registration["output_dtype"] = serde_json::json!(dtype.numpy_name());
    }
    let mut resp = plain_resp(
        StatusCode::OK,
        Bytes::from(registration.to_string()),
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
    engine: &Arc<TileEngine>,
    segs: &[&str],
    pq: &ParsedQuery,
    path: &str,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Resp {
    let parsed = match segs {
        ["mosaic", "tiles", tms, zs, xs, ys] => Some((*tms, *zs, *xs, *ys)),
        ["mosaic", "tiles", zs, xs, ys] => Some(("WebMercatorQuad", *zs, *xs, *ys)),
        _ => None,
    }
    .map(|(tms, zs, xs, ys)| {
        (
            tms,
            zs,
            xs,
            ys,
            parse_u8_like(zs),
            parse_u32_like(xs),
            parse_y_scale_ext(ys),
        )
    });
    if pq.urls.len() == 1
        && cogzilla_tiler::is_geoparquet_catalog_uri(&pq.urls[0])
        && let Some((tms, zs, xs, ys, Some(_), Some(_), Some(_))) = parsed
    {
        return tiles::render_mosaic_endpoint_tile(
            engine,
            &MosaicEndpoint::StatelessGeoParquet {
                url: pq.urls[0].clone(),
            },
            &tiles::MosaicTileReq {
                tms,
                zs,
                xs,
                ys,
                path,
                raw_query,
                last_seg: segs.last().copied(),
                if_none_match,
            },
            pq,
        )
        .await;
    }
    let Some(("WebMercatorQuad", _, _, _, Some(z), Some(x), Some((y, sc, ext)))) = parsed else {
        return to_http_response(
            engine,
            Err(TilerError::BadRequest(
                "invalid /mosaic/tiles coordinate path".into(),
            )),
            if_none_match,
        );
    };
    if let Err(e) = validate_dynamic_mosaic_tile_urls(z, &pq.urls) {
        return to_http_response(engine, Err(e), if_none_match);
    }
    if let Err(e) = ensure_sources_fresh_for_cache(engine, &pq.urls, pq.dem_url.as_deref()).await
        && !matches!(e.root(), cogzilla_tiler::IoError::Fs(io) if io.kind() == std::io::ErrorKind::NotFound)
    {
        return to_http_response(engine, Err(TilerError::Io(e)), if_none_match);
    }

    let sources = pq.urls.iter().chain(&pq.dem_url);
    let cache_key = TileKey::scoped(format!("{path}?{raw_query}"), sources);
    let cached = engine
        .tile_cache
        .get_or_render_keyed(cache_key, CachePolicy::CacheAndCoalesce, || async {
            let eff_pq = prepare_mosaic_pq(pq)?;
            let pq = eff_pq.as_ref();
            let first_cog = open_first_mosaic_cog(engine, &pq.urls).await?;
            let (db, st) = (
                DefaultBands::of(first_cog.index.full_res()),
                first_cog.index.full_res().sample_type,
            );
            let (mut treq, ct, count_read) = build_mosaic_tile_request(
                engine,
                pq,
                &TileRequestParams {
                    tile: TileCoord::new(z, x, y),
                    scale_opt: sc,
                    ext_opt: ext,
                    default_bands: db,
                    sample_type: st,
                },
                "WebMercatorQuad",
                Some(&first_cog),
                false,
            )?;
            validate_mosaic_tile_params(pq, treq.tile_size)?;
            let auto_fmt = crate::http::format::FormatRequest::is_auto_request(ext, pq);
            let scenes: Vec<_> = pq.urls.iter().map(|href| vec![href.clone()]).collect();
            let headers = prepare_mosaic_tile_format(
                engine,
                pq,
                &mut treq,
                ct,
                &scenes,
                std::slice::from_ref(&first_cog),
                st,
                auto_fmt,
                pq.urls.len() > 1,
            )
            .await;
            let (ts, fmt) = (treq.tile_size, treq.format);
            let eff_st = headers
                .as_ref()
                .and_then(|h| h.sample_types().resolve())
                .unwrap_or(st);
            let jxl_kind = cogzilla_tiler::output::select::wants_scientific_jxl(
                fmt,
                ct,
                &crate::http::format::output_inputs(pq, Some(&first_cog), &treq.style),
                Some(&first_cog),
                &treq.style,
                eff_st,
            )?;
            let wm = cogzilla_tiler::lookup_tms("WebMercatorQuad").ok_or_else(|| {
                TilerError::BadRequest("unsupported TMS 'WebMercatorQuad'".into())
            })?;
            let TileGridPlan {
                out_dim,
                out_bbox: buf_bbox,
                ..
            } = build_tile_geobox(wm, "WebMercatorQuad", z, x, y, ts, pq.buffer)?;
            let mut failed = Vec::new();
            let common = cogzilla_tiler::mosaic::render_ops::CommonNodata::default();
            let b = render_mosaic_scenes_styled_with_coverage(
                engine,
                &scenes,
                treq,
                count_read,
                pq,
                first_cog.index.color_map.is_some(),
                true,
                false,
                &mut failed,
                (ct == crate::http::format::GEOTIFF_CONTENT_TYPE && !pq.return_mask)
                    .then_some(&common),
                headers.as_ref(),
                None,
                implicit_style_bands(pq, db),
            )
            .await?
            .bytes;
            tiles::finalize_mosaic_tile_output(
                engine,
                pq,
                b,
                tiles::MosaicTileFinalizeSpec {
                    ct,
                    fmt,
                    jxl_kind,
                    auto_fmt,
                    out_dim,
                    buf_bbox,
                    first_cog: Some(&first_cog),
                    common: &common,
                    all_assets: pq.urls.iter().cloned(),
                    failed: &failed,
                    asked_array: array_asked(pq, segs.last()),
                    headers: headers.as_ref(),
                },
            )
            .await
        })
        .await;

    let mut resp = to_http_response_cached(engine, cached, if_none_match);
    attach_tile_geo_headers(&mut resp, "WebMercatorQuad", z, x, y, sc, pq);
    resp
}

pub(super) async fn handle_validate<B>(req: Request<B>) -> Result<(Bytes, &'static str), TilerError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let raw = validate_mosaicjson_bytes(&read_limited_body(req.into_body()).await?)?;
    json_payload_ok(strip_null_object_fields(raw))
}

struct MosaicCompositeReq<'a> {
    out_bbox: [f64; 4],
    dst_crs: &'a cogzilla_tiler::CrsModel,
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
    meta: &mut MosaicResponseMeta,
) -> Result<(Bytes, &'static str), TilerError> {
    let MosaicCompositeReq {
        out_bbox,
        dst_crs,
        dst_epsg,
        out_w,
        out_h,
        mask,
        ext,
        last_seg,
    } = *req;
    let (fmt, ct) = parse_pq_ext_format(ext, pq)?;
    // Use the same lazy, typed First canvas as WebMercator tiles.
    let native = scenes.len() > 1 && crate::http::mosaic_render::infer_first_dtype(pq, Some(ext));
    let (data, used, failed) = render_mosaic_scenes_bbox_composite(
        engine,
        scenes,
        &MosaicCompositeTarget {
            bbox: out_bbox,
            dst_crs,
            out_w,
            out_h,
            poly_mask: mask,
            fmt: if native {
                cogzilla_tiler::OutputFormat::NpyF64
            } else {
                fmt
            },
            ct,
            epsg: dst_epsg,
            tms: None,
        },
        pq,
        (native && pq.unscale).then_some(cogzilla_tiler::SampleType::Float32),
    )
    .await?;
    let data = mosaic_array_in_its_type(
        engine,
        (!native)
            .then(|| array_asked(pq, last_seg.as_ref()))
            .flatten(),
        &used,
        pq.pixel_selection,
        fmt,
        ct,
        data,
        None,
    )
    .await?;
    meta.x_assets = used;
    meta.failed_assets = failed;
    meta.geo_meta = Some((out_bbox, Some(dst_epsg), false));
    Ok((data, ct))
}

#[derive(Debug, Clone, Copy)]
pub(super) struct MosaicFeaturePath<'a> {
    pub(super) dims_ext_opt: Option<&'a str>,
    pub(super) feat_ext_opt: Option<&'a str>,
    pub(super) last_seg: Option<&'a str>,
}

pub(super) async fn handle_mosaic_feature<B>(
    engine: &TileEngine,
    endpoint: &MosaicEndpoint,
    pq: &ParsedQuery,
    path: &MosaicFeaturePath<'_>,
    req: Request<B>,
    meta: &mut MosaicResponseMeta,
) -> Result<(Bytes, &'static str), TilerError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let (explicit_dims, ext_opt) = parse_dims_and_ext(path.dims_ext_opt, path.feat_ext_opt)?;
    let mosaic = endpoint.resolve(engine).await?;
    let (mask, bbox) = read_feature_polygon_mask(req.into_body(), pq.coord_crs.as_ref()).await?;
    let (_, mut scenes) = query_scenes_wgs84(&mosaic, bbox, pq, None).await?;
    let size = mosaic_window_sizer(engine, &scenes, pq, explicit_dims, bbox).await?;
    let (dst_crs, dst_epsg, out_bbox, out_w, out_h) = resolve_mosaic_feature_grid(
        &mask,
        bbox,
        resolve_bbox_dst_crs(pq),
        pq.coord_crs_epsg,
        size,
    )?;
    add_count_halo_scenes(&mosaic, pq, &mut scenes, out_bbox, &dst_crs, (out_w, out_h)).await?;
    composite_and_attach(
        engine,
        &scenes,
        &MosaicCompositeReq {
            out_bbox,
            dst_crs: &dst_crs,
            dst_epsg,
            out_w,
            out_h,
            mask: pq.shape_mask.then_some(&mask),
            ext: ext_opt.or(pq.format_param.as_deref()).unwrap_or("png"),
            last_seg: path.last_seg,
        },
        pq,
        meta,
    )
    .await
}

#[derive(Debug, Clone, Copy)]
struct MosaicBboxPath<'a> {
    bbox_seg: &'a str,
    dims_ext_opt: Option<&'a str>,
    last_seg: Option<&'a str>,
}

async fn handle_mosaic_bbox(
    engine: &TileEngine,
    endpoint: &MosaicEndpoint,
    pq: &ParsedQuery,
    path: &MosaicBboxPath<'_>,
    meta: &mut MosaicResponseMeta,
) -> Result<(Bytes, &'static str), TilerError> {
    let Some((raw_bbox, bbox_ext)) = parse_bbox4(path.bbox_seg) else {
        return Err(TilerError::BadRequest("invalid bbox".into()));
    };
    let (bbox, (explicit_dims, ext_opt)) = (
        resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?,
        parse_dims_and_ext(path.dims_ext_opt, bbox_ext)?,
    );
    let (mosaic, wgs_bbox) = (
        endpoint.resolve(engine).await?,
        bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?,
    );
    let (_, mut scenes) = query_scenes_wgs84(&mosaic, wgs_bbox, pq, None).await?;
    let size = mosaic_window_sizer(engine, &scenes, pq, explicit_dims, wgs_bbox).await?;
    let (dst_crs, dst_epsg, out_bbox, out_w, out_h) = resolve_mosaic_bbox_grid(
        bbox,
        wgs_bbox,
        resolve_bbox_dst_crs(pq),
        pq.coord_crs_epsg,
        pq.coord_crs_3857,
        size,
    )?;
    add_count_halo_scenes(&mosaic, pq, &mut scenes, out_bbox, &dst_crs, (out_w, out_h)).await?;
    composite_and_attach(
        engine,
        &scenes,
        &MosaicCompositeReq {
            out_bbox,
            dst_crs: &dst_crs,
            dst_epsg,
            out_w,
            out_h,
            mask: None,
            ext: ext_opt.or(pq.format_param.as_deref()).unwrap_or("png"),
            last_seg: path.last_seg,
        },
        pq,
        meta,
    )
    .await
}

async fn handle_tile_assets(
    engine: &TileEngine,
    endpoint: &MosaicEndpoint,
    pq: &ParsedQuery,
    tms: &str,
    (zs, xs, ys): (&str, &str, &str),
) -> Result<(Bytes, &'static str), TilerError> {
    let mosaic = endpoint.resolve(engine).await?;
    let (Some(z), Some(x), Some(y)) = (parse_u8_like(zs), parse_u32_like(xs), parse_u32_like(ys))
    else {
        return Err(TilerError::BadRequest("invalid z/x/y tile coord".into()));
    };
    let params = filter_params_from_pq(pq);
    let assets = query_mosaic_tile_assets(&mosaic, tms, z, x, y, pq.buffer, 256, &params).await?;
    json_payload_ok(serde_json::json!(assets))
}

/// Hrefs of every scene meeting `wgs_bbox`, without dropping the ones others cover.
async fn bbox_assets_json(
    mosaic: &ResolvedMosaic,
    wgs_bbox: [f64; 4],
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), TilerError> {
    let mut params = filter_params_from_pq(pq);
    params.allow_coverage_pruning = false;
    let (_, grouped) =
        cogzilla_tiler::mosaic::catalog_ops::query_scenes_wgs84(mosaic, wgs_bbox, &params, None)
            .await?;
    json_payload_ok(serde_json::json!(flatten_grouped_hrefs(&grouped)))
}

pub(super) async fn handle_mosaic_get(
    ctx: crate::http::RequestCtx<'_>,
    endpoint: &MosaicEndpoint,
    sub: &[&str],
    pq: &ParsedQuery,
    last_seg: Option<&str>,
    meta: &mut MosaicResponseMeta,
) -> Result<(Bytes, &'static str), TilerError> {
    let crate::http::RequestCtx {
        engine,
        path,
        raw_query,
        host,
        forwarded_prefix,
        ..
    } = ctx;
    let prefix = endpoint.prefix();
    match sub {
        [] => match endpoint.resolve(engine).await? {
            ResolvedMosaic::MosaicJson(mj) => {
                json_payload_ok(strip_null_object_fields(mj.raw_json.clone()))
            }
            ResolvedMosaic::Catalog { catalog } => json_payload_ok(catalog.info_json()),
        },
        ["viewer"] | [_, "map.html"] | ["map.html"] => {
            let tms = if sub.len() == 2 {
                sub[0]
            } else {
                "WebMercatorQuad"
            };
            if let MosaicEndpoint::NamedCatalog { ref name } = *endpoint
                && engine.get_catalog(name).is_none()
            {
                return Err(TilerError::NotFound(format!("mosaic catalog '{name}'")));
            }
            crate::http::ogc::map_viewer(forwarded_prefix, &prefix, tms, raw_query)
        }
        ["info"] => {
            let (mosaic, _, output_dtype) = endpoint.resolve_with_source_id(engine).await?;
            let mut info = mosaic.info_json();
            if let Some(dtype) = output_dtype {
                info["output_dtype"] = serde_json::json!(dtype.numpy_name());
            }
            if let Some(b) = mosaic.bounds_wgs84() {
                apply_info_bounds_crs(&mut info, b, pq.bounds_crs.as_ref())?;
            }
            json_payload_ok(info)
        }
        ["info.geojson"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let reader = mosaic_reader(engine, &mosaic, pq);
            let (mut props, b) = (mosaic.info_json(), reader.info().bounds_wgs84);
            apply_info_bounds_crs(&mut props, b, pq.bounds_crs.as_ref())?;
            let mut feature = build_mosaic_info_geojson(b, props);
            set_info_geojson_footprint_from_properties(&mut feature, pq.bounds_crs.as_ref());
            Ok((Bytes::from(feature.to_string()), "application/geo+json"))
        }
        ["assets"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let wgs_bbox = match pq.bbox_param {
                Some(b) => bbox_to_wgs84(
                    resolve_input_bbox(b, pq.coord_crs.as_ref())?,
                    pq.coord_crs.as_ref(),
                )?,
                None => mosaic_reader(engine, &mosaic, pq).info().bounds_wgs84,
            };
            bbox_assets_json(&mosaic, wgs_bbox, pq).await
        }
        ["bounds"] => json_payload_ok(build_mosaic_bounds_json(
            &endpoint.resolve(engine).await?,
            pq.bounds_crs.as_ref().map(|(c, epsg)| (c, *epsg)),
        )?),
        ["bbox", bbox_seg] => {
            handle_mosaic_bbox(
                engine,
                endpoint,
                pq,
                &MosaicBboxPath {
                    bbox_seg,
                    dims_ext_opt: None,
                    last_seg,
                },
                meta,
            )
            .await
        }
        ["bbox", bbox_seg, "assets"] => {
            let Some((raw_bbox, _)) = parse_bbox4(bbox_seg) else {
                return Err(TilerError::BadRequest("invalid bbox".into()));
            };
            let (mosaic, wgs_bbox) = (
                endpoint.resolve(engine).await?,
                bbox_to_wgs84(
                    resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?,
                    pq.coord_crs.as_ref(),
                )?,
            );
            bbox_assets_json(&mosaic, wgs_bbox, pq).await
        }
        ["bbox", bbox_seg, dims_ext] => {
            handle_mosaic_bbox(
                engine,
                endpoint,
                pq,
                &MosaicBboxPath {
                    bbox_seg,
                    dims_ext_opt: Some(dims_ext),
                    last_seg,
                },
                meta,
            )
            .await
        }
        ["tiles"] => Ok(ogc_tilesets_list_resp(
            host,
            forwarded_prefix,
            &prefix,
            raw_query,
            endpoint
                .resolve_optional(engine)
                .await?
                .and_then(|m| m.bounds_wgs84()),
        )),
        ["tiles", tms] => {
            let tms_def = lookup_tms_or_404(tms)?;
            let (bounds, minz, maxz) = match endpoint.resolve_optional(engine).await? {
                Some(m) => {
                    let info = mosaic_reader(engine, &m, pq).info();
                    let (def_min, def_max) = mosaic_zoom_defaults(tms, info.minzoom, info.maxzoom);
                    let (minz, maxz) = resolve_zoom_range(def_min, def_max, pq.minzoom, pq.maxzoom);
                    (m.bounds_wgs84(), Some(minz), Some(maxz))
                }
                None => (None, pq.minzoom, pq.maxzoom),
            };
            Ok(ogc_tileset_resp(
                host,
                forwarded_prefix,
                &prefix,
                tms_def,
                raw_query,
                bounds,
                minz,
                maxz,
            ))
        }
        ["point", coord] => {
            let mosaic = endpoint.resolve(engine).await?;
            let Some((x, y)) = parse_point_coord(coord) else {
                return Err(TilerError::BadRequest(format!(
                    "expected /{prefix}/point/{{lon}},{{lat}}"
                )));
            };
            let (lon, lat) = coord_to_lonlat(x, y, pq.coord_crs.as_ref())?;
            let (mx, my) = if pq.coord_crs_3857 {
                (x, y)
            } else {
                lonlat_deg_to_mercator(lon, lat)
            };
            let eff_pq = prepare_mosaic_pq(pq)?;
            let reader = mosaic_reader(engine, &mosaic, &eff_pq);
            let opts = PointOpts {
                unscale: pq.unscale,
                nodata_override: pq.nodata,
                ortho: cogzilla_tiler::ortho::OrthoOptions::default(),
            };
            let bands = PointBands::for_request(eff_pq.expr_raw.is_some() || !pq.bidx.is_empty());
            let (raw_pts, failed) = reader
                .point_assets_bands(lon, lat, mx, my, bands, &opts)
                .await?;
            meta.failed_assets = failed;
            let mut assets_out = Vec::with_capacity(raw_pts.len());
            for ap in raw_pts {
                let mut pt = serde_json::json!({
                    "values": ap.json_values(),
                    "band_names": ap.band_names,
                    "band_descriptions": ap.band_descriptions,
                });
                apply_source_point_filters(
                    &mut pt,
                    eff_pq.expr_raw.as_deref(),
                    &pq.bidx,
                    ap.data_bands,
                )?;
                let vals = pt["values"].clone();
                let names = pt["band_names"].clone();
                let descs = pt
                    .get("band_descriptions")
                    .cloned()
                    .unwrap_or_else(|| names.clone());
                assets_out.push(serde_json::json!({
                    "name": ap.name,
                    "values": vals,
                    "band_names": names,
                    "band_descriptions": descs,
                }));
            }
            let body = serde_json::json!({ "coordinates": [x, y], "assets": assets_out });
            json_payload_ok(body)
        }
        ["point", coord, "assets"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let Some((x, y)) = parse_point_coord(coord) else {
                return Err(TilerError::BadRequest(format!(
                    "expected /{prefix}/point/{{lon}},{{lat}}/assets"
                )));
            };
            let (lon, lat) = coord_to_lonlat(x, y, pq.coord_crs.as_ref())?;
            let params = filter_params_from_pq(pq);
            let assets = query_mosaic_point_assets(&mosaic, lon, lat, &params).await?;
            json_payload_ok(serde_json::json!(assets))
        }
        [_, "WMTSCapabilities.xml"] | ["WMTSCapabilities.xml"] => {
            let explicit_tms = (sub.len() == 2).then_some(sub[0]);
            if let Some(tms) = explicit_tms
                && cogzilla_tiler::lookup_tms(tms).is_none()
            {
                return Err(TilerError::NotFound(format!(
                    "unknown TileMatrixSet '{tms}'"
                )));
            }
            let mosaic = endpoint.resolve(engine).await?;
            let reader = mosaic_reader(engine, &mosaic, pq);
            let info = reader.info();
            let bounds = info.bounds_wgs84;
            let zoom_range = |tms: &str| {
                let (def_min, def_max) = mosaic_zoom_defaults(tms, info.minzoom, info.maxzoom);
                resolve_zoom_range(def_min, def_max, pq.minzoom, pq.maxzoom)
            };
            let wmts_params = build_wmts_params(
                host,
                &prefix,
                endpoint.wmts_title(),
                bounds,
                pq,
                pq.tile_format
                    .as_deref()
                    .unwrap_or(crate::api::representation::PNG.ext),
                raw_query,
            );
            let xml = if let Some(tms) = explicit_tms {
                let (minz, maxz) = zoom_range(tms);
                build_wmts_capabilities(tms, minz, maxz, &wmts_params)
            } else {
                let entries: Vec<(&str, u8, u8)> = cogzilla_tiler::ALL_TMS
                    .iter()
                    .map(|t| {
                        let (minz, maxz) = zoom_range(t.id);
                        (t.id, minz, maxz)
                    })
                    .collect();
                build_wmts_capabilities_multi(&entries, None, &wmts_params)
            };
            Ok((Bytes::from(xml), "application/xml"))
        }
        [_, "tilejson.json"] | ["tilejson.json"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let info = mosaic_reader(engine, &mosaic, pq).info();
            let tms = if sub.len() == 2 {
                sub[0]
            } else {
                "WebMercatorQuad"
            };
            let (minz, maxz) = mosaic_zoom_defaults(tms, info.minzoom, info.maxzoom);
            let mut tj = build_mosaic_tilejson(mosaic.doc_version(), info.bounds_wgs84, minz, maxz);
            apply_tilejson_overrides(&mut tj, pq, host, &prefix, tms, raw_query);
            json_payload_ok(tj)
        }
        ["tiles", tms, zs, xs, ys, "assets"] => {
            handle_tile_assets(engine, endpoint, pq, tms, (zs, xs, ys)).await
        }
        ["tiles", zs, xs, ys, "assets"] | [zs, xs, ys, "assets"] => {
            handle_tile_assets(engine, endpoint, pq, "WebMercatorQuad", (zs, xs, ys)).await
        }
        _ => Err(TilerError::NotFound(path.to_string())),
    }
}

#[cfg(test)]
mod tests;
