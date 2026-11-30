//! Thin registration, metadata, bbox, feature, point, and dynamic `/mosaic/tiles` handlers.

use cogzilla_tiler::mosaic::catalog_ops::{
    build_mosaic_info_geojson, build_mosaic_tilejson, build_register_response_json,
    query_mosaic_point_native, resolve_catalog_from_register_spec, validate_catalog_name,
};

use super::*;

pub(super) async fn handle_register<B>(
    engine: &TileEngine,
    forwarded_prefix: &str,
    req: Request<B>,
) -> Result<(Bytes, &'static str), EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let body_bytes = read_limited_body(req.into_body()).await?;
    let spec: serde_json::Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid JSON body: {e}")))?;
    let name = validate_catalog_name(&spec)?;
    let catalog = resolve_catalog_from_register_spec(&engine.store, &spec).await?;
    let (count, bounds) = (catalog.len(), catalog.bounds_wgs84());
    if engine.catalog_count() >= 256 && engine.get_catalog(&name).is_none() {
        return Err(EngineError::BadRequest("maximum registered mosaic catalogs (256) reached".into()));
    }
    engine.register_catalog(name.clone(), catalog);
    engine.tile_cache.clear();
    let resp_json = build_register_response_json(&name, count, bounds, forwarded_prefix);
    Ok((Bytes::from(resp_json.to_string()), "application/json"))
}

pub(super) async fn handle_dynamic_mosaic_tiles(
    engine: &Arc<TileEngine>,
    segs: &[&str],
    pq: &ParsedQuery,
    path: &str,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Resp {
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
        let endpoint = MosaicEndpoint::StatelessGeoParquet { url: pq.urls[0].clone() };
        return tiles::render_mosaic_endpoint_tile(
            engine, &endpoint, tms, (zs, xs, ys), pq, path, raw_query, segs.last().copied(), if_none_match,
        ).await;
    }
    let Some(("WebMercatorQuad", _, _, _, Some(z), Some(x), Some((y, sc, ext)))) = parsed else {
        return to_http_response(engine, Err(EngineError::BadRequest("invalid /mosaic/tiles coordinate path".into())), if_none_match);
    };
    if z > 30 {
        return to_http_response(engine, Err(EngineError::BadRequest(format!("invalid zoom level z={z} (expected 0..=30)"))), if_none_match);
    }
    if pq.urls.is_empty() {
        return to_http_response(engine, Err(EngineError::BadRequest("missing required ?url= parameter(s) for /mosaic/tiles".into())), if_none_match);
    }
    if pq.urls.len() > 16 {
        return to_http_response(engine, Err(EngineError::BadRequest(format!("too many ?url= parameters ({}; max 16)", pq.urls.len()))), if_none_match);
    }
    if let Err(e) = engine.store.ensure_uris_fresh(&pq.urls).await {
        engine.sync_tile_cache_epoch();
        if !matches!(e.root(), cogzilla_io::IoError::Fs(io) if io.kind() == std::io::ErrorKind::NotFound) {
            return to_http_response(engine, Err(EngineError::Io(e)), if_none_match);
        }
    } else {
        engine.sync_tile_cache_epoch();
    }

    let failed_assets = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let failed_assets_inner = Arc::clone(&failed_assets);
    let cache_key = format!("{path}?{raw_query}");
    let cached = engine.tile_cache.get_or_render(cache_key, || async {
        let first_cog = open_first_mosaic_cog(engine, &pq.urls).await?;
        let (db, st) = (first_cog.index.full_res().samples_per_pixel, first_cog.index.full_res().sample_type);
        let (mut treq, ct) = build_tile_request(Some(engine), TileCoord { z, x, y }, sc, ext, pq, db, st, false, Some(&first_cog))?;
        validate_mosaic_tile_params(pq, treq.tile_size)?;
        if matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy) {
            treq.format = geotiff_render_format(treq.format, ct, pq, Some(&first_cog), &treq.bands, st, pq.return_mask && pq.pixel_selection == Selection::First);
        }
        let (ts, fmt) = (treq.tile_size, treq.format);
        let out_dim = (ts as f32 + 2.0 * pq.buffer).round() as u32;
        let buf_bbox = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, ts);
        let mut failed = Vec::new();
        let b = render_mosaic_tile_styled(engine, &pq.urls, treq, pq, first_cog.index.color_map.is_some(), &mut failed).await?;
        if !failed.is_empty() { *failed_assets_inner.lock().unwrap_or_else(|e| e.into_inner()) = failed; }
        let b = wrap_geotiff_fmt(b, ct, fmt, out_dim, out_dim, buf_bbox, 3857, pq.return_mask, pq.geotiff_write_options());
        let b = mosaic_array_in_its_type(engine, array_asked(pq, segs.last()), &pq.urls, pq.pixel_selection, b).await;
        Ok((b, ct))
    }).await;

    let mut resp = to_http_response_cached(engine, cached, if_none_match);
    let failed = failed_assets.lock().unwrap_or_else(|e| e.into_inner()).clone();
    attach_x_failed_assets(&mut resp, &failed);
    attach_tile_geo_headers(&mut resp, "WebMercatorQuad", z, x, y, sc, pq);
    if resp.status() == StatusCode::OK {
        let ok_assets: Vec<String> = pq.urls.iter().filter(|a| !failed.contains(a)).cloned().collect();
        attach_x_assets(&mut resp, &ok_assets);
    }
    resp
}

pub(super) async fn handle_validate<B>(req: Request<B>) -> Result<(Bytes, &'static str), EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let body_bytes = read_limited_body(req.into_body()).await?;
    let text = std::str::from_utf8(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid UTF-8 body: {e}")))?;
    let mj = MosaicJsonCatalog::from_json_str(text).map_err(EngineError::BadRequest)?;
    Ok((Bytes::from(strip_null_object_fields(mj.raw_json.clone()).to_string()), "application/json"))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_mosaic_feature<B>(
    engine: &TileEngine,
    endpoint: &MosaicEndpoint,
    pq: &ParsedQuery,
    dims_ext_opt: Option<&str>,
    feat_ext_opt: Option<&str>,
    last_seg: Option<&str>,
    req: Request<B>,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
    x_assets: &mut Vec<String>,
) -> Result<(Bytes, &'static str), EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let (explicit_dims, ext_opt) = match dims_ext_opt {
        Some(de) => { let (w, h, e) = parse_wxh_ext(de).map_err(EngineError::BadRequest)?; (Some((w, h)), e) }
        None => (None, feat_ext_opt),
    };
    let mosaic = endpoint.resolve(engine).await?;
    let body_bytes = read_limited_body(req.into_body()).await?;
    let geojson: serde_json::Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    let (mask, bbox) = PolygonMask::from_geojson_in_crs(&geojson, pq.coord_crs.as_ref())?;
    let (_, scenes) = query_scenes_wgs84(&mosaic, bbox, pq, None).await?;
    let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
    let (fmt, ct) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality)?;
    let (dst_crs, dst_epsg, out_bbox, out_w, out_h) =
        cogzilla_tiler::mosaic::catalog_ops::resolve_mosaic_feature_grid(
            &mask, bbox, resolve_bbox_dst_crs(pq), pq.coord_crs_epsg, explicit_dims, pq.max_size, pq.width, pq.height,
        )?;
    let (data, used) = render_mosaic_scenes_bbox_composite(
        engine, &scenes, out_bbox, &dst_crs, out_w, out_h, pq.shape_mask.then_some(&mask), pq, fmt, ct, dst_epsg,
    ).await?;
    let data = mosaic_array_in_its_type(engine, array_asked(pq, last_seg.as_ref()), &used, pq.pixel_selection, data).await;
    *x_assets = used;
    *geo_meta = Some((out_bbox, Some(dst_epsg), false));
    Ok((data, ct))
}

#[allow(clippy::too_many_arguments)]
async fn handle_mosaic_bbox(
    engine: &TileEngine,
    endpoint: &MosaicEndpoint,
    pq: &ParsedQuery,
    bbox_seg: &str,
    dims_ext_opt: Option<&str>,
    last_seg: Option<&str>,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
    x_assets: &mut Vec<String>,
) -> Result<(Bytes, &'static str), EngineError> {
    let Some((raw_bbox, bbox_ext)) = parse_bbox4(bbox_seg) else {
        return Err(EngineError::BadRequest("invalid bbox".into()));
    };
    let bbox = resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?;
    let (explicit_dims, ext_opt) = match dims_ext_opt {
        Some(de) => { let (w, h, e) = parse_wxh_ext(de).map_err(EngineError::BadRequest)?; (Some((w, h)), e) }
        None => (None, bbox_ext),
    };
    let mosaic = endpoint.resolve(engine).await?;
    let wgs_bbox = bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?;
    let (_, scenes) = query_scenes_wgs84(&mosaic, wgs_bbox, pq, None).await?;
    let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
    let (fmt, ct) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality)?;
    let (dst_crs, dst_epsg, out_bbox, out_w, out_h) =
        cogzilla_tiler::mosaic::catalog_ops::resolve_mosaic_bbox_grid(
            bbox, wgs_bbox, resolve_bbox_dst_crs(pq), pq.coord_crs_epsg, pq.coord_crs_3857, explicit_dims, pq.max_size, pq.width, pq.height,
        )?;
    let (data, used) = render_mosaic_scenes_bbox_composite(
        engine, &scenes, out_bbox, &dst_crs, out_w, out_h, None, pq, fmt, ct, dst_epsg,
    ).await?;
    let data = mosaic_array_in_its_type(engine, array_asked(pq, last_seg.as_ref()), &used, pq.pixel_selection, data).await;
    *x_assets = used;
    *geo_meta = Some((out_bbox, Some(dst_epsg), false));
    Ok((data, ct))
}

async fn handle_mosaic_point(
    engine: &TileEngine,
    endpoint: &MosaicEndpoint,
    pq: &ParsedQuery,
    prefix: &str,
    coord: &str,
) -> Result<(Bytes, &'static str), EngineError> {
    let mosaic = endpoint.resolve(engine).await?;
    let Some((x, y)) = parse_point_coord(coord) else {
        return Err(EngineError::BadRequest(format!("expected /{prefix}/point/{{lon}},{{lat}}")));
    };
    let (lon, lat) = coord_to_lonlat(x, y, pq.coord_crs.as_ref())?;
    let (mx, my) = if pq.coord_crs_3857 { (x, y) } else { lonlat_deg_to_mercator(lon, lat) };
    let eff_pq = prepare_mosaic_pq(pq)?;
    let body = query_mosaic_point_native(
        &engine.tiler, &mosaic, &filter_params_from_pq(pq),
        (x, y), (lon, lat), (mx, my), eff_pq.expr_raw.as_deref(), &pq.bidx, pq.unscale, pq.nodata,
    ).await?;
    Ok((Bytes::from(body.to_string()), "application/json"))
}

async fn handle_tile_assets(
    engine: &TileEngine,
    endpoint: &MosaicEndpoint,
    pq: &ParsedQuery,
    tms: &str,
    (zs, xs, ys): (&str, &str, &str),
) -> Result<(Bytes, &'static str), EngineError> {
    let mosaic = endpoint.resolve(engine).await?;
    let (Some(z), Some(x), Some(y)) = (parse_u8_like(zs), parse_u32_like(xs), parse_u32_like(ys)) else {
        return Err(EngineError::BadRequest("invalid z/x/y tile coord".into()));
    };
    if z > 30 {
        return Err(EngineError::NotFound(format!("invalid zoom level z={z} (expected 0..=30)")));
    }
    let (_, grouped) = if tms == "WebMercatorQuad" {
        let max_xy = 1u64 << (z as u32);
        if (x as u64) >= max_xy || (y as u64) >= max_xy {
            return Err(EngineError::NotFound(format!(
                "tile coordinate ({x}, {y}) out of range for WebMercatorQuad z={z} (expected x, y < {max_xy})"
            )));
        }
        query_scenes_3857(&mosaic, web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, 256), pq, None).await?
    } else {
        let tms_def = cogzilla_tms::lookup_tms(tms)
            .ok_or_else(|| EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
        let tb = tms_def.tile_bounds(z, x, y, pq.buffer, 256).ok_or_else(|| {
            EngineError::NotFound(format!("tile coordinate ({z}/{x}/{y}) out of range for TileMatrixSet '{tms}'"))
        })?;
        let wgs = bbox_to_wgs84(tb, Some(&tms_def.crs_model()?))?;
        query_scenes_wgs84(&mosaic, wgs, pq, None).await?
    };
    Ok((Bytes::from(serde_json::json!(flatten_grouped_hrefs(&grouped)).to_string()), "application/json"))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_mosaic_get(
    engine: &TileEngine,
    endpoint: &MosaicEndpoint,
    sub: &[&str],
    pq: &ParsedQuery,
    host: &str,
    forwarded_prefix: &str,
    path: &str,
    raw_query: &str,
    last_seg: Option<&str>,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
    x_assets: &mut Vec<String>,
) -> Result<(Bytes, &'static str), EngineError> {
    let prefix = endpoint.prefix();
    match sub {
        [] => match endpoint.resolve(engine).await? {
            ResolvedMosaic::MosaicJson(mj) => Ok((Bytes::from(strip_null_object_fields(mj.raw_json.clone()).to_string()), "application/json")),
            ResolvedMosaic::Catalog { catalog } => Ok((Bytes::from(catalog.info_json().to_string()), "application/json")),
        },
        ["viewer"] => {
            if let MosaicEndpoint::NamedCatalog { ref name } = *endpoint && engine.get_catalog(name).is_none() {
                return Err(EngineError::NotFound(format!("mosaic catalog '{name}'")));
            }
            let tj_url = format!("{forwarded_prefix}/{prefix}/WebMercatorQuad/tilejson.json?{raw_query}");
            Ok((Bytes::from(build_map_html(&tj_url)), "text/html; charset=utf-8"))
        }
        ["info"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let mut info = mosaic.info_json();
            if let Some(b) = mosaic.bounds_wgs84() { apply_info_bounds_crs(&mut info, b, pq.bounds_crs.as_ref())?; }
            Ok((Bytes::from(info.to_string()), "application/json"))
        }
        ["info.geojson"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let mut props = mosaic.info_json();
            let b = mosaic.effective_bounds_wgs84();
            apply_info_bounds_crs(&mut props, b, pq.bounds_crs.as_ref())?;
            Ok((Bytes::from(build_mosaic_info_geojson(b, props).to_string()), "application/geo+json"))
        }
        ["assets"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let wgs_bbox = match pq.bbox_param {
                Some(b) => bbox_to_wgs84(resolve_input_bbox(b, pq.coord_crs.as_ref())?, pq.coord_crs.as_ref())?,
                None => mosaic.effective_bounds_wgs84(),
            };
            let (_, grouped) = query_scenes_wgs84(&mosaic, wgs_bbox, pq, None).await?;
            Ok((Bytes::from(serde_json::json!(flatten_grouped_hrefs(&grouped)).to_string()), "application/json"))
        }
        ["bounds"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let bounds_opt = match mosaic.bounds_wgs84() {
                Some(b) => Some(match pq.bounds_crs { Some((ref dst, _)) => reproject_wgs84_bounds(b, dst)?, None => b }),
                None => None,
            };
            let body = match mosaic {
                ResolvedMosaic::MosaicJson(_) => serde_json::json!({ "bounds": bounds_opt }).to_string(),
                ResolvedMosaic::Catalog { catalog } => serde_json::json!({ "bounds": bounds_opt, "scenes": catalog.len() }).to_string(),
            };
            Ok((Bytes::from(body), "application/json"))
        }
        ["bbox", bbox_seg] => handle_mosaic_bbox(engine, endpoint, pq, bbox_seg, None, last_seg, geo_meta, x_assets).await,
        ["bbox", bbox_seg, "assets"] => {
            let Some((raw_bbox, _)) = parse_bbox4(bbox_seg) else { return Err(EngineError::BadRequest("invalid bbox".into())); };
            let mosaic = endpoint.resolve(engine).await?;
            let wgs_bbox = bbox_to_wgs84(resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?, pq.coord_crs.as_ref())?;
            let (_, grouped) = query_scenes_wgs84(&mosaic, wgs_bbox, pq, None).await?;
            Ok((Bytes::from(serde_json::json!(flatten_grouped_hrefs(&grouped)).to_string()), "application/json"))
        }
        ["bbox", bbox_seg, dims_ext] => handle_mosaic_bbox(engine, endpoint, pq, bbox_seg, Some(dims_ext), last_seg, geo_meta, x_assets).await,
        ["tiles"] => {
            let bounds = endpoint.resolve_optional(engine).await?.and_then(|m| m.bounds_wgs84());
            Ok((Bytes::from(build_ogc_tilesets_list(host, forwarded_prefix, &prefix, raw_query, bounds).to_string()), "application/json"))
        }
        ["tiles", tms] => {
            let tms_def = cogzilla_tms::lookup_tms(tms).ok_or_else(|| EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
            let (bounds, minz, maxz) = match endpoint.resolve_optional(engine).await? {
                Some(m) => (m.bounds_wgs84(), pq.minzoom.or_else(|| Some(m.minzoom())), pq.maxzoom.or_else(|| Some(m.maxzoom()))),
                None => (None, pq.minzoom, pq.maxzoom),
            };
            Ok((Bytes::from(build_ogc_tileset_json(host, forwarded_prefix, &prefix, tms_def, raw_query, bounds, minz, maxz).to_string()), "application/json"))
        }
        ["point", coord] => handle_mosaic_point(engine, endpoint, pq, &prefix, coord).await,
        ["point", coord, "assets"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let Some((x, y)) = parse_point_coord(coord) else {
                return Err(EngineError::BadRequest(format!("expected /{prefix}/point/{{lon}},{{lat}}/assets")));
            };
            let (lon, lat) = coord_to_lonlat(x, y, pq.coord_crs.as_ref())?;
            let (mx, my) = lonlat_deg_to_mercator(lon, lat);
            let (_, grouped) = query_scenes_3857(&mosaic, [mx - 1e-6, my - 1e-6, mx + 1e-6, my + 1e-6], pq, None).await?;
            Ok((Bytes::from(serde_json::json!(flatten_grouped_hrefs(&grouped)).to_string()), "application/json"))
        }
        [_, "WMTSCapabilities.xml"] | ["WMTSCapabilities.xml"] => {
            let explicit_tms = (sub.len() == 2).then_some(sub[0]);
            if let Some(tms) = explicit_tms && cogzilla_tms::lookup_tms(tms).is_none() {
                return Err(EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")));
            }
            let mosaic = endpoint.resolve(engine).await?;
            let bounds = mosaic.effective_bounds_wgs84();
            let (minz, maxz) = resolve_zoom_range(mosaic.minzoom(), mosaic.maxzoom(), pq.minzoom, pq.maxzoom);
            let (fmt, scale, tile_q, title) = (pq.tile_format.as_deref().unwrap_or("png"), pq.tile_scale.unwrap_or(1), filter_tile_template_query(raw_query), endpoint.wmts_title());
            let xml = if let Some(tms) = explicit_tms {
                let reader = cogzilla_tiler::MosaicReader::new(Arc::clone(&engine.tiler), mosaic.as_catalog(), cogzilla_tiler::MosaicQuery::default()).with_bounds_wgs84(bounds);
                super::dataset::serve_dataset_wmts_with_zooms(&reader, host, &prefix, tms, title, Some(minz), Some(maxz), fmt, scale, &tile_q, raw_query, pq.use_epsg)
            } else {
                let entries: Vec<(&str, u8, u8)> = cogzilla_tms::ALL_TMS.iter().map(|t| (t.id, minz, maxz)).collect();
                build_wmts_capabilities_multi(host, &prefix, &entries, None, title, bounds, fmt, scale, &tile_q, raw_query, pq.use_epsg)
            };
            Ok((Bytes::from(xml), "application/xml"))
        }
        [_, "tilejson.json"] | ["tilejson.json"] => {
            let tms = if sub.len() == 2 { sub[0] } else { "WebMercatorQuad" };
            let mosaic = endpoint.resolve(engine).await?;
            let mut tj = build_mosaic_tilejson(mosaic.doc_version(), mosaic.effective_bounds_wgs84(), mosaic.minzoom(), mosaic.maxzoom());
            apply_tilejson_overrides(&mut tj, pq, host, &prefix, tms, raw_query);
            Ok((Bytes::from(tj.to_string()), "application/json"))
        }
        [_, "map.html"] | ["map.html"] => {
            let tms = if sub.len() == 2 { sub[0] } else { "WebMercatorQuad" };
            if let MosaicEndpoint::NamedCatalog { ref name } = *endpoint && engine.get_catalog(name).is_none() {
                return Err(EngineError::NotFound(format!("mosaic catalog '{name}'")));
            }
            let tj_url = format!("{forwarded_prefix}/{prefix}/{tms}/tilejson.json?{raw_query}");
            Ok((Bytes::from(build_map_html(&tj_url)), "text/html; charset=utf-8"))
        }
        ["tiles", tms, zs, xs, ys, "assets"] => handle_tile_assets(engine, endpoint, pq, tms, (zs, xs, ys)).await,
        ["tiles", zs, xs, ys, "assets"] | [zs, xs, ys, "assets"] => handle_tile_assets(engine, endpoint, pq, "WebMercatorQuad", (zs, xs, ys)).await,
        _ => Err(EngineError::NotFound(path.to_string())),
    }
}
