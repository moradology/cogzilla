//! Registration, metadata, bbox, feature, point, and dynamic `/mosaic/tiles` handlers.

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
        .ok_or_else(|| EngineError::BadRequest("missing valid 'name' for mosaic catalog".into()))?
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
                other => EngineError::BadRequest(format!("STAC API search failed: {other}")),
            })?;
        if !resp.status().is_success() {
            return Err(EngineError::BadRequest(format!(
                "STAC API search returned HTTP {}",
                resp.status()
            )));
        }
        let body_bytes = cogzilla_io::read_response_capped(resp, MAX_POST_BODY_BYTES)
            .await
            .map_err(|e| EngineError::BadRequest(format!("STAC API response read failed: {e}")))?;
        load_catalog_json_str(&String::from_utf8_lossy(&body_bytes)).map_err(EngineError::BadRequest)?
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
        let endpoint = MosaicEndpoint::StatelessGeoParquet {
            url: pq.urls[0].clone(),
        };
        return tiles::render_mosaic_endpoint_tile(
            engine,
            &endpoint,
            tms,
            (zs, xs, ys),
            pq,
            path,
            raw_query,
            segs.last().copied(),
            if_none_match,
        )
        .await;
    }
    let Some(("WebMercatorQuad", _, _, _, Some(z), Some(x), Some((y, sc, ext)))) = parsed else {
        return to_http_response(
            engine,
            Err(EngineError::BadRequest("invalid /mosaic/tiles coordinate path".into())),
            if_none_match,
        );
    };
    if z > 30 {
        return to_http_response(
            engine,
            Err(EngineError::BadRequest(format!("invalid zoom level z={z} (expected 0..=30)"))),
            if_none_match,
        );
    }
    if pq.urls.is_empty() {
        return to_http_response(
            engine,
            Err(EngineError::BadRequest(
                "missing required ?url= parameter(s) for /mosaic/tiles".into(),
            )),
            if_none_match,
        );
    }
    if pq.urls.len() > 16 {
        return to_http_response(
            engine,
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
            return to_http_response(engine, Err(EngineError::Io(e)), if_none_match);
        }
    } else {
        engine.sync_tile_cache_epoch();
    }

    let failed_assets = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let failed_assets_inner = Arc::clone(&failed_assets);
    let cache_key = format!("{path}?{raw_query}");
    let cached = engine
        .tile_cache
        .get_or_render(cache_key, || async {
            let first_cog = open_first_mosaic_cog(engine, &pq.urls).await?;
            let db = first_cog.index.full_res().samples_per_pixel;
            let st = first_cog.index.full_res().sample_type;
            let (mut treq, ct) = build_tile_request(
                Some(engine),
                TileCoord { z, x, y },
                sc,
                ext,
                pq,
                db,
                st,
                false,
                Some(&first_cog),
            )?;
            validate_mosaic_tile_params(pq, treq.tile_size)?;
            if matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy) {
                treq.format = geotiff_render_format(
                    treq.format,
                    ct,
                    pq,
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
                engine,
                &pq.urls,
                treq,
                pq,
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
                engine,
                array_asked(pq, segs.last()),
                &pq.urls,
                pq.pixel_selection,
                b,
            )
            .await;
            Ok((b, ct))
        })
        .await;

    let mut resp = to_http_response_cached(engine, cached, if_none_match);
    let failed = failed_assets.lock().unwrap_or_else(|e| e.into_inner()).clone();
    attach_x_failed_assets(&mut resp, &failed);
    attach_tile_geo_headers(&mut resp, "WebMercatorQuad", z, x, y, sc, pq);
    if resp.status() == StatusCode::OK {
        let ok_assets: Vec<String> = pq
            .urls
            .iter()
            .filter(|a| !failed.contains(a))
            .cloned()
            .collect();
        attach_x_assets(&mut resp, &ok_assets);
    }
    resp
}

pub(super) async fn handle_validate<B>(
    req: Request<B>,
) -> Result<(Bytes, &'static str), EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let body_bytes = read_limited_body(req.into_body()).await?;
    let text = std::str::from_utf8(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid UTF-8 body: {e}")))?;
    let mj = MosaicJsonCatalog::from_json_str(text).map_err(EngineError::BadRequest)?;
    let clean = strip_null_object_fields(mj.raw_json.clone());
    Ok((Bytes::from(clean.to_string()), "application/json"))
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
        Some(dims_ext) => {
            let (w, h, e) = parse_wxh_ext(dims_ext).map_err(EngineError::BadRequest)?;
            (Some((w, h)), e)
        }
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
    let (dst_crs, dst_epsg) =
        resolve_bbox_dst_crs(pq).unwrap_or((cogzilla_proj::CrsModel::Geographic, 4326));
    let out_bbox = if pq.coord_crs_epsg == Some(dst_epsg) {
        mask.raw_bbox
    } else if let Some(b) = mask.bbox_in_crs(&dst_crs) {
        b
    } else {
        reproject_wgs84_bounds(bbox, &dst_crs)?
    };
    let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
        let (dw, dh) = aspect_preserving_dims(out_bbox, pq.max_size);
        resolve_query_dims(dw, dh, pq.width, pq.height)
    });
    let mask_opt = pq.shape_mask.then_some(&mask);
    let (data, used) = render_mosaic_scenes_bbox_composite(
        engine, &scenes, out_bbox, &dst_crs, out_w, out_h, mask_opt, pq, fmt, ct, dst_epsg,
    )
    .await?;
    let data = mosaic_array_in_its_type(
        engine,
        array_asked(pq, last_seg.as_ref()),
        &used,
        pq.pixel_selection,
        data,
    )
    .await;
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
        Some(dims_ext) => {
            let (w, h, e) = parse_wxh_ext(dims_ext).map_err(EngineError::BadRequest)?;
            (Some((w, h)), e)
        }
        None => (None, bbox_ext),
    };
    let mosaic = endpoint.resolve(engine).await?;
    let wgs_bbox = bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?;
    let (_, scenes) = query_scenes_wgs84(&mosaic, wgs_bbox, pq, None).await?;
    let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
    let (fmt, ct) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality)?;
    let (dst_crs, dst_epsg) = resolve_bbox_dst_crs(pq).unwrap_or({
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
    let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
        let (dw, dh) = aspect_preserving_dims(out_bbox, pq.max_size);
        resolve_query_dims(dw, dh, pq.width, pq.height)
    });
    let (data, used) = render_mosaic_scenes_bbox_composite(
        engine, &scenes, out_bbox, &dst_crs, out_w, out_h, None, pq, fmt, ct, dst_epsg,
    )
    .await?;
    let data = mosaic_array_in_its_type(
        engine,
        array_asked(pq, last_seg.as_ref()),
        &used,
        pq.pixel_selection,
        data,
    )
    .await;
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
    let (scenes, grouped) = query_scenes_3857(&mosaic, [mx, my, mx, my], pq, None).await?;
    let eff_pq = prepare_mosaic_pq(pq)?;
    let mut assets_out = Vec::new();
    let mut opened_any = false;
    let mut last_open_err: Option<EngineError> = None;

    for (scene_meta, scene_hrefs) in scenes.into_iter().zip(grouped).take(16) {
        let cogs = match open_scene_cogs(engine, &scene_hrefs, pq.nodata).await {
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
        let mut pt = if cogs.len() == 1 {
            match query_point(engine, &cogs[0], lon, lat, pq.unscale, pq.nodata).await {
                Ok(p) => p,
                Err(EngineError::NotFound(_)) => continue,
                Err(e) => return Err(e),
            }
        } else {
            let mut combined_vals = Vec::with_capacity(cogs.len());
            let mut combined_names = Vec::with_capacity(cogs.len());
            let mut combined_descs = Vec::with_capacity(cogs.len());
            let mut out_of_bounds = false;
            for (bi, cog) in cogs.iter().enumerate() {
                match query_point(engine, cog, lon, lat, pq.unscale, pq.nodata).await {
                    Ok(p) => {
                        let val = p["values"]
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
            serde_json::json!({
                "values": combined_vals,
                "band_names": combined_names,
                "band_descriptions": combined_descs,
            })
        };
        apply_point_filters(&mut pt, eff_pq.expr_raw.as_deref(), &pq.bidx)?;
        let vals = pt["values"].clone();
        let names = pt["band_names"].clone();
        let descs = pt
            .get("band_descriptions")
            .cloned()
            .unwrap_or_else(|| names.clone());
        let default_name = if cogs.len() == 1 {
            scene_hrefs[0].clone()
        } else {
            scene_hrefs.join(",")
        };
        assets_out.push(serde_json::json!({
            "name": scene_meta.id.unwrap_or(default_name),
            "values": vals,
            "band_names": names,
            "band_descriptions": descs,
        }));
    }
    if assets_out.is_empty() {
        if !opened_any
            && let Some(err) = last_open_err
        {
            return Err(err);
        }
        return Err(EngineError::NoContent);
    }
    let body = serde_json::json!({ "coordinates": [x, y], "assets": assets_out }).to_string();
    Ok((Bytes::from(body), "application/json"))
}

async fn handle_tile_assets(
    engine: &TileEngine,
    endpoint: &MosaicEndpoint,
    pq: &ParsedQuery,
    tms: &str,
    (zs, xs, ys): (&str, &str, &str),
) -> Result<(Bytes, &'static str), EngineError> {
    let mosaic = endpoint.resolve(engine).await?;
    let (Some(z), Some(x), Some(y)) = (parse_u8_like(zs), parse_u32_like(xs), parse_u32_like(ys))
    else {
        return Err(EngineError::BadRequest("invalid z/x/y tile coord".into()));
    };
    if z > 30 {
        return Err(EngineError::NotFound(format!(
            "invalid zoom level z={z} (expected 0..=30)"
        )));
    }
    let (_, grouped) = if tms == "WebMercatorQuad" {
        let max_xy = 1u64 << (z as u32);
        if (x as u64) >= max_xy || (y as u64) >= max_xy {
            return Err(EngineError::NotFound(format!(
                "tile coordinate ({x}, {y}) out of range for WebMercatorQuad z={z} (expected x, y < {max_xy})"
            )));
        }
        let b = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, 256);
        query_scenes_3857(&mosaic, b, pq, None).await?
    } else {
        let tms_def = cogzilla_tms::lookup_tms(tms)
            .ok_or_else(|| EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
        let tb = tms_def.tile_bounds(z, x, y, pq.buffer, 256).ok_or_else(|| {
            EngineError::NotFound(format!(
                "tile coordinate ({z}/{x}/{y}) out of range for TileMatrixSet '{tms}'"
            ))
        })?;
        let dst_crs = tms_def.crs_model()?;
        let wgs = bbox_to_wgs84(tb, Some(&dst_crs))?;
        query_scenes_wgs84(&mosaic, wgs, pq, None).await?
    };
    let urls = flatten_grouped_hrefs(&grouped);
    Ok((Bytes::from(serde_json::json!(urls).to_string()), "application/json"))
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
        [] => {
            let mosaic = endpoint.resolve(engine).await?;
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
        ["viewer"] => {
            if let MosaicEndpoint::NamedCatalog { ref name } = *endpoint
                && engine.get_catalog(name).is_none()
            {
                return Err(EngineError::NotFound(format!("mosaic catalog '{name}'")));
            }
            let tj_url =
                format!("{forwarded_prefix}/{prefix}/WebMercatorQuad/tilejson.json?{raw_query}");
            Ok((Bytes::from(build_map_html(&tj_url)), "text/html; charset=utf-8"))
        }
        ["info"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let mut info = mosaic.info_json();
            if let Some(b) = mosaic.bounds_wgs84() {
                apply_info_bounds_crs(&mut info, b, pq.bounds_crs.as_ref())?;
            }
            Ok((Bytes::from(info.to_string()), "application/json"))
        }
        ["info.geojson"] => {
            let mosaic = endpoint.resolve(engine).await?;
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
        ["assets"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let wgs_bbox = if let Some(b) = pq.bbox_param {
                let b = resolve_input_bbox(b, pq.coord_crs.as_ref())?;
                bbox_to_wgs84(b, pq.coord_crs.as_ref())?
            } else {
                mosaic.effective_bounds_wgs84()
            };
            let (_, grouped) = query_scenes_wgs84(&mosaic, wgs_bbox, pq, None).await?;
            let assets = flatten_grouped_hrefs(&grouped);
            Ok((Bytes::from(serde_json::json!(assets).to_string()), "application/json"))
        }
        ["bounds"] => {
            let mosaic = endpoint.resolve(engine).await?;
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
        ["bbox", bbox_seg] => {
            handle_mosaic_bbox(engine, endpoint, pq, bbox_seg, None, last_seg, geo_meta, x_assets)
                .await
        }
        ["bbox", bbox_seg, "assets"] => {
            let Some((raw_bbox, _)) = parse_bbox4(bbox_seg) else {
                return Err(EngineError::BadRequest("invalid bbox".into()));
            };
            let bbox = resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?;
            let mosaic = endpoint.resolve(engine).await?;
            let wgs_bbox = bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?;
            let (_, grouped) = query_scenes_wgs84(&mosaic, wgs_bbox, pq, None).await?;
            let urls = flatten_grouped_hrefs(&grouped);
            Ok((Bytes::from(serde_json::json!(urls).to_string()), "application/json"))
        }
        ["bbox", bbox_seg, dims_ext] => {
            handle_mosaic_bbox(
                engine,
                endpoint,
                pq,
                bbox_seg,
                Some(dims_ext),
                last_seg,
                geo_meta,
                x_assets,
            )
            .await
        }
        ["tiles"] => {
            let bounds = endpoint
                .resolve_optional(engine)
                .await?
                .and_then(|m| m.bounds_wgs84());
            let body =
                build_ogc_tilesets_list(host, forwarded_prefix, &prefix, raw_query, bounds)
                    .to_string();
            Ok((Bytes::from(body), "application/json"))
        }
        ["tiles", tms] => {
            let tms_def = cogzilla_tms::lookup_tms(tms)
                .ok_or_else(|| EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
            let (bounds, minz, maxz) = match endpoint.resolve_optional(engine).await? {
                Some(m) => (
                    m.bounds_wgs84(),
                    pq.minzoom.or_else(|| Some(m.minzoom())),
                    pq.maxzoom.or_else(|| Some(m.maxzoom())),
                ),
                None => (None, pq.minzoom, pq.maxzoom),
            };
            let body = build_ogc_tileset_json(
                host, forwarded_prefix, &prefix, tms_def, raw_query, bounds, minz, maxz,
            )
            .to_string();
            Ok((Bytes::from(body), "application/json"))
        }
        ["point", coord] => handle_mosaic_point(engine, endpoint, pq, &prefix, coord).await,
        ["point", coord, "assets"] => {
            let mosaic = endpoint.resolve(engine).await?;
            let Some((x, y)) = parse_point_coord(coord) else {
                return Err(EngineError::BadRequest(format!(
                    "expected /{prefix}/point/{{lon}},{{lat}}/assets"
                )));
            };
            let (lon, lat) = coord_to_lonlat(x, y, pq.coord_crs.as_ref())?;
            let (mx, my) = lonlat_deg_to_mercator(lon, lat);
            let eps = 1e-6;
            let (_, grouped) =
                query_scenes_3857(&mosaic, [mx - eps, my - eps, mx + eps, my + eps], pq, None)
                    .await?;
            let urls = flatten_grouped_hrefs(&grouped);
            Ok((Bytes::from(serde_json::json!(urls).to_string()), "application/json"))
        }
        [_, "WMTSCapabilities.xml"] | ["WMTSCapabilities.xml"] => {
            let explicit_tms = (sub.len() == 2).then_some(sub[0]);
            if let Some(tms) = explicit_tms
                && cogzilla_tms::lookup_tms(tms).is_none()
            {
                return Err(EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")));
            }
            let mosaic = endpoint.resolve(engine).await?;
            let bounds = mosaic.effective_bounds_wgs84();
            let (minz, maxz) =
                resolve_zoom_range(mosaic.minzoom(), mosaic.maxzoom(), pq.minzoom, pq.maxzoom);
            let fmt = pq.tile_format.as_deref().unwrap_or("png");
            let scale = pq.tile_scale.unwrap_or(1);
            let tile_q = filter_tile_template_query(raw_query);
            let title = endpoint.wmts_title();
            let xml = if let Some(tms) = explicit_tms {
                let reader = cogzilla_tiler::MosaicReader::new(
                    Arc::clone(&engine.tiler),
                    mosaic.as_catalog(),
                    cogzilla_tiler::MosaicQuery::default(),
                )
                .with_bounds_wgs84(bounds);
                super::dataset::serve_dataset_wmts_with_zooms(
                    &reader,
                    host,
                    &prefix,
                    tms,
                    title,
                    Some(minz),
                    Some(maxz),
                    fmt,
                    scale,
                    &tile_q,
                    raw_query,
                    pq.use_epsg,
                )
            } else {
                let entries: Vec<(&str, u8, u8)> =
                    cogzilla_tms::ALL_TMS.iter().map(|t| (t.id, minz, maxz)).collect();
                build_wmts_capabilities_multi(
                    host, &prefix, &entries, None, title, bounds, fmt, scale, &tile_q, raw_query,
                    pq.use_epsg,
                )
            };
            Ok((Bytes::from(xml), "application/xml"))
        }
        [_, "tilejson.json"] | ["tilejson.json"] => {
            let tms = if sub.len() == 2 { sub[0] } else { "WebMercatorQuad" };
            let mosaic = endpoint.resolve(engine).await?;
            let bounds = mosaic.effective_bounds_wgs84();
            let minzoom = mosaic.minzoom();
            let maxzoom = mosaic.maxzoom();
            let mut tj = serde_json::json!({
                "tilejson": "3.0.0",
                "version": mosaic.doc_version(),
                "scheme": "xyz",
                "tiles": [],
                "minzoom": minzoom,
                "maxzoom": maxzoom,
                "bounds": bounds,
                "center": [0.5 * (bounds[0] + bounds[2]), 0.5 * (bounds[1] + bounds[3]), minzoom],
                "raster_layers": {},
            });
            apply_tilejson_overrides(&mut tj, pq, host, &prefix, tms, raw_query);
            Ok((Bytes::from(tj.to_string()), "application/json"))
        }
        [_, "map.html"] | ["map.html"] => {
            let tms = if sub.len() == 2 { sub[0] } else { "WebMercatorQuad" };
            if let MosaicEndpoint::NamedCatalog { ref name } = *endpoint
                && engine.get_catalog(name).is_none()
            {
                return Err(EngineError::NotFound(format!("mosaic catalog '{name}'")));
            }
            let tj_url = format!("{forwarded_prefix}/{prefix}/{tms}/tilejson.json?{raw_query}");
            Ok((Bytes::from(build_map_html(&tj_url)), "text/html; charset=utf-8"))
        }
        ["tiles", tms, zs, xs, ys, "assets"] => {
            handle_tile_assets(engine, endpoint, pq, tms, (zs, xs, ys)).await
        }
        ["tiles", zs, xs, ys, "assets"] | [zs, xs, ys, "assets"] => {
            handle_tile_assets(engine, endpoint, pq, "WebMercatorQuad", (zs, xs, ys)).await
        }
        _ => Err(EngineError::NotFound(path.to_string())),
    }
}
