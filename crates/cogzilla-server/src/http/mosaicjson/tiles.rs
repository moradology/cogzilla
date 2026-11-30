//! Mosaic tile rendering and zonal statistics handlers.

use super::*;

fn empty_default_bands(pq: &ParsedQuery) -> u16 {
    if !pq.assets.is_empty() {
        pq.assets.len().min(16) as u16
    } else if pq.bidx.is_empty() && (pq.colormap_explicit || pq.custom_colormap_json.is_some()) {
        1
    } else {
        3
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_empty_mosaic_tile(
    mosaic: &ResolvedMosaic,
    tms: &str,
    tile: TileCoord,
    tile_wgs: [f64; 4],
    empty_as_200: bool,
    fmt: OutputFormat,
    ct: &'static str,
    auto_fmt: bool,
    out_dim: u32,
    bbox: [f64; 4],
    epsg: u16,
    bands: &BandRequest,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), EngineError> {
    if !empty_as_200 {
        let mb = mosaic.effective_bounds_wgs84();
        if !wgs84_bboxes_intersect(tile_wgs, mb) {
            return Err(EngineError::NotFound(format!(
                "Tile {tms}/{}/{}/{} is outside mosaic bounds [{:.6}, {:.6}, {:.6}, {:.6}]",
                tile.z, tile.x, tile.y, mb[0], mb[1], mb[2], mb[3]
            )));
        }
        return Err(EngineError::NoContent);
    }
    Ok(empty_mosaic_tile_response(
        fmt, ct, auto_fmt, out_dim, bbox, epsg, bands, pq,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn render_mosaic_endpoint_tile(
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
        let query_bbox = if tms_def.id == "WebMercatorQuad" {
            b
        } else {
            [-20_037_508.34, -20_037_508.34, 20_037_508.34, 20_037_508.34]
        };
        let urls_to_freshen = query_scenes_3857(&mosaic, query_bbox, pq, None)
            .await
            .map(|(_, g)| flatten_grouped_hrefs(&g))
            .unwrap_or_default();
        if !urls_to_freshen.is_empty() {
            let _ = engine.store.ensure_uris_fresh(&urls_to_freshen).await;
            engine.sync_tile_cache_epoch();
        }
    }

    let failed_assets = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let failed_assets_inner = Arc::clone(&failed_assets);
    let served_assets = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let served_assets_inner = Arc::clone(&served_assets);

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
            let query_ts = match sc {
                Some(s) if (1..=4).contains(&s) => s * 256,
                _ => pq.tile_size,
            };

            if tms != "WebMercatorQuad" {
                let tms_def = crate::tms::lookup_tms(tms)
                    .ok_or_else(|| EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
                let tb = tms_def.tile_bounds(z, x, y, pq.buffer, query_ts).ok_or_else(|| {
                    EngineError::NotFound(format!(
                        "tile coordinate ({z}/{x}/{y}) out of range for TileMatrixSet '{tms}'"
                    ))
                })?;
                let dst_crs = tms_def.crs_model()?;
                let wgs = bbox_to_wgs84(tb, Some(&dst_crs))?;
                let (_, scenes) = query_scenes_wgs84(&mosaic, wgs, pq, None).await?;
                let (mut treq, ct) = build_tile_request_for_tms(
                    Some(engine),
                    tile,
                    sc,
                    ext,
                    pq,
                    empty_default_bands(pq),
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
                    return handle_empty_mosaic_tile(
                        &mosaic, tms, tile, wgs, empty_as_200, treq.format, ct, auto_fmt, out_dim,
                        tb, tms_def.epsg, &treq.bands, pq,
                    );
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
                    if auto_fmt { "application/octet-stream" } else { ct },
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

            let buf_bbox = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, query_ts);
            let out_dim = (query_ts as f32 + 2.0 * pq.buffer).round() as u32;
            let grid = cogzilla_raster::coverage::SampleGrid::for_image(out_dim, out_dim, true);
            let (_, scenes) = query_scenes_3857(&mosaic, buf_bbox, pq, grid).await?;

            if scenes.is_empty() {
                let (treq, ct) = build_tile_request(
                    Some(engine),
                    tile,
                    sc,
                    ext,
                    pq,
                    empty_default_bands(pq),
                    cogzilla_raster::SampleType::Uint8,
                    false,
                    None,
                )?;
                validate_mosaic_tile_params(pq, treq.tile_size)?;
                let (lo0, la0) = mercator_to_lonlat_deg(buf_bbox[0], buf_bbox[1]);
                let (lo1, la1) = mercator_to_lonlat_deg(buf_bbox[2], buf_bbox[3]);
                let tile_wgs = [lo0.min(lo1), la0.min(la1), lo0.max(lo1), la0.max(la1)];
                let out_dim = (treq.tile_size as f32 + 2.0 * pq.buffer).round() as u32;
                let buf_bbox = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, treq.tile_size);
                return handle_empty_mosaic_tile(
                    &mosaic,
                    "WebMercatorQuad",
                    tile,
                    tile_wgs,
                    empty_as_200,
                    treq.format,
                    ct,
                    auto_fmt,
                    out_dim,
                    buf_bbox,
                    3857,
                    &treq.bands,
                    pq,
                );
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
    let failed = failed_assets.lock().unwrap_or_else(|e| e.into_inner()).clone();
    attach_x_failed_assets(&mut resp, &failed);
    if let (Some(z), Some(x), Some((y, sc, _))) = parsed_coords {
        attach_tile_geo_headers(&mut resp, tms, z, x, y, sc, pq);
        if resp.status() == StatusCode::OK {
            let mut ok_assets = served_assets.lock().unwrap_or_else(|e| e.into_inner()).clone();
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

pub(super) async fn handle_mosaic_statistics<B>(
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
                let empty_b1 = || {
                    let mut empty = compute_f32_band_stats(&[], "b1", &opts);
                    if let Some(o) = empty.as_object_mut() {
                        o.insert("area".into(), serde_json::Value::Null);
                    }
                    (serde_json::json!({"b1": empty}), Vec::new())
                };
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
                            Err(e) if e.is_fatal() => return Err(EngineError::Io(e)),
                            Err(_) => {}
                        }
                    }
                    return Ok(empty_b1());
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
                    Err(EngineError::NotFound(_)) if pq_c.zones_url.is_some() => Ok(empty_b1()),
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

    dispatch_mosaic_geojson_stats(
        &body_bytes,
        pq.coord_crs.as_ref(),
        pq.return_geometry,
        ndjson,
        compute_for_mask,
    )
    .await
}
