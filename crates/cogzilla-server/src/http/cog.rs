//! Thin `/cog/*` HTTP route family handler, delegating COG analytics, STAC-item assembly,
//! point queries, geometry resolution, and DEM stats to `cogzilla-tiler`.

use cogzilla_tiler::analytics::{
    CogStacItemOpts, build_cog_stac_item, compute_cog_whole_dem_stats,
    query_cogs_point_with_ortho, resolve_cog_map_crs_and_bboxes,
};
use cogzilla_tiler::ortho::{cog_tms_zoom_range_with_ortho, cog_wgs84_bounds_with_ortho};

use super::*;

pub(super) async fn handle<B>(
    ctx: RequestCtx<'_>,
    method: Method,
    sub: &[&str],
    mut pq: ParsedQuery,
    req: Request<B>,
) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let RequestCtx { engine, path, raw_query, host, forwarded_prefix, if_none_match } = ctx;
    let engine = Arc::clone(engine);
    let mut geo_meta: Option<([f64; 4], Option<u16>, bool)> = None;
    let cog_array = array_asked(&pq, sub.last());
    let cog_has_typed_retype = matches!(cog_array, Some(ArrayAsked::Typed(..)));
    let cog_urls = pq.urls.clone();
    if (method == Method::GET || method == Method::POST) && sub == ["statistics"] {
        return match handle_cog_statistics(&engine, &method, pq, req).await {
            Ok(r) => r,
            Err(e) => error_to_http_response(&e),
        };
    }
    let res: Result<(Bytes, &'static str), EngineError> = match (method.clone(), sub) {
        (Method::GET, ["info"]) => handle_cog_info(&engine, &pq, false).await,
        (Method::GET, ["info.geojson"]) => handle_cog_info(&engine, &pq, true).await,
        (Method::GET, ["bounds"]) => async {
            let ortho = pq.ortho_options();
            let cogs = open_query_urls(&engine, &pq.urls, None).await?;
            let bounds = cog_wgs84_bounds_with_ortho(&engine.tiler, &cogs[0], &ortho)?;
            let bounds = match pq.bounds_crs {
                Some((ref dst, _)) => reproject_wgs84_bounds(bounds, dst)?,
                None => bounds,
            };
            Ok((Bytes::from(serde_json::json!({ "bounds": bounds }).to_string()), "application/json"))
        }
        .await,
        (Method::GET, ["validate"]) => async {
            let cogs = open_query_urls(&engine, &pq.urls, None).await?;
            let url = pq.urls.first().map(String::as_str).unwrap_or("");
            let json = build_cog_validate(&engine.tiler, &cogs[0], url, pq.strict)?;
            Ok((Bytes::from(json.to_string()), "application/json"))
        }
        .await,
        (Method::GET, ["tiles"]) => async {
            let ortho = pq.ortho_options();
            let bounds = if !pq.urls.is_empty() {
                crate::engine::tolerate_asset_failure(open_query_urls(&engine, &pq.urls, None).await)?
                    .and_then(|cogs| cog_wgs84_bounds_with_ortho(&engine.tiler, &cogs[0], &ortho).ok())
            } else {
                None
            };
            let body = build_ogc_tilesets_list(host, forwarded_prefix, "cog", raw_query, bounds).to_string();
            Ok((Bytes::from(body), "application/json"))
        }
        .await,
        (Method::GET, ["tiles", tms]) => handle_cog_tileset(&engine, &pq, host, forwarded_prefix, tms, raw_query).await,
        (Method::GET, ["tiles", _, zs, xs, ys]) | (Method::GET, ["tiles", zs, xs, ys]) => {
            let tms = if sub.len() == 5 { sub[1] } else { "WebMercatorQuad" };
            return handle_cog_tile(
                &engine,
                &pq,
                tms,
                zs,
                xs,
                ys,
                path,
                raw_query,
                if_none_match,
                cog_array,
                cog_has_typed_retype,
                &cog_urls,
            )
            .await;
        }
        (Method::GET, [_, "tilejson.json"]) | (Method::GET, ["tilejson.json"]) => async {
            let tms = if sub.len() == 2 { sub[0] } else { "WebMercatorQuad" };
            let ortho = pq.ortho_options();
            let cogs = open_query_urls(&engine, &pq.urls, None).await?;
            let mut json = build_tilejson_with_ortho(&engine.tiler, &cogs[0], host, tms, raw_query, &ortho)?;
            apply_tilejson_overrides(&mut json, &pq, host, "cog", tms, raw_query);
            Ok((Bytes::from(json.to_string()), "application/json"))
        }
        .await,
        (Method::GET, [_, "map.html"]) | (Method::GET, ["map.html"]) | (Method::GET, ["viewer"]) => {
            let tms = if sub.len() == 2 { sub[0] } else { "WebMercatorQuad" };
            let tj_url = format!("{forwarded_prefix}/cog/{tms}/tilejson.json?{raw_query}");
            Ok((Bytes::from(build_map_html(&tj_url)), "text/html; charset=utf-8"))
        }
        (Method::GET, ["stac"]) => handle_cog_stac(&engine, &pq, raw_query).await,
        (Method::GET, ["map"]) => {
            handle_cog_map(&engine, &mut pq, cog_has_typed_retype, &mut geo_meta).await
        }
        (Method::GET, ["wms"]) => handle_cog_wms(&engine, host, raw_query, &pq, &mut geo_meta).await,
        (Method::GET, [_, "WMTSCapabilities.xml"]) | (Method::GET, ["WMTSCapabilities.xml"]) => {
            let explicit_tms = (sub.len() == 2).then_some(sub[0]);
            handle_cog_wmts(&engine, &pq, host, raw_query, explicit_tms).await
        }
        (Method::POST, ["points"]) => async {
            let body_bytes = read_limited_body(req.into_body()).await?;
            analytics::handle_cog_points(&engine, &pq, &body_bytes).await
        }
        .await,
        (Method::POST, ["profile"]) => async {
            let body_bytes = read_limited_body(req.into_body()).await?;
            analytics::handle_cog_profile(&engine, &pq, raw_query, &body_bytes).await
        }
        .await,
        (Method::GET, ["contours"]) => contours::handle_cog_contours(&engine, &pq).await,
        (Method::GET, ["point", coord]) => handle_cog_point(&engine, &pq, coord).await,
        (Method::GET, [p]) if *p == "preview" || p.starts_with("preview.") => {
            handle_cog_preview(&engine, &mut pq, p.strip_prefix("preview."), None, cog_has_typed_retype, &mut geo_meta).await
        }
        (Method::GET, ["preview", dims_ext]) => match parse_wxh_ext(dims_ext) {
            Ok((w, h, ext_opt)) => {
                handle_cog_preview(&engine, &mut pq, ext_opt, Some((w, h)), cog_has_typed_retype, &mut geo_meta).await
            }
            Err(e) => Err(EngineError::BadRequest(e)),
        },
        (Method::GET, ["bbox", bbox_seg]) => match parse_bbox4(bbox_seg) {
            Some((raw_bbox, ext_opt)) => {
                handle_cog_bbox(&engine, &mut pq, raw_bbox, ext_opt, None, cog_has_typed_retype, &mut geo_meta).await
            }
            None => Err(EngineError::BadRequest("expected /cog/bbox/{minx},{miny},{maxx},{maxy}.{ext}".into())),
        },
        (Method::GET, ["bbox", bbox_seg, dims_ext]) => match (parse_bbox4(bbox_seg), parse_wxh_ext(dims_ext)) {
            (Some((raw_bbox, _)), Ok((w, h, ext_opt))) => {
                handle_cog_bbox(&engine, &mut pq, raw_bbox, ext_opt, Some((w, h)), cog_has_typed_retype, &mut geo_meta).await
            }
            (None, _) => Err(EngineError::BadRequest("invalid bbox coordinates".into())),
            (_, Err(e)) => Err(EngineError::BadRequest(e)),
        },
        (Method::POST, [f]) if *f == "feature" || f.starts_with("feature.") => {
            handle_cog_feature(&engine, &mut pq, req, f.strip_prefix("feature."), None, cog_has_typed_retype, &mut geo_meta).await
        }
        (Method::POST, ["feature", dims_ext]) => match parse_wxh_ext(dims_ext) {
            Ok((w, h, ext_opt)) => {
                handle_cog_feature(&engine, &mut pq, req, ext_opt, Some((w, h)), cog_has_typed_retype, &mut geo_meta).await
            }
            Err(e) => Err(EngineError::BadRequest(e)),
        },
        (_, ["statistics"]) => Err(EngineError::MethodNotAllowed("GET, POST, HEAD")),
        (_, [f]) if *f == "feature" || f.starts_with("feature.") => Err(EngineError::MethodNotAllowed("POST")),
        (_, ["feature", _]) | (_, ["points"]) | (_, ["profile"]) => Err(EngineError::MethodNotAllowed("POST")),
        (_, ["info"] | ["info.geojson"] | ["bounds"] | ["validate"] | ["stac"] | ["tiles"] | ["tiles", ..] | ["contours"] | ["point", _] | ["preview", ..] | ["bbox", ..] | ["map"] | ["wms"] | ["viewer"] | ["tilejson.json"] | [_, "tilejson.json"] | ["map.html"] | [_, "map.html"] | ["WMTSCapabilities.xml"] | [_, "WMTSCapabilities.xml"]) => {
            Err(EngineError::MethodNotAllowed("GET, HEAD"))
        }
        _ => Err(EngineError::NotFound(path.to_string())),
    };
    let res = match res {
        Ok((data, ct)) => Ok((cog_array_in_its_type(&engine, cog_array, &cog_urls, data).await, ct)),
        Err(e) => Err(e),
    };
    let mut resp = to_http_response(&engine, res, if_none_match);
    if let Some((bbox, epsg, is_crs84)) = geo_meta {
        attach_geo_headers(&mut resp, bbox, epsg, is_crs84);
    }
    resp
}

async fn handle_cog_info(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    as_geojson: bool,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq.ortho_options();
    let cogs = open_query_urls(engine, &pq.urls, None).await?;
    let mut json = if as_geojson {
        build_cog_info_geojson_with_ortho(&engine.tiler, &cogs[0], &ortho)?
    } else {
        build_cog_info_with_ortho(&engine.tiler, &cogs[0], &ortho)?
    };
    if let Some((ref dst, dst_epsg)) = pq.bounds_crs {
        let wgs = cog_wgs84_bounds_with_ortho(&engine.tiler, &cogs[0], &ortho)?;
        let rep = reproject_wgs84_bounds(wgs, dst)?;
        let crs_uri = format!("http://www.opengis.net/def/crs/EPSG/0/{dst_epsg}");
        let target = if as_geojson { &mut json["properties"] } else { &mut json };
        target["bounds"] = serde_json::json!(rep);
        target["crs"] = serde_json::json!(crs_uri);
    }
    let ct = if as_geojson { "application/geo+json" } else { "application/json" };
    Ok((Bytes::from(json.to_string()), ct))
}

async fn handle_cog_tileset(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    host: &str,
    forwarded_prefix: &str,
    tms: &str,
    raw_query: &str,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq.ortho_options();
    let tms_def = cogzilla_tms::lookup_tms(tms)
        .ok_or_else(|| EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
    let (bounds, minz, maxz) = if !pq.urls.is_empty()
        && let Some(cogs) =
            crate::engine::tolerate_asset_failure(open_query_urls(engine, &pq.urls, None).await)?
        && let (Ok(wb), Ok((dmin, dmax))) = (
            cog_wgs84_bounds_with_ortho(&engine.tiler, &cogs[0], &ortho),
            cog_tms_zoom_range_with_ortho(&engine.tiler, &cogs[0], tms, &ortho),
        )
    {
        let (mn, mx) = resolve_zoom_range(dmin, dmax, pq.minzoom, pq.maxzoom);
        (Some(wb), Some(mn), Some(mx))
    } else {
        (None, pq.minzoom, pq.maxzoom)
    };
    let body = build_ogc_tileset_json(host, forwarded_prefix, "cog", tms_def, raw_query, bounds, minz, maxz).to_string();
    Ok((Bytes::from(body), "application/json"))
}

#[allow(clippy::too_many_arguments)]
async fn handle_cog_tile(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    tms: &str,
    zs: &str,
    xs: &str,
    ys: &str,
    path: &str,
    raw_query: &str,
    if_none_match: Option<&str>,
    cog_array: Option<ArrayAsked>,
    cog_has_typed_retype: bool,
    cog_urls: &[String],
) -> Resp {
    let cache_key = format!("{path}?{raw_query}");
    if let Err(e) = engine.store.ensure_uris_fresh(&pq.urls).await {
        engine.sync_tile_cache_epoch();
        return error_to_http_response(&EngineError::Io(e));
    }
    engine.sync_tile_cache_epoch();
    if let (Some(z), Some(x), Some((y, sc, Some(ext)))) =
        (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys))
        && let Some(vfmt) = cogzilla_tiler::vector::VectorTileFormat::from_ext(ext)
    {
        let cached = engine
            .tile_cache
            .get_or_render(cache_key, || {
                contours::handle_cog_vector_tile(engine, pq, tms, TileCoord { z, x, y }, sc, vfmt)
            })
            .await;
        return to_http_response_cached(engine, cached, if_none_match);
    }
    let cached = engine
        .tile_cache
        .get_or_render_with_etag(cache_key, || {
            cog_tile_in_its_type(engine, cog_array.clone(), cog_urls, async {
                render_cog_raster_tile(engine, pq, tms, zs, xs, ys, cog_has_typed_retype).await
            })
        })
        .await;
    let mut resp = to_http_response_cached(engine, cached, if_none_match);
    if let (Some(z), Some(x), Some((y, sc, _))) =
        (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys))
    {
        attach_tile_geo_headers(&mut resp, tms, z, x, y, sc, pq);
    }
    resp
}

async fn render_cog_raster_tile(
    engine: &Arc<TileEngine>,
    pq_orig: &ParsedQuery,
    tms: &str,
    zs: &str,
    xs: &str,
    ys: &str,
    cog_has_typed_retype: bool,
) -> Result<(Bytes, &'static str, Option<String>), EngineError> {
    let mut pq = pq_orig.clone();
    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let (Some(z), Some(x), Some((y, sc, ext))) =
        (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys))
    else {
        return Err(EngineError::BadRequest("invalid z/x/y tile coord".into()));
    };
    let db = if cogs.len() > 1 { cogs.len() as u16 } else { cogs[0].index.full_res().samples_per_pixel };
    let st = widest_sample_type(&cogs);
    let (mut treq, ct, auto_etag) = build_resolved_tile_request_for_tms(
        engine, TileCoord { z, x, y }, sc, ext, &mut pq, &cogs, None, db, st, tms, true,
    )
    .await?;
    if pq.unscale {
        apply_unscale_cogs(&mut treq.bands, &cogs, None);
    }
    if matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy) {
        treq.format = geotiff_render_format(treq.format, ct, &pq, Some(&cogs[0]), &treq.bands, st, true);
    }
    let ortho = pq.ortho_options();
    let mut any_intersects = false;
    for c in &cogs {
        if tile_intersects_cog_with_ortho(engine, c, tms, TileCoord { z, x, y }, pq.buffer, treq.tile_size, &ortho)? {
            any_intersects = true;
            break;
        }
    }
    if !any_intersects {
        let b = cog_wgs84_bounds_with_ortho(&engine.tiler, &cogs[0], &ortho)
            .unwrap_or([-180.0, -90.0, 180.0, 90.0]);
        return Err(EngineError::NotFound(format!(
            "Tile {tms}/{z}/{x}/{y} is outside dataset bounds [{:.6}, {:.6}, {:.6}, {:.6}]",
            b[0], b[1], b[2], b[3]
        )));
    }
    let needs_general_path = tms != "WebMercatorQuad"
        || pq.buffer > 0.0
        || pq.nodata.is_some()
        || pq.custom_colormap_json.is_some()
        || (!pq.return_mask
            && (matches!(treq.format, OutputFormat::Npy | OutputFormat::NpyF64)
                || cogs.iter().any(|c| cogzilla_io::ifd_has_alpha_or_mask(c.index.full_res()))))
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
        || matches!(
            treq.bands,
            BandRequest::CustomExprRgb { .. }
                | BandRequest::CustomExprMulti { .. }
                | BandRequest::MultiBand { .. }
                | BandRequest::Pansharpen { .. }
        )
        || (treq.tile_size != 256 && treq.tile_size != 512)
        || has_embedded_palette(&pq, &cogs[0], &treq.bands)
        || !crate::engine::cogs_share_base_grid(&cogs);

    let auto_fmt = ext.is_none() && pq.format_param.is_none();
    if auto_fmt {
        treq.format = OutputFormat::RawRgba;
    } else if wants_u16_png(treq.format, ct, &pq, Some(&cogs[0]), &treq.bands, st) {
        treq.format = OutputFormat::RawF32;
    }
    if let Some(ref cf_str) = pq.color_formula {
        ColorFormula::parse(cf_str).map_err(EngineError::BadRequest)?;
    }

    if needs_general_path {
        let custom_lut = resolve_custom_lut(&pq, &cogs[0], &treq.bands)?;
        let cf = pq.parse_color_formula()?;
        let out_dim = (treq.tile_size as f32 + 2.0 * pq.buffer).round() as u32;
        let (data, bbox, epsg) = if tms != "WebMercatorQuad" {
            let tms_def = cogzilla_tms::lookup_tms(tms)
                .ok_or_else(|| EngineError::BadRequest(format!("unsupported TMS '{tms}'")))?;
            let bbox = tms_def.tile_bounds(z, x, y, pq.buffer, treq.tile_size).ok_or_else(|| {
                EngineError::NotFound(format!("Tile {z}/{x}/{y} is outside {tms} matrix"))
            })?;
            let dst_crs = tms_def.crs_model()?;
            let d = render_crs_bbox_with_ortho(&engine.tiler, &cogs, bbox, &dst_crs, out_dim, out_dim, None, &treq.bands, treq.resample,
                treq.format, pq.nodata, custom_lut.as_ref(), cf.as_ref(), pq.return_mask, pq.unscale, &ortho,
            )
            .await?;
            (d, bbox, tms_def.epsg)
        } else {
            let bbox_3857 = web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, treq.tile_size);
            let d = render_mercator_bbox_with_ortho(&engine.tiler, &cogs, bbox_3857, out_dim, out_dim, &treq.bands, treq.resample, treq.format,
                pq.nodata, custom_lut.as_ref(), cf.as_ref(), pq.return_mask, pq.unscale, &ortho,
            )
            .await?;
            (d, bbox_3857, 3857u16)
        };
        let (out_bytes, out_ct) = finalize_image_output(
            data, ct, treq.format, auto_fmt, out_dim, out_dim, bbox, epsg, pq.jpeg_quality,
            pq.return_mask, geotiff_stage_options(&pq, treq.format, ct, cog_has_typed_retype),
        );
        return Ok((out_bytes, out_ct, auto_etag));
    }

    let bbox = web_mercator_buffered_3857_bbox(z, x, y, 0.0, treq.tile_size);
    if (pq.color_formula.is_some() || !pq.return_mask)
        && !matches!(treq.format, OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64)
    {
        let cf = pq.parse_color_formula()?;
        let orig_format = treq.format;
        treq.format = OutputFormat::RawRgba;
        let raw = engine.tiler.render_multi_cog_tile_with_ortho(&cogs, &treq, &ortho).await?;
        let dim = treq.tile_size as usize;
        let buf = if let Some(cf) = cf {
            let mut b = raw.to_vec();
            cf.apply_buffer_in_place(&mut b, 4);
            Bytes::from(b)
        } else {
            raw
        };
        if auto_fmt {
            let (out_bytes, out_ct) = encode_auto_image(dim, dim, &buf, pq.jpeg_quality, pq.return_mask);
            return Ok((out_bytes, out_ct, auto_etag));
        }
        let encoded = encode_rgba_output(dim, dim, &buf, orig_format, pq.return_mask);
        let data = wrap_geotiff_fmt(
            encoded, ct, orig_format, treq.tile_size, treq.tile_size, bbox, 3857,
            pq.return_mask, pq.geotiff_write_options(),
        );
        return Ok((data, ct, auto_etag));
    }

    let data = engine.tiler.render_multi_cog_tile_with_ortho(&cogs, &treq, &ortho).await?;
    let (out_bytes, out_ct) = finalize_image_output(
        data, ct, treq.format, auto_fmt, treq.tile_size, treq.tile_size, bbox, 3857,
        pq.jpeg_quality, pq.return_mask, geotiff_stage_options(&pq, treq.format, ct, cog_has_typed_retype),
    );
    Ok((out_bytes, out_ct, auto_etag))
}

async fn handle_cog_stac(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    raw_query: &str,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq.ortho_options();
    let cogs = open_query_urls(engine, &pq.urls, None).await?;
    let mut opts = CogStacItemOpts {
        id: None,
        collection: None,
        collection_url: None,
        asset_name: None,
        asset_href: None,
        asset_media_type: None,
        asset_roles: Vec::new(),
        extensions: Vec::new(),
        datetime: String::new(),
        with_proj: true,
        with_raster: true,
        with_eo: true,
    };
    for pair in raw_query.split('&').filter(|p| !p.is_empty()) {
        if let Some((k, v)) = pair.split_once('=') {
            let dec = percent_decode(v);
            match query_key(k).as_ref() {
                "id" if !dec.is_empty() => opts.id = Some(dec),
                "collection" if !dec.is_empty() => opts.collection = Some(dec),
                "collection_url" if !dec.is_empty() => opts.collection_url = Some(dec),
                "asset_name" if !dec.is_empty() => opts.asset_name = Some(dec),
                "asset_href" if !dec.is_empty() => opts.asset_href = Some(dec),
                "asset_media_type" if !dec.is_empty() => opts.asset_media_type = Some(dec),
                "asset_roles" => opts.asset_roles.extend(dec.split(',').map(str::trim).filter(|s| !s.is_empty()).map(String::from)),
                "extensions" => opts.extensions.extend(dec.split(',').map(str::trim).filter(|s| !s.is_empty()).map(String::from)),
                "datetime" if !dec.is_empty() => opts.datetime = dec,
                "with_proj" => opts.with_proj = parse_bool_param(v).ok_or_else(|| EngineError::BadRequest(format!("invalid with_proj={dec}: expected boolean")))?,
                "with_raster" => opts.with_raster = parse_bool_param(v).ok_or_else(|| EngineError::BadRequest(format!("invalid with_raster={dec}: expected boolean")))?,
                "with_eo" => opts.with_eo = parse_bool_param(v).ok_or_else(|| EngineError::BadRequest(format!("invalid with_eo={dec}: expected boolean")))?,
                _ => {}
            }
        }
    }
    if opts.datetime.is_empty() {
        opts.datetime = utc_now_rfc3339();
    }
    let item = build_cog_stac_item(&engine.tiler, &cogs[0], &ortho, opts).await?;
    Ok((Bytes::from(item.to_string()), "application/geo+json"))
}

async fn handle_cog_map(
    engine: &Arc<TileEngine>,
    pq: &mut ParsedQuery,
    cog_has_typed_retype: bool,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq.ortho_options();
    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let rpc_active = cogzilla_tiler::ortho::resolve_cog_rpc(&cogs[0], &ortho)?.is_some();
    let full = cogs[0].index.full_res();
    let (fmt, ct) = parse_ext_format(pq.format_param.as_deref().unwrap_or("png"), pq.webp_quality, pq.jpeg_quality)?;
    let resolved_raw = match pq.bbox_param {
        Some(raw) => Some(resolve_input_bbox(raw, pq.bbox_crs.as_ref().map(|(c, _)| c))?),
        None => None,
    };
    let (native_crs, native_epsg, native_bounds) =
        dataset_native_crs_and_bounds_with_ortho(engine, &cogs[0], &ortho)?;
    let (dst_crs, dst_epsg, used_native_crs, wgs_bbox, out_bbox) = resolve_cog_map_crs_and_bboxes(
        &engine.tiler,
        &cogs[0],
        &ortho,
        native_crs,
        native_epsg,
        native_bounds,
        pq.dst_crs.clone().or_else(|| pq.bounds_crs.clone()),
        ct == GEOTIFF_CONTENT_TYPE,
        resolved_raw,
        pq.bbox_crs.as_ref(),
    )?;
    let (out_w, out_h) = if used_native_crs && !rpc_active {
        let px_x = full.pixel_to_crs.a.hypot(full.pixel_to_crs.d).max(1e-12);
        let px_y = full.pixel_to_crs.b.hypot(full.pixel_to_crs.e).max(1e-12);
        let (nat_w_f, nat_h_f) = ((out_bbox[2] - out_bbox[0]).abs() / px_x, (out_bbox[3] - out_bbox[1]).abs() / px_y);
        if pq.width.is_some() || pq.height.is_some() {
            resolve_query_dims_f64(nat_w_f, nat_h_f, pq.width, pq.height)
        } else {
            let (nat_w, nat_h) = (nat_w_f.round().clamp(1.0, 4096.0) as u32, nat_h_f.round().clamp(1.0, 4096.0) as u32);
            let cap = pq.max_size.clamp(1, 4096);
            if nat_w.max(nat_h) <= cap {
                (nat_w, nat_h)
            } else if nat_w >= nat_h {
                (cap, ((nat_h as f64 / nat_w as f64) * cap as f64).ceil().clamp(1.0, cap as f64) as u32)
            } else {
                (((nat_w as f64 / nat_h as f64) * cap as f64).ceil().clamp(1.0, cap as f64) as u32, cap)
            }
        }
    } else {
        resolve_bbox_query_dims_with_ortho(engine, &cogs[0], &dst_crs, wgs_bbox, out_bbox, pq.max_size, pq.width, pq.height, &ortho)
    };
    let db = if cogs.len() > 1 { cogs.len() as u16 } else { data_band_count(full) };
    let st = widest_sample_type(&cogs);
    let mut bands = build_resolved_band_request_for_output(engine, pq, &cogs, None, db, st, fmt, ct).await?;
    let fmt = render_output_format(fmt, ct, pq, Some(&cogs[0]), &bands, st, cogs.len() == 1);
    if pq.unscale {
        apply_unscale_cogs(&mut bands, &cogs, None);
    }
    let custom_lut = resolve_custom_lut(pq, &cogs[0], &bands)?;
    let cf = pq.parse_color_formula()?;
    let resample = resolve_resample(Some(engine), pq, Some(&cogs[0]), dst_epsg.unwrap_or(0));
    let data = render_crs_bbox_with_ortho(&engine.tiler, &cogs, out_bbox, &dst_crs, out_w, out_h, None, &bands, resample, fmt,
        pq.nodata, custom_lut.as_ref(), cf.as_ref(), pq.return_mask, pq.unscale, &ortho,
    )
    .await?;
    let data = wrap_geotiff_fmt(
        data, ct, fmt, out_w, out_h, out_bbox, dst_epsg.unwrap_or(4326),
        pq.return_mask, geotiff_stage_options(pq, fmt, ct, cog_has_typed_retype),
    );
    *geo_meta = Some((out_bbox, dst_epsg, false));
    Ok((data, ct))
}

async fn handle_cog_wmts(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    host: &str,
    raw_query: &str,
    explicit_tms: Option<&str>,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq.ortho_options();
    if let Some(tms) = explicit_tms
        && cogzilla_tms::lookup_tms(tms).is_none()
    {
        return Err(EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")));
    }
    let cogs = open_query_urls(engine, &pq.urls, None).await?;
    let bounds = cog_wgs84_bounds_with_ortho(&engine.tiler, &cogs[0], &ortho)?;
    let fmt = pq.tile_format.as_deref().unwrap_or("png");
    let scale = pq.tile_scale.unwrap_or(1);
    let tile_q = filter_tile_template_query(raw_query);
    let xml = if let Some(tms) = explicit_tms {
        let (dmin, dmax) = cog_tms_zoom_range_with_ortho(&engine.tiler, &cogs[0], tms, &ortho)?;
        let (minz, maxz) = resolve_zoom_range(dmin, dmax, pq.minzoom, pq.maxzoom);
        build_wmts_capabilities(host, "cog", tms, "Cloud Optimized GeoTIFF", bounds, minz, maxz, fmt, scale, &tile_q, raw_query, pq.use_epsg)
    } else {
        let entries: Vec<(&str, u8, u8)> = cogzilla_tms::ALL_TMS
            .iter()
            .filter_map(|t| {
                cog_tms_zoom_range_with_ortho(&engine.tiler, &cogs[0], t.id, &ortho)
                    .ok()
                    .map(|(dmin, dmax)| {
                        let (z0, z1) = resolve_zoom_range(dmin, dmax, pq.minzoom, pq.maxzoom);
                        (t.id, z0, z1)
                    })
            })
            .collect();
        build_wmts_capabilities_multi(host, "cog", &entries, None, "Cloud Optimized GeoTIFF", bounds, fmt, scale, &tile_q, raw_query, pq.use_epsg)
    };
    Ok((Bytes::from(xml), "application/xml"))
}

async fn handle_cog_point(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    coord: &str,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq.ortho_options();
    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let Some((x, y)) = parse_point_coord(coord) else {
        return Err(EngineError::BadRequest("expected /cog/point/{lon},{lat}".into()));
    };
    let (lon, lat) = coord_to_lonlat(x, y, pq.coord_crs.as_ref())?;
    let mut json =
        query_cogs_point_with_ortho(&engine.tiler, &cogs, lon, lat, pq.unscale, pq.nodata, &ortho)
            .await?;
    if pq.coord_crs.is_some() {
        json["coordinates"] = serde_json::json!([x, y]);
    }
    apply_point_filters(&mut json, pq.expr_raw.as_deref(), &pq.bidx)?;
    Ok((Bytes::from(json.to_string()), "application/json"))
}

async fn handle_cog_preview(
    engine: &Arc<TileEngine>,
    pq: &mut ParsedQuery,
    ext_opt: Option<&str>,
    explicit_dims: Option<(u32, u32)>,
    cog_has_typed_retype: bool,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq.ortho_options();
    let auto_fmt = explicit_dims.is_none() && ext_opt.is_none() && pq.format_param.is_none();
    let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let db = if cogs.len() > 1 { cogs.len() as u16 } else { data_band_count(cogs[0].index.full_res()) };
    let (fmt, ct) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality)?;
    let st = widest_sample_type(&cogs);
    let mut bands = build_resolved_band_request_for_output(engine, pq, &cogs, None, db, st, fmt, ct).await?;
    let grid_cog = target_grid_cog(&cogs, &bands);
    let full = grid_cog.index.full_res();
    let is_georef = grid_cog.index.is_georeferenced;
    if !is_georef && pq.dst_crs.is_some() {
        let _ = engine.get_or_build_crs(grid_cog)?;
    }
    let rpc_active = cogzilla_tiler::ortho::resolve_cog_rpc(grid_cog, &ortho)?.is_some();
    let (crs_opt, bbox) = if is_georef {
        let crs = engine.get_or_build_crs(grid_cog)?;
        let b = cog_wgs84_bounds_with_ortho(&engine.tiler, grid_cog, &ortho)?;
        (Some(crs), b)
    } else {
        (None, [0.0, 0.0, full.width as f64, full.height as f64])
    };
    let fmt = if auto_fmt {
        OutputFormat::RawRgba
    } else {
        render_output_format(fmt, ct, pq, Some(&cogs[0]), &bands, st, cogs.len() == 1)
    };
    if pq.unscale {
        apply_unscale_cogs(&mut bands, &cogs, None);
    }
    let custom_lut = resolve_custom_lut(pq, &cogs[0], &bands)?;
    let cf = pq.parse_color_formula()?;
    let (data, out_bbox, out_w, out_h, out_epsg) = if let Some((ref dst_crs, dst_epsg)) = pq.dst_crs {
        let dst_bbox = reproject_wgs84_bounds(bbox, dst_crs)?;
        let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
            resolve_bbox_query_dims_with_ortho(engine, grid_cog, dst_crs, bbox, dst_bbox, pq.max_size, pq.width, pq.height, &ortho)
        });
        let rs = resolve_resample(Some(engine), pq, Some(grid_cog), dst_epsg);
        let d = render_crs_bbox_with_ortho(&engine.tiler, &cogs, dst_bbox, dst_crs, out_w, out_h, None, &bands, rs, fmt,
            pq.nodata, custom_lut.as_ref(), cf.as_ref(), pq.return_mask, pq.unscale, &ortho,
        )
        .await?;
        (d, dst_bbox, out_w, out_h, dst_epsg)
    } else {
        let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
            let scale = (pq.max_size as f64) / (full.width.max(full.height) as f64);
            let def_w = ((full.width as f64 * scale.min(1.0)).ceil() as u32).max(1);
            let def_h = ((full.height as f64 * scale.min(1.0)).ceil() as u32).max(1);
            resolve_query_dims(def_w, def_h, pq.width, pq.height)
        });
        let (nat_epsg, nat_bbox) = cog_native_epsg_and_bounds(grid_cog);
        let north_up = full.pixel_to_crs.is_axis_aligned() && full.pixel_to_crs.a > 0.0 && full.pixel_to_crs.e < 0.0;
        if !is_georef {
            if ct == GEOTIFF_CONTENT_TYPE {
                return Err(EngineError::BadRequest("GeoTIFF output requires a georeferenced dataset; use .png, .jpg, .webp, or .npy".into()));
            }
            let d = render_native_preview(&engine.tiler, &cogs, bbox, out_w, out_h, &bands, pq.resample, fmt, pq.nodata, custom_lut.as_ref(), cf.as_ref(), pq.return_mask, pq.unscale).await?;
            (d, bbox, out_w, out_h, 4326)
        } else if (ct == GEOTIFF_CONTENT_TYPE && (nat_epsg.is_none() || rpc_active))
            || (rpc_active && ortho.is_explicitly_requested())
        {
            let rs = resolve_resample(Some(engine), pq, Some(grid_cog), 4326);
            let d = render_wgs84_bbox_with_ortho(&engine.tiler, &cogs, bbox, out_w, out_h, None, &bands, rs, fmt, pq.nodata, custom_lut.as_ref(), cf.as_ref(), pq.return_mask, pq.unscale, &ortho).await?;
            (d, bbox, out_w, out_h, 4326)
        } else if ct == GEOTIFF_CONTENT_TYPE && !north_up {
            let d = render_crs_bbox_with_ortho(&engine.tiler, &cogs, nat_bbox, crs_opt.as_ref().unwrap(), out_w, out_h, None, &bands, pq.resample, fmt, pq.nodata, custom_lut.as_ref(), cf.as_ref(), pq.return_mask, pq.unscale, &ortho).await?;
            (d, nat_bbox, out_w, out_h, nat_epsg.unwrap_or(4326))
        } else {
            let d = render_native_preview(&engine.tiler, &cogs, bbox, out_w, out_h, &bands, pq.resample, fmt, pq.nodata, custom_lut.as_ref(), cf.as_ref(), pq.return_mask, pq.unscale).await?;
            (d, nat_bbox, out_w, out_h, nat_epsg.unwrap_or(4326))
        }
    };
    let (data, ct) = finalize_image_output(
        data, ct, fmt, auto_fmt, out_w, out_h, out_bbox, out_epsg, pq.jpeg_quality,
        pq.return_mask, geotiff_stage_options(pq, fmt, ct, cog_has_typed_retype),
    );
    if is_georef {
        *geo_meta = Some((out_bbox, Some(out_epsg), false));
    }
    Ok((data, ct))
}

#[allow(clippy::too_many_arguments)]
async fn handle_cog_bbox(
    engine: &Arc<TileEngine>,
    pq: &mut ParsedQuery,
    raw_bbox: [f64; 4],
    ext_opt: Option<&str>,
    explicit_dims: Option<(u32, u32)>,
    cog_has_typed_retype: bool,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq.ortho_options();
    let bbox = resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?;
    let auto_fmt = explicit_dims.is_none() && ext_opt.is_none() && pq.format_param.is_none();
    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let db = if cogs.len() > 1 { cogs.len() as u16 } else { data_band_count(cogs[0].index.full_res()) };
    let (fmt, ct) = parse_ext_format(ext_opt.or(pq.format_param.as_deref()).unwrap_or("png"), pq.webp_quality, pq.jpeg_quality)?;
    let st = widest_sample_type(&cogs);
    let mut bands = build_resolved_band_request_for_output(engine, pq, &cogs, None, db, st, fmt, ct).await?;
    let fmt = if auto_fmt {
        OutputFormat::RawRgba
    } else {
        render_output_format(fmt, ct, pq, Some(&cogs[0]), &bands, st, cogs.len() == 1)
    };
    if pq.unscale {
        apply_unscale_cogs(&mut bands, &cogs, None);
    }
    let custom_lut = resolve_custom_lut(pq, &cogs[0], &bands)?;
    let cf = pq.parse_color_formula()?;
    let grid_cog = target_grid_cog(&cogs, &bands);
    let wgs_bbox = bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?;
    let bbox_max = effective_bbox_max_size(pq);
    let target_dst = resolve_bbox_dst_crs(pq)
        .filter(|(_, e)| *e != 4326 && *e != 3857)
        .or_else(|| pq.dst_crs.clone());

    let (data, out_bbox, out_w, out_h, epsg) = if let Some((dst_crs, dst_epsg)) = target_dst {
        let dst_bbox = if pq.coord_crs_epsg == Some(dst_epsg) { bbox } else { reproject_wgs84_bounds(wgs_bbox, &dst_crs)? };
        let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
            resolve_bbox_query_dims_with_ortho(engine, grid_cog, &dst_crs, wgs_bbox, dst_bbox, bbox_max, pq.width, pq.height, &ortho)
        });
        let rs = resolve_resample(Some(engine), pq, Some(grid_cog), dst_epsg);
        let d = render_crs_bbox_with_ortho(&engine.tiler, &cogs, dst_bbox, &dst_crs, out_w, out_h, None, &bands, rs, fmt, pq.nodata, custom_lut.as_ref(), cf.as_ref(), pq.return_mask, pq.unscale, &ortho).await?;
        (d, dst_bbox, out_w, out_h, dst_epsg)
    } else if pq.coord_crs_3857 {
        let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
            resolve_bbox_query_dims_with_ortho(engine, grid_cog, &cogzilla_proj::CrsModel::Epsg3857, wgs_bbox, bbox, bbox_max, pq.width, pq.height, &ortho)
        });
        let rs = resolve_resample(Some(engine), pq, Some(grid_cog), 3857);
        let d = render_mercator_bbox_with_ortho(&engine.tiler, &cogs, bbox, out_w, out_h, &bands, rs, fmt, pq.nodata, custom_lut.as_ref(), cf.as_ref(), pq.return_mask, pq.unscale, &ortho).await?;
        (d, bbox, out_w, out_h, 3857u16)
    } else {
        let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
            resolve_bbox_query_dims_with_ortho(engine, grid_cog, &cogzilla_proj::CrsModel::Geographic, wgs_bbox, wgs_bbox, bbox_max, pq.width, pq.height, &ortho)
        });
        let rs = resolve_resample(Some(engine), pq, Some(grid_cog), 4326);
        let d = render_wgs84_bbox_with_ortho(&engine.tiler, &cogs, wgs_bbox, out_w, out_h, None, &bands, rs, fmt, pq.nodata, custom_lut.as_ref(), cf.as_ref(), pq.return_mask, pq.unscale, &ortho).await?;
        (d, wgs_bbox, out_w, out_h, 4326u16)
    };
    let (data, ct) = finalize_image_output(
        data, ct, fmt, auto_fmt, out_w, out_h, out_bbox, epsg, pq.jpeg_quality,
        pq.return_mask, geotiff_stage_options(pq, fmt, ct, cog_has_typed_retype),
    );
    *geo_meta = Some((out_bbox, Some(epsg), false));
    Ok((data, ct))
}

#[allow(clippy::too_many_arguments)]
async fn handle_cog_feature<B>(
    engine: &Arc<TileEngine>,
    pq: &mut ParsedQuery,
    req: Request<B>,
    ext_opt: Option<&str>,
    explicit_dims: Option<(u32, u32)>,
    cog_has_typed_retype: bool,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let ortho = pq.ortho_options();
    let auto_fmt = explicit_dims.is_none() && ext_opt.is_none() && pq.format_param.is_none();
    let body_bytes = read_limited_body(req.into_body()).await?;
    let geojson: serde_json::Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    let (mask, bbox) = PolygonMask::from_geojson_in_crs(&geojson, pq.coord_crs.as_ref())?;
    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let db = if cogs.len() > 1 { cogs.len() as u16 } else { data_band_count(cogs[0].index.full_res()) };
    let (fmt, ct) = parse_ext_format(ext_opt.or(pq.format_param.as_deref()).unwrap_or("png"), pq.webp_quality, pq.jpeg_quality)?;
    let st = widest_sample_type(&cogs);
    let mut bands = build_resolved_band_request_for_output(engine, pq, &cogs, None, db, st, fmt, ct).await?;
    let fmt = if auto_fmt {
        OutputFormat::RawRgba
    } else {
        render_output_format(fmt, ct, pq, Some(&cogs[0]), &bands, st, cogs.len() == 1)
    };
    if pq.unscale {
        apply_unscale_cogs(&mut bands, &cogs, None);
    }
    let custom_lut = resolve_custom_lut(pq, &cogs[0], &bands)?;
    let cf = pq.parse_color_formula()?;
    let grid_cog = target_grid_cog(&cogs, &bands);
    let eff_dst = resolve_bbox_dst_crs(pq);
    let resample = resolve_resample(Some(engine), pq, Some(grid_cog), eff_dst.as_ref().map(|(_, e)| *e).unwrap_or(4326));
    let mask_opt = pq.shape_mask.then_some(&mask);
    let feat_max = effective_bbox_max_size(pq);
    let (data, out_bbox, out_w, out_h, out_epsg) = if let Some((ref dst_crs, dst_epsg)) = eff_dst {
        let dst_bbox = if pq.coord_crs_epsg == Some(dst_epsg) {
            mask.raw_bbox
        } else if let Some(b) = mask.bbox_in_crs(dst_crs) {
            b
        } else {
            reproject_wgs84_bounds(bbox, dst_crs)?
        };
        let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
            resolve_bbox_query_dims_with_ortho(engine, grid_cog, dst_crs, bbox, dst_bbox, feat_max, pq.width, pq.height, &ortho)
        });
        let d = render_crs_bbox_with_ortho(&engine.tiler, &cogs, dst_bbox, dst_crs, out_w, out_h, mask_opt, &bands, resample, fmt, pq.nodata, custom_lut.as_ref(), cf.as_ref(), pq.return_mask, pq.unscale, &ortho).await?;
        (d, dst_bbox, out_w, out_h, dst_epsg)
    } else {
        let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
            resolve_bbox_query_dims_with_ortho(engine, grid_cog, &cogzilla_proj::CrsModel::Geographic, bbox, bbox, feat_max, pq.width, pq.height, &ortho)
        });
        let d = render_wgs84_bbox_with_ortho(&engine.tiler, &cogs, bbox, out_w, out_h, mask_opt, &bands, resample, fmt, pq.nodata, custom_lut.as_ref(), cf.as_ref(), pq.return_mask, pq.unscale, &ortho).await?;
        (d, bbox, out_w, out_h, 4326u16)
    };
    let (data, ct) = finalize_image_output(
        data, ct, fmt, auto_fmt, out_w, out_h, out_bbox, out_epsg, pq.jpeg_quality,
        pq.return_mask, geotiff_stage_options(pq, fmt, ct, cog_has_typed_retype),
    );
    *geo_meta = Some((out_bbox, Some(out_epsg), false));
    Ok((data, ct))
}

async fn handle_cog_statistics<B>(
    engine: &Arc<TileEngine>,
    method: &Method,
    pq: ParsedQuery,
    req: Request<B>,
) -> Result<Resp, EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let accept_hdr = req.headers().get(hyper::header::ACCEPT).and_then(|v| v.to_str().ok()).map(str::to_string);
    let ndjson = super::statistics::wants_ndjson(accept_hdr.as_deref(), pq.format_param.as_deref());
    let body_bytes = if *method == Method::POST { read_limited_body(req.into_body()).await? } else { Bytes::new() };
    super::statistics::reject_zones_url_with_body(pq.zones_url.as_deref(), &body_bytes)?;

    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let full = cogs[0].index.full_res();
    let db = data_band_count(full);
    let dem_def = pq.algorithm.as_deref().and_then(cogzilla_tiler::algorithms::lookup_algorithm);
    if let Some(def) = dem_def
        && def.is_visual_only()
    {
        return Err(EngineError::BadRequest(format!(
            "algorithm '{}' produces visual colorized RGB and is not supported on /statistics",
            def.name
        )));
    }
    let is_dem_alg = dem_def.is_some_and(|d| {
        matches!(d.kind, cogzilla_tiler::algorithms::AlgorithmKind::Dem | cogzilla_tiler::algorithms::AlgorithmKind::Windowed)
            || matches!(d.id, cogzilla_tiler::algorithms::AlgorithmId::LuptonRgb | cogzilla_tiler::algorithms::AlgorithmId::Pansharpen)
    });
    let ortho = pq.ortho_options();

    if let Some(zones_url) = pq.zones_url.as_deref() {
        let stats_opts = if is_dem_alg {
            build_stats_options(&pq, false)?
        } else {
            build_stats_options_with_bands(&pq, true, db, Some(reads_type(&cogs)))?
        };
        let ds_bounds = cog_wgs84_bounds_with_ortho(&engine.tiler, &cogs[0], &ortho).ok();
        let (eng_c, cogs_c, pq_c, ortho_c) = (Arc::clone(engine), cogs.clone(), Arc::new(pq.clone()), ortho.clone());
        return super::statistics::execute_zones_statistics(
            engine, zones_url, pq.id_field.as_deref(), pq.columns.as_deref(), pq.return_geometry,
            pq.coord_crs.as_ref(), ds_bounds, pq.bbox_param, pq.bbox_crs.as_ref().map(|(c, _)| c), ndjson,
            move |mask, bbox| {
                let (eng, cogs_i, opts_i, pq_i, ortho_i) = (Arc::clone(&eng_c), cogs_c.clone(), stats_opts.clone(), Arc::clone(&pq_c), ortho_c.clone());
                async move {
                    if is_dem_alg {
                        let alg_name = pq_i.algorithm.as_deref().unwrap_or("algorithm");
                        if mask.is_empty() {
                            return Ok((serde_json::json!({ "b1": compute_f32_band_stats(&[], alg_name, &opts_i) }), Vec::new()));
                        }
                        let (def_w, def_h) = aspect_preserving_dims(bbox, pq_i.max_size);
                        let (out_w, out_h) = resolve_query_dims(def_w, def_h, pq_i.width, pq_i.height);
                        let full_i = cogs_i[0].index.full_res();
                        let mut bands = build_band_request(&pq_i, data_band_count(full_i), full_i.sample_type)?;
                        if pq_i.unscale {
                            apply_unscale_cogs(&mut bands, &cogs_i, None);
                        }
                        let stat = render_wgs84_bbox_stats_with_ortho(&eng.tiler, &cogs_i, bbox, out_w, out_h, Some(&mask), &bands, pq_i.resample, pq_i.nodata, pq_i.unscale, alg_name, &opts_i, &ortho_i).await?;
                        return Ok((serde_json::json!({ "b1": stat }), Vec::new()));
                    }
                    let stats = compute_statistics_with_options_and_ortho(&eng.tiler, &cogs_i[0], pq_i.max_size, Some(&mask), pq_i.unscale, pq_i.nodata, &opts_i, &ortho_i).await?;
                    Ok((stats, Vec::new()))
                }
            },
        )
        .await;
    }

    if *method == Method::GET || body_bytes.is_empty() {
        let json = if is_dem_alg {
            let bbox = cog_wgs84_bounds_with_ortho(&engine.tiler, &cogs[0], &ortho)?;
            let scale = (pq.max_size as f64) / (full.width.max(full.height) as f64);
            let (out_w, out_h) = resolve_query_dims(
                ((full.width as f64 * scale.min(1.0)).ceil() as u32).max(1),
                ((full.height as f64 * scale.min(1.0)).ceil() as u32).max(1),
                pq.width,
                pq.height,
            );
            let mut bands = build_band_request(&pq, db, full.sample_type)?;
            if pq.unscale {
                apply_unscale_cogs(&mut bands, &cogs, None);
            }
            let stats_opts = build_stats_options(&pq, false)?;
            compute_cog_whole_dem_stats(
                &engine.tiler, &cogs, bbox, out_w, out_h, &bands, pq.resample, pq.nodata,
                pq.unscale, pq.algorithm.as_deref().unwrap_or("algorithm"), &stats_opts, &ortho,
            )
            .await?
        } else {
            let stats_opts = build_stats_options_with_bands(&pq, true, db, Some(reads_type(&cogs)))?;
            compute_statistics_with_options_and_ortho(&engine.tiler, &cogs[0], pq.max_size, None, pq.unscale, pq.nodata, &stats_opts, &ortho).await?
        };
        return Ok(plain_resp(StatusCode::OK, Bytes::from(json.to_string()), "application/json"));
    }

    let stats_opts = build_stats_options_with_bands(&pq, true, db, Some(reads_type(&cogs)))?;
    let mut geojson: serde_json::Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    if geojson.get("type").and_then(|v| v.as_str()) == Some("FeatureCollection") {
        let fc_crs = match pq.coord_crs.as_ref() {
            Some(c) => Some(c.clone()),
            None => crate::stats::extract_geojson_crs(&geojson)?,
        };
        let (eng_c, cog_c, opts_c, ortho_c) = (Arc::clone(engine), cogs[0].clone(), stats_opts.clone(), ortho.clone());
        let (max_size, unscale, nodata) = (pq.max_size, pq.unscale, pq.nodata);
        run_feature_collection_stats(&mut geojson, fc_crs.as_ref(), move |mask, _| {
            let (eng_c, cog_c, opts_c, ortho_c) = (Arc::clone(&eng_c), cog_c.clone(), opts_c.clone(), ortho_c.clone());
            async move {
                let stats = compute_statistics_with_options_and_ortho(&eng_c.tiler, &cog_c, max_size, Some(&mask), unscale, nodata, &opts_c, &ortho_c).await?;
                Ok((stats, ()))
            }
        })
        .await?;
        Ok(super::statistics::format_statistics_response(geojson, pq.return_geometry, ndjson, None))
    } else {
        let (mask, _) = parse_feature_mask_or_null(&geojson, pq.coord_crs.as_ref())?;
        let stats = compute_statistics_with_options_and_ortho(&engine.tiler, &cogs[0], pq.max_size, Some(&mask), pq.unscale, pq.nodata, &stats_opts, &ortho).await?;
        let feat = if geojson.get("type").and_then(|v| v.as_str()) == Some("Feature") {
            if let Some(props) = geojson.get_mut("properties").and_then(|v| v.as_object_mut()) {
                props.insert("statistics".into(), stats);
            } else if let Some(obj) = geojson.as_object_mut() {
                obj.insert("properties".into(), serde_json::json!({ "statistics": stats }));
            }
            geojson
        } else {
            serde_json::json!({ "type": "Feature", "geometry": geojson, "properties": { "statistics": stats } })
        };
        Ok(super::statistics::format_statistics_response(feat, pq.return_geometry, ndjson, None))
    }
}
