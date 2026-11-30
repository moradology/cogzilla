use super::*;

pub(in crate::http) async fn handle<B>(
    ctx: super::super::RequestCtx<'_>,
    method: Method,
    sub: &[&str],
    pq: ParsedQuery,
    pp: PmTilesParams,
    _req: hyper::Request<B>,
) -> super::super::Resp
where
    B: hyper::body::Body,
{
    let super::super::RequestCtx {
        engine,
        path,
        raw_query,
        host,
        forwarded_prefix: _,
        if_none_match,
    } = ctx;
    if method != Method::GET {
        return super::super::method_not_allowed_resp("GET, HEAD");
    }
    if let Some(ref err_msg) = pp.encoding_error {
        return pmtiles_error_to_response(&TilerError::BadRequest(err_msg.clone()));
    }
    let url = pq.urls.last().map(String::as_str).unwrap_or("");
    let res = match sub {
        ["info"] => handle_info(&engine.store, url, &pq, &pp, false).await,
        ["info.geojson"] => handle_info(&engine.store, url, &pq, &pp, true).await,
        ["bounds"] => handle_bounds(&engine.store, url, &pq).await,
        ["tilejson.json"] => {
            handle_tilejson(&engine.store, url, "WebMercatorQuad", host, raw_query, &pq).await
        }
        [tms, "tilejson.json"] => {
            handle_tilejson(&engine.store, url, tms, host, raw_query, &pq).await
        }
        ["WMTSCapabilities.xml"] => {
            handle_wmts(&engine.store, url, "WebMercatorQuad", host, raw_query, &pq).await
        }
        [tms, "WMTSCapabilities.xml"] => {
            handle_wmts(&engine.store, url, tms, host, raw_query, &pq).await
        }
        ["map.html"] => {
            handle_map_html(&engine.store, url, "WebMercatorQuad", host, raw_query).await
        }
        [tms, "map.html"] => handle_map_html(&engine.store, url, tms, host, raw_query).await,
        ["tiles", zs, xs, ys] => {
            handle_tile(
                engine,
                url,
                path,
                "WebMercatorQuad",
                zs,
                xs,
                ys,
                &pq,
                &pp,
                raw_query,
                if_none_match,
            )
            .await
        }
        ["tiles", tms, zs, xs, ys] => {
            handle_tile(
                engine,
                url,
                path,
                tms,
                zs,
                xs,
                ys,
                &pq,
                &pp,
                raw_query,
                if_none_match,
            )
            .await
        }
        ["point", coords] => {
            handle_point(&engine.store, url, &percent_decode(coords), &pq, &pp).await
        }
        _ => Err(TilerError::NotFound(format!("unknown PMTiles route {path}"))),
    };
    match res {
        Ok(resp) => {
            if resp.status() == StatusCode::NOT_MODIFIED {
                engine
                    .stats
                    .http_304_not_modified
                    .fetch_add(1, Ordering::Relaxed);
            }
            resp
        }
        Err(e) => pmtiles_error_to_response(&e),
    }
}

fn json_ok(val: &Value, content_type: &'static str) -> super::super::Resp {
    let body = serde_json::to_vec(val).unwrap_or_default();
    let mut resp = plain_resp(StatusCode::OK, Bytes::from(body), content_type);
    append_vary_accept(resp.headers_mut());
    resp
}

fn require_pmtiles_tms(tms_id: &str) -> Result<(), TilerError> {
    if cogzilla_tms::lookup_tms(tms_id).is_none() {
        return Err(TilerError::BadRequest(format!(
            "tile matrix set '{tms_id}' is not supported (see /tileMatrixSets)"
        )));
    }
    if tms_id != "WebMercatorQuad" {
        return Err(TilerError::BadRequest(format!(
            "PMTiles archives only support WebMercatorQuad, got '{tms_id}'"
        )));
    }
    Ok(())
}

async fn handle_info(
    io: &cogzilla_io::CogStore,
    url: &str,
    pq: &ParsedQuery,
    pp: &PmTilesParams,
    as_geojson: bool,
) -> Result<super::super::Resp, TilerError> {
    let archive = open_pmtiles(io, url).await?;
    let meta = archive.metadata().await?;
    let wgs84 = meta.bounds.unwrap_or_else(|| archive.header.wgs84_bounds());
    let (bounds, crs_uri) = if let Some((ref dst, dst_epsg)) = pq.bounds_crs {
        (
            reproject_wgs84_bounds(wgs84, dst).map_err(engine_err_to_tiler_err)?,
            format!("http://www.opengis.net/def/crs/EPSG/0/{dst_epsg}"),
        )
    } else {
        (
            wgs84,
            "http://www.opengis.net/def/crs/EPSG/0/3857".to_string(),
        )
    };
    let terrain_enc = pp.terrain_encoding.or(meta.terrain_encoding);
    let mut info = json!({
        "bounds": bounds,
        "wgs84_bounds": wgs84,
        "center": meta.center.unwrap_or_else(|| archive.header.center()),
        "minzoom": archive.header.min_zoom,
        "maxzoom": archive.header.max_zoom,
        "tile_type": archive.header.tile_type.as_str(),
        "tile_compression": archive.header.tile_compression.as_str(),
        "internal_compression": archive.header.internal_compression.as_str(),
        "terrain_encoding": terrain_enc.map(terrain_encoding_name),
        "clustered": archive.header.clustered,
        "addressed_tiles_count": archive.header.addressed_tiles_count,
        "tile_entries_count": archive.header.tile_entries_count,
        "tile_contents_count": archive.header.tile_contents_count,
        "crs": crs_uri,
        "driver": "PMTiles",
        "metadata": meta.raw,
    });
    if let Some(ref name) = meta.name {
        info["name"] = json!(name);
    }
    if let Some(ref desc) = meta.description {
        info["description"] = json!(desc);
    }
    if let Some(ref attr) = meta.attribution {
        info["attribution"] = json!(attr);
    }
    if let Some(ref vl) = meta.vector_layers {
        info["vector_layers"] = vl.clone();
    }
    if as_geojson {
        let [w, s, e, n] = wgs84;
        let gj = json!({
            "type": "Feature",
            "bbox": wgs84,
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]],
            },
            "properties": info,
        });
        Ok(json_ok(&gj, "application/geo+json"))
    } else {
        Ok(json_ok(&info, "application/json"))
    }
}

async fn handle_bounds(
    io: &cogzilla_io::CogStore,
    url: &str,
    pq: &ParsedQuery,
) -> Result<super::super::Resp, TilerError> {
    let archive = open_pmtiles(io, url).await?;
    let meta = archive.metadata().await?;
    let wgs84 = meta.bounds.unwrap_or_else(|| archive.header.wgs84_bounds());
    let bounds = if let Some((ref dst, _)) = pq.bounds_crs {
        reproject_wgs84_bounds(wgs84, dst).map_err(engine_err_to_tiler_err)?
    } else {
        wgs84
    };
    Ok(json_ok(&json!({ "bounds": bounds }), "application/json"))
}

async fn handle_tilejson(
    io: &cogzilla_io::CogStore,
    url: &str,
    tms_id: &str,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
) -> Result<super::super::Resp, TilerError> {
    require_pmtiles_tms(tms_id)?;
    let archive = open_pmtiles(io, url).await?;
    let meta = archive.metadata().await?;
    let bounds = meta.bounds.unwrap_or_else(|| archive.header.wgs84_bounds());
    let center = meta.center.unwrap_or_else(|| archive.header.center());
    let mut tj = json!({
        "tilejson": "3.0.0",
        "name": meta.name.as_deref().unwrap_or(url),
        "version": "1.0.0",
        "scheme": "xyz",
        "tiles": [],
        "minzoom": archive.header.min_zoom,
        "maxzoom": archive.header.max_zoom,
        "bounds": bounds,
        "center": center,
    });
    if let Some(ref desc) = meta.description {
        tj["description"] = json!(desc);
    }
    if let Some(ref attr) = meta.attribution {
        tj["attribution"] = json!(attr);
    }
    if let Some(ref vl) = meta.vector_layers {
        tj["vector_layers"] = vl.clone();
    }
    let mut pq_tj = pq.clone();
    if pq_tj.tile_format.is_none()
        && archive.header.tile_type == TileType::Mvt
        && let Some(ext) = archive.header.tile_type.default_ext()
    {
        pq_tj.tile_format = Some(ext.to_string());
    }
    apply_tilejson_overrides(&mut tj, &pq_tj, host, "pmtiles", tms_id, raw_query);
    Ok(json_ok(&tj, "application/json"))
}

async fn handle_map_html(
    io: &cogzilla_io::CogStore,
    url: &str,
    tms_id: &str,
    host: &str,
    raw_query: &str,
) -> Result<super::super::Resp, TilerError> {
    require_pmtiles_tms(tms_id)?;
    let _archive = open_pmtiles(io, url).await?;
    let origin = if host.starts_with("http://") || host.starts_with("https://") {
        host.to_string()
    } else {
        format!("http://{host}")
    };
    let qs = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    let tj_url = format!("{origin}/pmtiles/{tms_id}/tilejson.json{qs}");
    let html = build_map_html(&tj_url);
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8"))
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
        .body(super::super::RespBody::Full(Full::new(Bytes::from(html))))
        .unwrap())
}

async fn handle_wmts(
    io: &cogzilla_io::CogStore,
    url: &str,
    tms_id: &str,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
) -> Result<super::super::Resp, TilerError> {
    require_pmtiles_tms(tms_id)?;
    let archive = open_pmtiles(io, url).await?;
    let meta = archive.metadata().await?;
    let bounds = meta.bounds.unwrap_or_else(|| archive.header.wgs84_bounds());
    let def_min = archive.header.min_zoom;
    let def_max = archive.header.max_zoom;
    let (minzoom, maxzoom) = match (pq.minzoom, pq.maxzoom) {
        (Some(mn), Some(mx)) => (mn, mx.max(mn)),
        (Some(mn), None) => (mn, def_max.max(mn)),
        (None, Some(mx)) => (def_min.min(mx), mx),
        (None, None) => (def_min, def_max),
    };
    let default_fmt = archive.header.tile_type.default_ext().unwrap_or("png");
    let tile_format = pq
        .tile_format
        .as_deref()
        .or(pq.format_param.as_deref())
        .unwrap_or(default_fmt);
    let tile_scale = pq.tile_scale.unwrap_or(1).clamp(1, 4);
    let tile_query = super::super::filter_tile_template_query(raw_query);
    let title = meta.name.as_deref().unwrap_or(url);
    let xml = build_wmts_capabilities(
        host,
        "pmtiles",
        tms_id,
        title,
        bounds,
        minzoom,
        maxzoom,
        tile_format,
        tile_scale,
        &tile_query,
        raw_query,
        pq.use_epsg,
    );
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, HeaderValue::from_static("application/xml"))
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
        .body(super::super::RespBody::Full(Full::new(Bytes::from(xml))))
        .unwrap())
}

// ============================================================================
// Point Elevation Query: GET /pmtiles/point/{lon},{lat}
// ============================================================================

async fn handle_point(
    io: &cogzilla_io::CogStore,
    url: &str,
    coords: &str,
    pq: &ParsedQuery,
    pp: &PmTilesParams,
) -> Result<super::super::Resp, TilerError> {
    let Some((px, py)) = parse_point_coord(coords) else {
        return Err(TilerError::BadRequest(format!(
            "invalid point coordinate '{coords}', expected {{lon}},{{lat}}"
        )));
    };
    let (lon, lat) = if let Some(ref src_crs) = pq.coord_crs {
        src_crs.to_lonlat_deg(px, py)
    } else {
        (px, py)
    };
    let Some(norm_lon) = cogzilla_proj::normalize_geographic_lon(lon) else {
        return Err(TilerError::NotFound(format!(
            "point ({px}, {py}) is outside WebMercator bounds"
        )));
    };
    if !lat.is_finite() || lat.abs() > 85.051_128_78 {
        return Err(TilerError::NotFound(format!(
            "point ({px}, {py}) is outside WebMercator bounds"
        )));
    }

    let sample = sample_pmtiles_point_elevation(
        io,
        url,
        px,
        py,
        norm_lon,
        lat,
        pp.z,
        pp.terrain_encoding,
        pq.nodata,
    )
    .await?;

    let val_json = if sample.elevation.is_finite() {
        json!(sample.elevation)
    } else {
        Value::Null
    };
    let mut pt = json!({
        "coordinates": [px, py],
        "values": [val_json],
        "band_names": ["b1"],
        "band_descriptions": ["elevation_m"],
        "zoom": sample.zoom,
    });
    apply_point_filters(&mut pt, pq.expr_raw.as_deref(), &pq.bidx)
        .map_err(engine_err_to_tiler_err)?;
    Ok(json_ok(&pt, "application/json"))
}

// ============================================================================
// Tile Serving: Zero-Decode Pass-Through + 3×3 Neighbor Kernel/GPU Rendering
// ============================================================================

fn can_zero_decode_passthrough(
    archive: &OpenedPmTiles,
    scale_opt: Option<u32>,
    ext_opt: Option<&str>,
    pq: &ParsedQuery,
    pp: &PmTilesParams,
) -> bool {
    if scale_opt.is_some_and(|s| s != 1) {
        return false;
    }
    let has_explicit_ts = pq
        .keys
        .iter()
        .any(|k| matches!(k.as_str(), "tile_size" | "tilesize" | "size" | "scale"));
    if has_explicit_ts || pq.buffer > 0.0 {
        return false;
    }
    if pq.algorithm.is_some()
        || pq.expr_raw.is_some()
        || !pq.rescale.is_empty()
        || pq.colormap_explicit
        || pq.custom_colormap_json.is_some()
        || pq.color_formula.is_some()
        || pq.nodata.is_some()
        || pq.unscale
        || !pq.bidx.is_empty()
        || !pq.return_mask
        || pp.terrain_encoding.is_some()
        || pq.resample != ResampleMode::Nearest
        || pq.reproject != ResampleMode::Nearest
    {
        return false;
    }
    let req_ext = ext_opt.or(pq.format_param.as_deref());
    match req_ext {
        None => archive.header.tile_type.content_type().is_some(),
        Some(ext) => ext_matches_tile_type(&ext.to_ascii_lowercase(), archive.header.tile_type),
    }
}

#[allow(clippy::too_many_arguments)]
async fn handle_tile(
    engine: &Arc<TileEngine>,
    url: &str,
    path: &str,
    tms_id: &str,
    zs: &str,
    xs: &str,
    ys: &str,
    pq: &ParsedQuery,
    pp: &PmTilesParams,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<super::super::Resp, TilerError> {
    require_pmtiles_tms(tms_id)?;
    let (Some(z), Some(x), Some((y, scale_opt, ext_opt))) =
        (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys))
    else {
        return Err(TilerError::BadRequest(format!(
            "invalid tile coordinate z={zs} x={xs} y={ys}"
        )));
    };
    if let Some(sc) = scale_opt
        && !(1..=4).contains(&sc)
    {
        return Err(TilerError::BadRequest(format!(
            "invalid tile scale @{sc}x (expected 1..=4)"
        )));
    }
    if !pq.buffer.is_finite() || pq.buffer < 0.0 || pq.buffer > 256.0 {
        return Err(TilerError::BadRequest(format!(
            "buffer {} out of allowed range 0..=256",
            pq.buffer
        )));
    }

    let archive = open_pmtiles(&engine.store, url).await?;
    if !archive.header.tile_within_bounds(z, x, y) {
        return Err(TilerError::NotFound(format!(
            "tile {z}/{x}/{y} is outside PMTiles archive zoom range ({}..={}) or bounds",
            archive.header.min_zoom, archive.header.max_zoom
        )));
    }

    let cache_key = format!("{path}?{raw_query}#{}", archive.validator);

    // 1. Zero-decode pass-through fast path
    if can_zero_decode_passthrough(&archive, scale_opt, ext_opt, pq, pp) {
        let ct = archive.header.tile_type.content_type().ok_or_else(|| {
            TilerError::NotImplemented("unsupported PMTiles tile_type".into())
        })?;
        let rendered = engine
            .tile_cache
            .get_or_render(cache_key, || async {
                let bytes =
                    fetch_passthrough_tile_with_retry(&engine.store, url, &archive, z, x, y)
                        .await
                        .map_err(EngineError::from)?;
                engine.stats.passthrough_hits.fetch_add(1, Ordering::Relaxed);
                Ok((bytes, ct))
            })
            .await;
        return match rendered {
            Ok(cached) => {
                engine.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
                let etag_hdr = crate::tile_cache::compute_tile_etag(
                    Some(&archive.validator),
                    &cached.bytes,
                );
                let mut resp = cached_resp_with_etag(
                    cached.bytes,
                    cached.content_type,
                    etag_hdr,
                    if_none_match,
                );
                attach_tile_geo_headers(&mut resp, tms_id, z, x, y, scale_opt, pq);
                Ok(resp)
            }
            Err(EngineError::NoContent) => Err(TilerError::NoContent),
            Err(e) => Err(engine_err_to_tiler_err(e)),
        };
    }

    // 2. Decode -> BandSource -> cogzilla-kernel / cogzilla-gpu rendering path
    let _ = tile_type_image_hint(archive.header.tile_type)?;

    let terrain_encoding = match pp.terrain_encoding {
        Some(enc) => Some(enc),
        None => archive.metadata().await?.terrain_encoding,
    };

    if let Some(ref alg_name) = pq.algorithm
        && let Some(def) = cogzilla_tiler::algorithms::lookup_algorithm(alg_name)
        && def.kind == cogzilla_tiler::algorithms::AlgorithmKind::Dem
        && terrain_encoding.is_none()
    {
        return Err(TilerError::BadRequest(format!(
            "algorithm '{alg_name}' requires terrain PMTiles encoding ('terrarium' or 'terrainrgb' in archive metadata or ?terrain_encoding=)"
        )));
    }

    let req_ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
    let (base_fmt, content_type) =
        parse_ext_format(req_ext, pq.webp_quality, pq.jpeg_quality).map_err(engine_err_to_tiler_err)?;
    let use_terrain_decode = terrain_encoding.is_some()
        && (pq.algorithm.is_some()
            || !pq.rescale.is_empty()
            || pq.colormap_explicit
            || pq.custom_colormap_json.is_some()
            || pq.expr_raw.is_some()
            || matches!(base_fmt, OutputFormat::RawF32 | OutputFormat::Npy)
            || content_type == GEOTIFF_CONTENT_TYPE);

    let has_explicit_ts = pq
        .keys
        .iter()
        .any(|k| matches!(k.as_str(), "tile_size" | "tilesize" | "size" | "scale"));
    let max_ts = crate::config::Config::global().max_tilesize;
    let color_formula = pq.parse_color_formula().map_err(engine_err_to_tiler_err)?;
    let custom_cmap = pq
        .custom_colormap_json
        .as_deref()
        .map(|j| {
            CustomColormap::from_json_str_with_type(
                j,
                !pq.rescale.is_empty(),
                pq.colormap_type_linear,
            )
        })
        .transpose()
        .map_err(TilerError::BadRequest)?;

    let render_params = PmTilesRenderParams {
        z,
        x,
        y,
        scale_opt,
        has_explicit_ts,
        requested_tile_size: pq.tile_size,
        max_ts,
        buffer: pq.buffer,
        resample: pq.resample,
        nodata: pq.nodata,
        return_mask: pq.return_mask,
        algorithm: pq.algorithm.as_deref(),
        expr_raw: pq.expr_raw.as_deref(),
        terrain_encoding,
        use_terrain_decode,
        color_formula: color_formula.as_ref(),
        custom_cmap: custom_cmap.as_ref(),
    };

    let render_once = |arch: &Arc<OpenedPmTiles>| {
        let arch = Arc::clone(arch);
        let params = &render_params;
        async move {
            let out = render_pmtiles_decoded(
                engine.gpu.as_deref(),
                &engine.stats,
                &arch,
                params,
                |data_bands, sample_type| {
                    let bands = build_band_request(pq, data_bands, sample_type)
                        .map_err(engine_err_to_tiler_err)?;
                    let eff_fmt = geotiff_render_format(
                        base_fmt,
                        content_type,
                        pq,
                        None,
                        &bands,
                        sample_type,
                        false,
                    );
                    Ok((bands, eff_fmt))
                },
            )
            .await
            .map_err(EngineError::from)?;
            let final_bytes = finalize_pmtiles_output(
                out.raw_bytes,
                content_type,
                out.eff_fmt,
                out.out_dim,
                out.bbox_3857,
                pq.return_mask,
                pq.geotiff_write_options(),
            );
            Ok((final_bytes, content_type))
        }
    };

    let mut active_archive = archive;
    let mut rendered = engine
        .tile_cache
        .get_or_render(cache_key, || render_once(&active_archive))
        .await;

    if let Err(EngineError::Io(ref io_e)) = rendered
        && matches!(io_e.root(), IoError::SourceChanged { .. })
    {
        pmtiles_archive_cache().map.remove(url.trim());
        active_archive = open_pmtiles(&engine.store, url).await?;
        let fresh_key = format!("{path}?{raw_query}#{}", active_archive.validator);
        rendered = engine
            .tile_cache
            .get_or_render(fresh_key, || render_once(&active_archive))
            .await;
    }

    match rendered {
        Ok(cached) => {
            engine.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
            let etag_hdr = crate::tile_cache::compute_tile_etag(
                Some(&active_archive.validator),
                &cached.bytes,
            );
            let mut resp = cached_resp_with_etag(
                cached.bytes,
                cached.content_type,
                etag_hdr,
                if_none_match,
            );
            attach_tile_geo_headers(&mut resp, tms_id, z, x, y, scale_opt, pq);
            Ok(resp)
        }
        Err(EngineError::NoContent) => Err(TilerError::NoContent),
        Err(e) => Err(engine_err_to_tiler_err(e)),
    }
}

fn cached_resp_with_etag(
    bytes: Bytes,
    content_type: &'static str,
    etag_hv: HeaderValue,
    if_none_match: Option<&str>,
) -> super::super::Resp {
    let etag_str = etag_hv.to_str().unwrap_or("");
    let cc = cache_control_header().clone();
    if let Some(inm) = if_none_match
        && etag_matches(inm, etag_str)
    {
        return Response::builder()
            .status(StatusCode::NOT_MODIFIED)
            .header(ETAG, etag_hv)
            .header(CACHE_CONTROL, cc)
            .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
            .body(super::super::RespBody::empty())
            .unwrap();
    }
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, HeaderValue::from_static(content_type))
        .header(ETAG, etag_hv)
        .header(CACHE_CONTROL, cc)
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
        .body(super::super::RespBody::Full(Full::new(bytes)))
        .unwrap()
}
