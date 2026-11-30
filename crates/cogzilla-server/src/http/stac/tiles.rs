//! Tile rendering handler (`/stac/tiles/{tms}/{z}/{x}/{y}`) with TileCache & ETag.

use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_tile(
    engine: &Arc<TileEngine>,
    stac_source: StacSource,
    stac_prefix: &str,
    pq: ParsedQuery,
    sub: &[&str],
    tms: &str,
    (zs, xs, ys): (&str, &str, &str),
    path: &str,
    raw_query: &str,
    if_none_match: Option<&str>,
    stac_array: Option<ArrayAsked>,
    stac_has_typed_retype: bool,
    attach_resolved_stac_assets: &(dyn Fn(&mut Resp) + Sync),
) -> Resp {
    if let StacSource::Urls(urls) = &stac_source
        && !urls.is_empty()
        && urls.iter().any(|u| !engine.stac_cache.contains_key(u))
    {
        let _ = stac_source.load_epochs(engine).await;
    }

    let zarr_urls: Vec<String> = match &stac_source {
        StacSource::Item(item) => item
            .assets
            .values()
            .filter(|a| a.format == crate::stac::AssetFormat::Zarr)
            .map(|a| a.href.clone())
            .collect(),
        StacSource::Urls(urls) => urls
            .iter()
            .filter_map(|u| engine.stac_cache.get(u))
            .flat_map(|item| {
                item.assets
                    .values()
                    .filter(|a| a.format == crate::stac::AssetFormat::Zarr)
                    .map(|a| a.href.clone())
                    .collect::<Vec<_>>()
            })
            .collect(),
    };
    let zarr_val = zarr::zarr_validators_hash(&engine.store, &zarr_urls).await;
    let cache_key = match (&stac_source, zarr_val) {
        #[cfg(feature = "pgstac")]
        (StacSource::Item(item), Some(zv)) => {
            format!("{path}?{raw_query}#{:x}:{zv}", pgstac::source_identity(&item.assets))
        }
        #[cfg(feature = "pgstac")]
        (StacSource::Item(item), None) => {
            format!("{path}?{raw_query}#{:x}", pgstac::source_identity(&item.assets))
        }
        #[cfg(not(feature = "pgstac"))]
        (StacSource::Item(_), Some(zv)) => format!("{path}?{raw_query}#{zv}"),
        #[cfg(not(feature = "pgstac"))]
        (StacSource::Item(_), None) => format!("{path}?{raw_query}"),
        (StacSource::Urls(_), Some(zv)) => format!("{path}?{raw_query}#{zv}"),
        (StacSource::Urls(_), None) => format!("{path}?{raw_query}"),
    };
    if let StacSource::Urls(urls) = &stac_source {
        let mut asset_urls: Vec<String> = Vec::new();
        for u in urls {
            if let Some(item) = engine.stac_cache.get(u) {
                asset_urls.extend(item.assets.values().map(|a| a.href.clone()));
            }
        }
        if !asset_urls.is_empty() {
            let _ = engine.store.ensure_uris_fresh(&asset_urls).await;
            engine.sync_tile_cache_epoch();
        }
    }
    let stac_tile_geo = TileGeoOpts::from_pq(&pq);
    let stac_tile_source = stac_source.clone();

    if let (Some(z), Some(x), Some((y, sc, Some(ext)))) = (
        parse_u8_like(zs),
        parse_u32_like(xs),
        parse_y_scale_ext(ys),
    ) && let Some(vfmt) = cogzilla_tiler::vector::VectorTileFormat::from_ext(ext)
    {
        let cached = engine
            .tile_cache
            .get_or_render(cache_key, || {
                contours::handle_stac_vector_tile(
                    engine,
                    &pq,
                    stac_tile_source,
                    tms,
                    TileCoord { z, x, y },
                    sc,
                    vfmt,
                )
            })
            .await;
        return to_http_response_cached(engine, cached, if_none_match);
    }

    let cached = engine
        .tile_cache
        .get_or_render_with_etag(cache_key, || {
            stac_tile_in_its_type(engine, stac_array.clone(), stac_tile_source, async {
                let mut pq_stac = pq;
                let r = resolve_stac_epochs_for_render(
                    engine,
                    &stac_source,
                    &mut pq_stac,
                    stac_prefix,
                    true,
                )
                .await?;
                let (Some(z), Some(x), Some((y, sc, ext))) = (
                    parse_u8_like(zs),
                    parse_u32_like(xs),
                    parse_y_scale_ext(ys),
                ) else {
                    return Err(EngineError::BadRequest("invalid z/x/y tile coord".into()));
                };
                let all_cog = r.assets.iter().all(|a| matches!(a, StacRasterAsset::Cog(_)));
                let slot_bands = r.slot_bands;
                let ortho = pq_stac.ortho_options();
                let item_route = stac_prefix != "stac";
                let item_auto_format =
                    item_route && ext.is_none() && pq_stac.format_param.is_none();
                let auto_fmt = ext.is_none() && pq_stac.format_param.is_none();
                let coord = TileCoord { z, x, y };

                if all_cog {
                    let cogs: Vec<Arc<cogzilla_io::OpenedCog>> =
                        r.assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
                    let db = if cogs.len() > 1 {
                        cogs.len() as u16
                    } else {
                        cogs[0].index.full_res().samples_per_pixel
                    };
                    let st = widest_sample_type(&cogs);
                    let (mut treq, ct, auto_etag) = build_resolved_tile_request_for_tms(
                        engine,
                        coord,
                        sc,
                        ext,
                        &mut pq_stac,
                        &cogs,
                        slot_bands.as_deref(),
                        db,
                        st,
                        tms,
                        true,
                    )
                    .await?;
                    let grid_cog = target_grid_cog(&cogs, &treq.bands);
                    if !Arc::ptr_eq(grid_cog, &cogs[0]) {
                        let tms_epsg = cogzilla_tms::lookup_tms(tms).map_or(3857, |d| d.epsg);
                        treq.resample =
                            resolve_resample(Some(engine), &pq_stac, Some(grid_cog), tms_epsg);
                    }
                    let ct = if item_route && ext == Some("jpg") { "image/jpg" } else { ct };
                    if pq_stac.unscale {
                        apply_unscale_cogs(&mut treq.bands, &cogs, slot_bands.as_deref());
                    }
                    if slot_bands.is_none()
                        && matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy)
                    {
                        treq.format = geotiff_render_format(
                            treq.format,
                            ct,
                            &pq_stac,
                            Some(&cogs[0]),
                            &treq.bands,
                            st,
                            true,
                        );
                    }
                    let tms_def_tile = cogzilla_tms::lookup_tms(tms);
                    let tile_bbox_chk = tms_def_tile
                        .and_then(|d| d.tile_bounds(z, x, y, pq_stac.buffer, treq.tile_size))
                        .unwrap_or([0.0; 4]);
                    let tile_crs_chk = tms_def_tile
                        .and_then(|d| d.crs_model().ok())
                        .unwrap_or(cogzilla_proj::CrsModel::Epsg3857);
                    if !check_epochs_intersect_tile(
                        engine,
                        &r.assets,
                        &r.slot_epochs,
                        &r.referenced_epochs,
                        r.footprint_mode,
                        tms,
                        coord,
                        pq_stac.buffer,
                        treq.tile_size,
                        &tile_crs_chk,
                        tile_bbox_chk,
                        &ortho,
                    )
                    .await?
                    {
                        let b = cogzilla_tiler::ortho::cog_wgs84_bounds_with_ortho(
                            &engine.tiler,
                            &cogs[0],
                            &ortho,
                        )
                        .unwrap_or([-180.0, -90.0, 180.0, 90.0]);
                        return Err(EngineError::NotFound(format!(
                            "Tile {tms}/{z}/{x}/{y} is outside dataset bounds [{:.6}, {:.6}, {:.6}, {:.6}]",
                            b[0], b[1], b[2], b[3]
                        )));
                    }
                    let needs_general = tms != "WebMercatorQuad"
                        || slot_bands.is_some()
                        || pq_stac.buffer > 0.0
                        || pq_stac.nodata.is_some()
                        || pq_stac.custom_colormap_json.is_some()
                        || (!pq_stac.return_mask
                            && (matches!(treq.format, OutputFormat::Npy | OutputFormat::NpyF64)
                                || cogs
                                    .iter()
                                    .any(|c| cogzilla_io::ifd_has_alpha_or_mask(c.index.full_res()))))
                        || (pq_stac.color_formula.is_some()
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
                        || has_embedded_palette(&pq_stac, &cogs[0], &treq.bands)
                        || !crate::engine::cogs_share_base_grid(&cogs);
                    if auto_fmt {
                        treq.format = OutputFormat::RawRgba;
                    } else if wants_u16_png(treq.format, ct, &pq_stac, Some(&cogs[0]), &treq.bands, st)
                    {
                        treq.format = OutputFormat::RawF32;
                    }
                    if let Some(ref cf_str) = pq_stac.color_formula {
                        ColorFormula::parse(cf_str).map_err(EngineError::BadRequest)?;
                    }
                    if needs_general {
                        let custom_lut = resolve_custom_lut(&pq_stac, &cogs[0], &treq.bands)?;
                        let cf = pq_stac.parse_color_formula()?;
                        let out_dim = (treq.tile_size as f32 + 2.0 * pq_stac.buffer).round() as u32;
                        let (bbox, dst_crs, epsg) = if tms != "WebMercatorQuad" {
                            let tms_def = cogzilla_tms::lookup_tms(tms).ok_or_else(|| {
                                EngineError::BadRequest(format!("unsupported TMS '{tms}'"))
                            })?;
                            let bbox = tms_def
                                .tile_bounds(z, x, y, pq_stac.buffer, treq.tile_size)
                                .ok_or_else(|| {
                                    EngineError::NotFound(format!(
                                        "Tile {z}/{x}/{y} is outside {tms} matrix"
                                    ))
                                })?;
                            (bbox, tms_def.crs_model()?, tms_def.epsg)
                        } else {
                            (
                                web_mercator_buffered_3857_bbox(
                                    z,
                                    x,
                                    y,
                                    pq_stac.buffer,
                                    treq.tile_size,
                                ),
                                cogzilla_proj::CrsModel::Epsg3857,
                                3857u16,
                            )
                        };
                        let data = render_stac_bbox_opt_with_ortho(
                            engine,
                            &cogs,
                            slot_bands.as_deref(),
                            bbox,
                            &dst_crs,
                            false,
                            out_dim,
                            out_dim,
                            None,
                            &treq.bands,
                            treq.resample,
                            treq.format,
                            pq_stac.nodata,
                            custom_lut.as_ref(),
                            cf.as_ref(),
                            pq_stac.return_mask,
                            pq_stac.unscale,
                            &ortho,
                        )
                        .await?;
                        if item_auto_format
                            && !pq_stac.return_mask
                            && data.len() == (out_dim as usize).pow(2) * 4
                            && data.chunks_exact(4).any(|p| p[3] != 255)
                        {
                            let d = out_dim as usize;
                            return Ok((
                                encode_rgba_output(d, d, &data, OutputFormat::Png, false),
                                "image/png",
                                auto_etag,
                            ));
                        }
                        let (out_bytes, out_ct) = finalize_image_output(
                            data,
                            ct,
                            treq.format,
                            auto_fmt,
                            out_dim,
                            out_dim,
                            bbox,
                            epsg,
                            pq_stac.jpeg_quality,
                            pq_stac.return_mask,
                            geotiff_stage_options(&pq_stac, treq.format, ct, stac_has_typed_retype),
                        );
                        return Ok((out_bytes, out_ct, auto_etag));
                    }
                    if item_auto_format {
                        #[cfg(feature = "pgstac")]
                        {
                            let (out_bytes, out_ct) =
                                pgstac::item_tile_auto_format(engine, &cogs, treq, &pq_stac).await?;
                            return Ok((out_bytes, out_ct, auto_etag));
                        }
                        #[cfg(not(feature = "pgstac"))]
                        {
                            let _ = &auto_etag;
                            unreachable!()
                        }
                    }
                    if (pq_stac.color_formula.is_some() || !pq_stac.return_mask)
                        && !matches!(
                            treq.format,
                            OutputFormat::RawF32
                                | OutputFormat::RawF64
                                | OutputFormat::Npy
                                | OutputFormat::NpyF64
                        )
                    {
                        let cf = pq_stac.parse_color_formula()?;
                        let orig_format = treq.format;
                        treq.format = OutputFormat::RawRgba;
                        let raw = engine.tiler.render_multi_cog_tile_with_ortho(&cogs, &treq, &ortho).await?;
                        let dim = treq.tile_size as usize;
                        let bbox = web_mercator_buffered_3857_bbox(z, x, y, 0.0, treq.tile_size);
                        let buf = if let Some(cf) = cf {
                            let mut b = raw.to_vec();
                            cf.apply_buffer_in_place(&mut b, 4);
                            Bytes::from(b)
                        } else {
                            raw
                        };
                        if auto_fmt {
                            let (out_bytes, out_ct) = encode_auto_image(
                                dim,
                                dim,
                                &buf,
                                pq_stac.jpeg_quality,
                                pq_stac.return_mask,
                            );
                            return Ok((out_bytes, out_ct, auto_etag));
                        }
                        let data = encode_rgba_output(dim, dim, &buf, orig_format, pq_stac.return_mask);
                        let data = wrap_geotiff_fmt(
                            data,
                            ct,
                            orig_format,
                            treq.tile_size,
                            treq.tile_size,
                            bbox,
                            3857,
                            pq_stac.return_mask,
                            pq_stac.geotiff_write_options(),
                        );
                        return Ok((data, ct, auto_etag));
                    }
                    let data = engine.tiler.render_multi_cog_tile_with_ortho(&cogs, &treq, &ortho).await?;
                    let bbox = web_mercator_buffered_3857_bbox(z, x, y, 0.0, treq.tile_size);
                    let (out_bytes, out_ct) = finalize_image_output(
                        data,
                        ct,
                        treq.format,
                        auto_fmt,
                        treq.tile_size,
                        treq.tile_size,
                        bbox,
                        3857,
                        pq_stac.jpeg_quality,
                        pq_stac.return_mask,
                        geotiff_stage_options(&pq_stac, treq.format, ct, stac_has_typed_retype),
                    );
                    return Ok((out_bytes, out_ct, auto_etag));
                }

                // Mixed COG+Zarr or Zarr-only path
                let assets = r.assets;
                let first_cog = assets[0].as_cog().map(|c| c.as_ref());
                let db = if assets.len() > 1 {
                    assets.len() as u16
                } else {
                    assets[0].band_count()
                };
                let st = widest_sample_type(&assets);
                let (mut treq, ct) = build_tile_request_for_tms(
                    Some(engine),
                    coord,
                    sc,
                    ext,
                    &pq_stac,
                    db,
                    st,
                    tms,
                    first_cog,
                    true,
                )?;
                let ct = if item_route && ext == Some("jpg") { "image/jpg" } else { ct };
                if pq_stac.unscale {
                    apply_unscale_cogs(&mut treq.bands, &assets, slot_bands.as_deref());
                }
                if slot_bands.is_none()
                    && matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy)
                {
                    treq.format = geotiff_render_format(
                        treq.format,
                        ct,
                        &pq_stac,
                        first_cog,
                        &treq.bands,
                        st,
                        true,
                    );
                }
                let tms_def = cogzilla_tms::lookup_tms(tms)
                    .ok_or_else(|| EngineError::BadRequest(format!("unsupported TMS '{tms}'")))?;
                let bbox = tms_def
                    .tile_bounds(z, x, y, pq_stac.buffer, treq.tile_size)
                    .ok_or_else(|| {
                        EngineError::NotFound(format!("Tile {z}/{x}/{y} is outside {tms} matrix"))
                    })?;
                let dst_crs = tms_def.crs_model()?;
                if !check_epochs_intersect_tile(
                    engine,
                    &assets,
                    &r.slot_epochs,
                    &r.referenced_epochs,
                    r.footprint_mode,
                    tms,
                    coord,
                    pq_stac.buffer,
                    treq.tile_size,
                    &dst_crs,
                    bbox,
                    &ortho,
                )
                .await?
                {
                    let b = assets[0]
                        .wgs84_bounds_with_ortho(engine, &ortho)
                        .unwrap_or([-180.0, -90.0, 180.0, 90.0]);
                    return Err(EngineError::NotFound(format!(
                        "Tile {tms}/{z}/{x}/{y} is outside dataset bounds [{:.6}, {:.6}, {:.6}, {:.6}]",
                        b[0], b[1], b[2], b[3]
                    )));
                }
                if auto_fmt {
                    treq.format = OutputFormat::RawRgba;
                } else if wants_u16_png(treq.format, ct, &pq_stac, first_cog, &treq.bands, st) {
                    treq.format = OutputFormat::RawF32;
                }
                let custom_lut = resolve_custom_lut_opt(&pq_stac, first_cog, &treq.bands)?;
                let cf = pq_stac.parse_color_formula()?;
                let out_dim = (treq.tile_size as f32 + 2.0 * pq_stac.buffer).round() as u32;
                let data = render_stac_raster_bbox_opt_with_ortho(
                    engine,
                    &assets,
                    slot_bands.as_deref(),
                    bbox,
                    &dst_crs,
                    false,
                    out_dim,
                    out_dim,
                    None,
                    &treq.bands,
                    treq.resample,
                    treq.format,
                    pq_stac.nodata,
                    custom_lut.as_ref(),
                    cf.as_ref(),
                    pq_stac.return_mask,
                    pq_stac.unscale,
                    &ortho,
                )
                .await?;
                if item_auto_format
                    && !pq_stac.return_mask
                    && data.len() == (out_dim as usize).pow(2) * 4
                    && data.chunks_exact(4).any(|p| p[3] != 255)
                {
                    let d = out_dim as usize;
                    return Ok((
                        encode_rgba_output(d, d, &data, OutputFormat::Png, false),
                        "image/png",
                        None,
                    ));
                }
                let (out_bytes, out_ct) = finalize_image_output(
                    data,
                    ct,
                    treq.format,
                    auto_fmt,
                    out_dim,
                    out_dim,
                    bbox,
                    tms_def.epsg,
                    pq_stac.jpeg_quality,
                    pq_stac.return_mask,
                    geotiff_stage_options(&pq_stac, treq.format, ct, stac_has_typed_retype),
                );
                Ok((out_bytes, out_ct, None))
            })
        })
        .await;

    #[cfg(feature = "pgstac")]
    if stac_prefix != "stac"
        && let Err(e) = &cached
    {
        return pgstac::engine_error(e);
    }
    let mut resp = to_http_response_cached(engine, cached, if_none_match);
    attach_resolved_stac_assets(&mut resp);
    if let (Some(z), Some(x), Some((y, sc, _))) =
        (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys))
    {
        attach_tile_geo_headers_opts(&mut resp, tms, z, x, y, sc, stac_tile_geo);
    }
    #[cfg(feature = "pgstac")]
    if stac_prefix != "stac" {
        resp = pgstac::item_placed(resp, sub, raw_query);
    }
    resp
}

