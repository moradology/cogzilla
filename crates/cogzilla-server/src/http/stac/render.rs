//! Raster rendering handlers (`/map`, `/preview`, `/bbox`, `/feature`) for `/stac/*`.

use super::*;

pub(super) async fn handle_map(
    engine: &TileEngine,
    stac_source: &StacSource,
    stac_prefix: &str,
    mut pq_stac: ParsedQuery,
    stac_has_typed_retype: bool,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq_stac.ortho_options();
    let r = resolve_stac_epochs_for_render(engine, stac_source, &mut pq_stac, stac_prefix, true)
        .await?;
    let assets = r.assets;
    let slot_bands = r.slot_bands;
    let first_cog = assets[0].as_cog().map(|c| c.as_ref());

    let (dst_crs, dst_epsg) = pq_stac
        .dst_crs
        .clone()
        .or_else(|| pq_stac.bounds_crs.clone())
        .unwrap_or((cogzilla_proj::CrsModel::Geographic, 4326));
    let out_bbox = if let Some(raw_bbox) = pq_stac.bbox_param {
        let raw_bbox = resolve_input_bbox(raw_bbox, pq_stac.bbox_crs.as_ref().map(|(c, _)| c))?;
        let wb = bbox_to_wgs84(raw_bbox, pq_stac.bbox_crs.as_ref().map(|(c, _)| c))?;
        check_epochs_intersect_wgs84(
            engine,
            &r.items,
            &assets,
            &r.slot_epochs,
            &r.referenced_epochs,
            r.footprint_mode,
            wb,
        )?;
        if pq_stac.bbox_crs.as_ref().map(|(_, e)| *e) == Some(dst_epsg)
            || (pq_stac.bbox_crs.is_none() && dst_epsg == 4326)
        {
            normalize_render_bbox(raw_bbox, &dst_crs)?
        } else {
            normalize_render_bbox(reproject_wgs84_bounds(wb, &dst_crs)?, &dst_crs)?
        }
    } else {
        let wb = compute_epochs_wgs84_bounds(
            engine,
            &r.items,
            Some((&assets, &r.slot_epochs, &r.referenced_epochs, r.footprint_mode)),
            &pq_stac,
        )
        .await?;
        normalize_render_bbox(reproject_wgs84_bounds(wb, &dst_crs)?, &dst_crs)?
    };
    let (def_w, def_h) = aspect_preserving_dims(out_bbox, pq_stac.max_size);
    let (out_w, out_h) = resolve_query_dims(def_w, def_h, pq_stac.width, pq_stac.height);
    let db = if assets.len() > 1 {
        assets.len() as u16
    } else {
        assets[0].band_count()
    };
    let ext = pq_stac.format_param.as_deref().unwrap_or("png");
    let (fmt, ct) = parse_ext_format(ext, pq_stac.webp_quality, pq_stac.jpeg_quality)?;
    let st = widest_sample_type(&assets);
    let mut bands = build_resolved_band_request_for_assets(
        engine,
        &mut pq_stac,
        &assets,
        slot_bands.as_deref(),
        db,
        st,
        fmt,
        ct,
    )
    .await?;
    let fmt = render_output_format(fmt, ct, &pq_stac, first_cog, &bands, st, slot_bands.is_none());
    if pq_stac.unscale {
        apply_unscale_cogs(&mut bands, &assets, slot_bands.as_deref());
    }
    let custom_lut = resolve_custom_lut_opt(&pq_stac, first_cog, &bands)?;
    let cf = pq_stac.parse_color_formula()?;
    let resample = primary_resample(engine, &pq_stac, &assets[0], dst_epsg);
    let data = render_stac_raster_bbox_opt_with_ortho(
        engine,
        &assets,
        slot_bands.as_deref(),
        out_bbox,
        &dst_crs,
        false,
        out_w,
        out_h,
        None,
        &bands,
        resample,
        fmt,
        pq_stac.nodata,
        custom_lut.as_ref(),
        cf.as_ref(),
        pq_stac.return_mask,
        pq_stac.unscale,
        &ortho,
    )
    .await?;
    let data = wrap_geotiff_fmt(
        data,
        ct,
        fmt,
        out_w,
        out_h,
        out_bbox,
        dst_epsg,
        pq_stac.return_mask,
        geotiff_stage_options(&pq_stac, fmt, ct, stac_has_typed_retype),
    );
    *geo_meta = Some((out_bbox, Some(dst_epsg), false));
    Ok((data, ct))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_preview(
    engine: &TileEngine,
    stac_source: &StacSource,
    stac_prefix: &str,
    mut pq_stac: ParsedQuery,
    explicit_dims: Option<(u32, u32)>,
    ext_opt: Option<&str>,
    stac_has_typed_retype: bool,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq_stac.ortho_options();
    let auto_fmt = explicit_dims.is_none() && ext_opt.is_none() && pq_stac.format_param.is_none();
    let r = resolve_stac_epochs_for_render(engine, stac_source, &mut pq_stac, stac_prefix, true)
        .await?;
    let multi_epoch = r.items.len() > 1;
    let assets = r.assets;
    let slot_bands = r.slot_bands;
    let db = if assets.len() > 1 {
        assets.len() as u16
    } else {
        assets[0].band_count()
    };
    let ext = ext_opt.or(pq_stac.format_param.as_deref()).unwrap_or("png");
    let (fmt, ct) = parse_ext_format(ext, pq_stac.webp_quality, pq_stac.jpeg_quality)?;
    let st = widest_sample_type(&assets);
    let mut bands = build_resolved_band_request_for_assets(
        engine,
        &mut pq_stac,
        &assets,
        slot_bands.as_deref(),
        db,
        st,
        fmt,
        ct,
    )
    .await?;
    let grid_asset = target_grid_asset(&assets, &bands);
    let first_cog = grid_asset.as_cog().map(|c| c.as_ref());
    let (crs, full_w, full_h, prim_wgs, _, nat_epsg, nat_bbox_opt) =
        asset_crs_and_bounds_with_ortho(engine, grid_asset, &ortho)?;
    let rpc_active = first_cog
        .map(|c| cogzilla_tiler::ortho::resolve_cog_rpc(c, &ortho))
        .transpose()?
        .flatten()
        .is_some();
    let bbox = if multi_epoch {
        compute_epochs_wgs84_bounds(
            engine,
            &r.items,
            Some((&assets, &r.slot_epochs, &r.referenced_epochs, r.footprint_mode)),
            &pq_stac,
        )
        .await?
    } else {
        prim_wgs
    };
    let nat_bbox = nat_bbox_opt.unwrap_or(bbox);
    let fmt = if auto_fmt {
        OutputFormat::RawRgba
    } else {
        render_output_format(fmt, ct, &pq_stac, first_cog, &bands, st, slot_bands.is_none())
    };
    if pq_stac.unscale {
        apply_unscale_cogs(&mut bands, &assets, slot_bands.as_deref());
    }
    let custom_lut = resolve_custom_lut_opt(&pq_stac, first_cog, &bands)?;
    let cf = pq_stac.parse_color_formula()?;
    let all_same_cog_grid = assets.iter().all(|a| matches!(a, StacRasterAsset::Cog(_))) && {
        let cogs: Vec<Arc<cogzilla_io::OpenedCog>> =
            assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
        crate::engine::cogs_share_base_grid(&cogs)
    };

    let (data, out_bbox, out_w, out_h, out_epsg) = if let Some((ref dst_crs, dst_epsg)) = pq_stac.dst_crs {
        let dst_bbox = reproject_wgs84_bounds(bbox, dst_crs)?;
        let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
            primary_query_dims_with_ortho(
                engine, grid_asset, dst_crs, bbox, dst_bbox, pq_stac.max_size, pq_stac.width,
                pq_stac.height, &ortho,
            )
        });
        let rs = primary_resample(engine, &pq_stac, grid_asset, dst_epsg);
        let d = render_stac_raster_bbox_opt_with_ortho(
            engine, &assets, slot_bands.as_deref(), dst_bbox, dst_crs, false, out_w, out_h, None,
            &bands, rs, fmt, pq_stac.nodata, custom_lut.as_ref(), cf.as_ref(),
            pq_stac.return_mask, pq_stac.unscale, &ortho,
        )
        .await?;
        (d, dst_bbox, out_w, out_h, dst_epsg)
    } else if multi_epoch && (!all_same_cog_grid || r.footprint_mode == EpochFootprintMode::Union) {
        let (eval_crs, eval_epsg) =
            if nat_epsg.is_some() && !matches!(crs, cogzilla_proj::CrsModel::Geographic) {
                (crs, nat_epsg.unwrap_or(4326))
            } else {
                (cogzilla_proj::CrsModel::Geographic, 4326)
            };
        let eval_bbox = reproject_wgs84_bounds(bbox, &eval_crs)?;
        let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
            let (dw, dh) = aspect_preserving_dims(eval_bbox, pq_stac.max_size);
            resolve_query_dims(dw, dh, pq_stac.width, pq_stac.height)
        });
        let rs = primary_resample(engine, &pq_stac, grid_asset, eval_epsg);
        let d = render_stac_raster_bbox_opt(
            engine, &assets, slot_bands.as_deref(), eval_bbox, &eval_crs, false, out_w, out_h,
            None, &bands, rs, fmt, pq_stac.nodata, custom_lut.as_ref(), cf.as_ref(),
            pq_stac.return_mask, pq_stac.unscale,
        )
        .await?;
        (d, eval_bbox, out_w, out_h, eval_epsg)
    } else {
        let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
            let scale = (pq_stac.max_size as f64) / (full_w.max(full_h) as f64);
            let def_w = ((full_w as f64 * scale.min(1.0)).ceil() as u32).max(1);
            let def_h = ((full_h as f64 * scale.min(1.0)).ceil() as u32).max(1);
            resolve_query_dims(def_w, def_h, pq_stac.width, pq_stac.height)
        });
        let north_up_aligned = first_cog.is_none_or(|c| {
            let f = c.index.full_res();
            f.pixel_to_crs.is_axis_aligned() && f.pixel_to_crs.a > 0.0 && f.pixel_to_crs.e < 0.0
        }) && match grid_asset {
            StacRasterAsset::Cog(_) => true,
            StacRasterAsset::Zarr(z) => z.geo.is_regular(),
        };
        if (ct == GEOTIFF_CONTENT_TYPE && (nat_epsg.is_none() || rpc_active))
            || (rpc_active && ortho.is_explicitly_requested())
        {
            let rs = primary_resample(engine, &pq_stac, grid_asset, 4326);
            let d = render_stac_raster_bbox_opt_with_ortho(
                engine, &assets, slot_bands.as_deref(), bbox, &cogzilla_proj::CrsModel::Geographic,
                false, out_w, out_h, None, &bands, rs, fmt, pq_stac.nodata, custom_lut.as_ref(),
                cf.as_ref(), pq_stac.return_mask, pq_stac.unscale, &ortho,
            )
            .await?;
            (d, bbox, out_w, out_h, 4326)
        } else if ct == GEOTIFF_CONTENT_TYPE && !north_up_aligned {
            let epsg = nat_epsg.unwrap_or(4326);
            let d = render_stac_raster_bbox_opt_with_ortho(
                engine, &assets, slot_bands.as_deref(), nat_bbox, &crs, false, out_w, out_h, None,
                &bands, pq_stac.resample, fmt, pq_stac.nodata, custom_lut.as_ref(), cf.as_ref(),
                pq_stac.return_mask, pq_stac.unscale, &ortho,
            )
            .await?;
            (d, nat_bbox, out_w, out_h, epsg)
        } else {
            let d = render_stac_raster_bbox_opt_with_ortho(
                engine, &assets, slot_bands.as_deref(), bbox, &cogzilla_proj::CrsModel::Geographic,
                true, out_w, out_h, None, &bands, pq_stac.resample, fmt, pq_stac.nodata,
                custom_lut.as_ref(), cf.as_ref(), pq_stac.return_mask, pq_stac.unscale, &ortho,
            )
            .await?;
            (d, nat_bbox, out_w, out_h, nat_epsg.unwrap_or(4326))
        }
    };

    let (data, ct) = finalize_image_output(
        data,
        ct,
        fmt,
        auto_fmt,
        out_w,
        out_h,
        out_bbox,
        out_epsg,
        pq_stac.jpeg_quality,
        pq_stac.return_mask,
        geotiff_stage_options(&pq_stac, fmt, ct, stac_has_typed_retype),
    );
    *geo_meta = Some((out_bbox, Some(out_epsg), false));
    Ok((data, ct))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_bbox(
    engine: &TileEngine,
    stac_source: &StacSource,
    stac_prefix: &str,
    mut pq_stac: ParsedQuery,
    bbox_seg: &str,
    dims_ext_opt: Option<&str>,
    stac_has_typed_retype: bool,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq_stac.ortho_options();
    let Some((raw_bbox, bbox_ext)) = parse_bbox4(bbox_seg) else {
        return Err(EngineError::BadRequest("invalid bbox".into()));
    };
    let bbox = resolve_input_bbox(raw_bbox, pq_stac.coord_crs.as_ref())?;
    let (explicit_dims, ext_opt) = match dims_ext_opt {
        Some(dims_ext) => {
            let (w, h, e) = parse_wxh_ext(dims_ext).map_err(EngineError::BadRequest)?;
            (Some((w, h)), e)
        }
        None => (None, bbox_ext),
    };
    let auto_fmt = explicit_dims.is_none() && ext_opt.is_none() && pq_stac.format_param.is_none();

    let r = resolve_stac_epochs_for_render(engine, stac_source, &mut pq_stac, stac_prefix, true)
        .await?;
    let wgs_bbox = bbox_to_wgs84(bbox, pq_stac.coord_crs.as_ref())?;
    check_epochs_intersect_wgs84(
        engine,
        &r.items,
        &r.assets,
        &r.slot_epochs,
        &r.referenced_epochs,
        r.footprint_mode,
        wgs_bbox,
    )?;
    let assets = r.assets;
    let slot_bands = r.slot_bands;
    let first_cog = assets[0].as_cog().map(|c| c.as_ref());
    let db = if assets.len() > 1 {
        assets.len() as u16
    } else {
        assets[0].band_count()
    };
    let ext = ext_opt.or(pq_stac.format_param.as_deref()).unwrap_or("png");
    let (fmt, ct) = parse_ext_format(ext, pq_stac.webp_quality, pq_stac.jpeg_quality)?;
    let st = widest_sample_type(&assets);
    let mut bands = build_resolved_band_request_for_assets(
        engine,
        &mut pq_stac,
        &assets,
        slot_bands.as_deref(),
        db,
        st,
        fmt,
        ct,
    )
    .await?;
    let fmt = if auto_fmt {
        OutputFormat::RawRgba
    } else {
        render_output_format(fmt, ct, &pq_stac, first_cog, &bands, st, slot_bands.is_none())
    };
    if pq_stac.unscale {
        apply_unscale_cogs(&mut bands, &assets, slot_bands.as_deref());
    }
    let custom_lut = resolve_custom_lut_opt(&pq_stac, first_cog, &bands)?;
    let cf = pq_stac.parse_color_formula()?;
    let bbox_max = effective_bbox_max_size(&pq_stac);

    let (dst_crs, out_bbox, epsg) = if let Some((c, e)) = resolve_bbox_dst_crs(&pq_stac)
        .filter(|(_, e)| *e != 4326 && *e != 3857)
        .or_else(|| pq_stac.dst_crs.clone())
    {
        let b = if pq_stac.coord_crs_epsg == Some(e) {
            bbox
        } else {
            reproject_wgs84_bounds(wgs_bbox, &c)?
        };
        (c, b, e)
    } else if pq_stac.coord_crs_3857 {
        (cogzilla_proj::CrsModel::Epsg3857, bbox, 3857u16)
    } else {
        (cogzilla_proj::CrsModel::Geographic, wgs_bbox, 4326u16)
    };
    let grid_asset = if explicit_dims.is_none() {
        target_grid_asset(&assets, &bands)
    } else {
        &assets[0]
    };
    let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
        primary_query_dims_with_ortho(
            engine, grid_asset, &dst_crs, wgs_bbox, out_bbox, bbox_max, pq_stac.width,
            pq_stac.height, &ortho,
        )
    });
    let resample = primary_resample(engine, &pq_stac, grid_asset, epsg);
    let data = render_stac_raster_bbox_opt_with_ortho(
        engine,
        &assets,
        slot_bands.as_deref(),
        out_bbox,
        &dst_crs,
        false,
        out_w,
        out_h,
        None,
        &bands,
        resample,
        fmt,
        pq_stac.nodata,
        custom_lut.as_ref(),
        cf.as_ref(),
        pq_stac.return_mask,
        pq_stac.unscale,
        &ortho,
    )
    .await?;

    let (data, ct) = finalize_image_output(
        data,
        ct,
        fmt,
        auto_fmt,
        out_w,
        out_h,
        out_bbox,
        epsg,
        pq_stac.jpeg_quality,
        pq_stac.return_mask,
        geotiff_stage_options(&pq_stac, fmt, ct, stac_has_typed_retype),
    );
    *geo_meta = Some((out_bbox, Some(epsg), false));
    Ok((data, ct))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_feature<B>(
    engine: &TileEngine,
    stac_source: &StacSource,
    stac_prefix: &str,
    mut pq_stac: ParsedQuery,
    dims_ext_opt: Option<&str>,
    feat_ext_opt: Option<&str>,
    req: Request<B>,
    stac_has_typed_retype: bool,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let ortho = pq_stac.ortho_options();
    let (explicit_dims, ext_opt) = match dims_ext_opt {
        Some(dims_ext) => {
            let (w, h, e) = parse_wxh_ext(dims_ext).map_err(EngineError::BadRequest)?;
            (Some((w, h)), e)
        }
        None => (None, feat_ext_opt),
    };
    let auto_fmt = explicit_dims.is_none() && ext_opt.is_none() && pq_stac.format_param.is_none();
    let max_sz = effective_bbox_max_size(&pq_stac);

    let body_bytes = read_limited_body(req.into_body()).await?;
    let geojson: serde_json::Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    let (mask, bbox) = PolygonMask::from_geojson_in_crs(&geojson, pq_stac.coord_crs.as_ref())?;

    let r = resolve_stac_epochs_for_render(engine, stac_source, &mut pq_stac, stac_prefix, true)
        .await?;
    check_epochs_intersect_wgs84(
        engine,
        &r.items,
        &r.assets,
        &r.slot_epochs,
        &r.referenced_epochs,
        r.footprint_mode,
        bbox,
    )?;
    let assets = r.assets;
    let slot_bands = r.slot_bands;
    let first_cog = assets[0].as_cog().map(|c| c.as_ref());
    let db = if assets.len() > 1 {
        assets.len() as u16
    } else {
        assets[0].band_count()
    };
    let ext = ext_opt.or(pq_stac.format_param.as_deref()).unwrap_or("png");
    let (fmt, ct) = parse_ext_format(ext, pq_stac.webp_quality, pq_stac.jpeg_quality)?;
    let st = widest_sample_type(&assets);
    let mut bands = build_resolved_band_request_for_assets(
        engine,
        &mut pq_stac,
        &assets,
        slot_bands.as_deref(),
        db,
        st,
        fmt,
        ct,
    )
    .await?;
    let fmt = if auto_fmt {
        OutputFormat::RawRgba
    } else {
        render_output_format(fmt, ct, &pq_stac, first_cog, &bands, st, slot_bands.is_none())
    };
    if pq_stac.unscale {
        apply_unscale_cogs(&mut bands, &assets, slot_bands.as_deref());
    }
    let custom_lut = resolve_custom_lut_opt(&pq_stac, first_cog, &bands)?;
    let cf = pq_stac.parse_color_formula()?;
    let grid_asset = target_grid_asset(&assets, &bands);
    let (dst_crs, out_bbox, out_epsg) = match resolve_bbox_dst_crs(&pq_stac) {
        Some((c, e)) => {
            let b = reproject_wgs84_bounds(bbox, &c)?;
            (c, b, e)
        }
        None => (cogzilla_proj::CrsModel::Geographic, bbox, 4326u16),
    };
    let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
        primary_query_dims_with_ortho(
            engine, grid_asset, &dst_crs, bbox, out_bbox, max_sz, pq_stac.width, pq_stac.height,
            &ortho,
        )
    });
    let resample = primary_resample(engine, &pq_stac, grid_asset, out_epsg);
    let mask_opt = pq_stac.shape_mask.then_some(&mask);
    let data = render_stac_raster_bbox_opt_with_ortho(
        engine,
        &assets,
        slot_bands.as_deref(),
        out_bbox,
        &dst_crs,
        false,
        out_w,
        out_h,
        mask_opt,
        &bands,
        resample,
        fmt,
        pq_stac.nodata,
        custom_lut.as_ref(),
        cf.as_ref(),
        pq_stac.return_mask,
        pq_stac.unscale,
        &ortho,
    )
    .await?;
    let (data, ct) = finalize_image_output(
        data,
        ct,
        fmt,
        auto_fmt,
        out_w,
        out_h,
        out_bbox,
        out_epsg,
        pq_stac.jpeg_quality,
        pq_stac.return_mask,
        geotiff_stage_options(&pq_stac, fmt, ct, stac_has_typed_retype),
    );
    *geo_meta = Some((out_bbox, Some(out_epsg), false));
    Ok((data, ct))
}
