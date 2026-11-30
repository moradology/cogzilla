//! Thin raster rendering handlers (`/map`, `/preview`, `/bbox`, `/feature`) for `/stac/*`.

use super::*;

struct RenderStyle {
    bands: BandRequest,
    fmt: OutputFormat,
    ct: &'static str,
    custom_lut: Option<cogzilla_kernel::CustomColormap>,
    cf: Option<ColorFormula>,
}

async fn prepare_render_style(
    engine: &TileEngine,
    pq: &mut ParsedQuery,
    assets: &[StacRasterAsset],
    slot_bands: Option<&[u16]>,
    ext: &str,
    auto_fmt: bool,
) -> Result<RenderStyle, EngineError> {
    let db = if assets.len() > 1 { assets.len() as u16 } else { assets[0].band_count() };
    let (fmt, ct) = parse_ext_format(ext, pq.webp_quality, pq.jpeg_quality)?;
    let st = widest_sample_type(assets);
    let mut bands = build_resolved_band_request_for_assets(engine, pq, assets, slot_bands, db, st, fmt, ct).await?;
    let first_cog = target_grid_asset(assets, &bands).as_cog().map(|c| c.as_ref());
    let fmt = if auto_fmt {
        OutputFormat::RawRgba
    } else {
        render_output_format(fmt, ct, pq, first_cog, &bands, st, slot_bands.is_none())
    };
    if pq.unscale {
        apply_unscale_cogs(&mut bands, assets, slot_bands);
    }
    let custom_lut = resolve_custom_lut_opt(pq, first_cog, &bands)?;
    let cf = pq.parse_color_formula()?;
    Ok(RenderStyle { bands, fmt, ct, custom_lut, cf })
}

#[allow(clippy::too_many_arguments)]
async fn render_and_finalize(
    engine: &TileEngine,
    assets: &[StacRasterAsset],
    slot_bands: Option<&[u16]>,
    out_bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
    native_preview: bool,
    out_w: u32,
    out_h: u32,
    mask: Option<&PolygonMask>,
    resample: ResampleMode,
    style: &RenderStyle,
    pq: &ParsedQuery,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
    auto_fmt: bool,
    out_epsg: u16,
    stac_has_typed_retype: bool,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError> {
    let data = render_stac_raster_bbox_opt_with_ortho(
        engine, assets, slot_bands, out_bbox, dst_crs, native_preview, out_w, out_h, mask,
        &style.bands, resample, style.fmt, pq.nodata, style.custom_lut.as_ref(), style.cf.as_ref(),
        pq.return_mask, pq.unscale, ortho,
    )
    .await?;
    let (data, ct) = finalize_image_output(
        data, style.ct, style.fmt, auto_fmt, out_w, out_h, out_bbox, out_epsg,
        pq.jpeg_quality, pq.return_mask, geotiff_stage_options(pq, style.fmt, style.ct, stac_has_typed_retype),
    );
    *geo_meta = Some((out_bbox, Some(out_epsg), false));
    Ok((data, ct))
}

pub(super) async fn handle_map(
    engine: &TileEngine,
    stac_source: &StacSource,
    stac_prefix: &str,
    mut pq: ParsedQuery,
    stac_has_typed_retype: bool,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq.ortho_options();
    let r = resolve_stac_epochs_for_render(engine, stac_source, &mut pq, stac_prefix, true).await?;
    let (dst_crs, dst_epsg) = pq.dst_crs.clone()
        .or_else(|| pq.bounds_crs.clone())
        .unwrap_or((cogzilla_proj::CrsModel::Geographic, 4326));
    let out_bbox = if let Some(raw_bbox) = pq.bbox_param {
        let raw_bbox = resolve_input_bbox(raw_bbox, pq.bbox_crs.as_ref().map(|(c, _)| c))?;
        let wb = bbox_to_wgs84(raw_bbox, pq.bbox_crs.as_ref().map(|(c, _)| c))?;
        check_epochs_intersect_wgs84(engine, &r.items, &r.assets, &r.slot_epochs, &r.referenced_epochs, r.footprint_mode, wb)?;
        if pq.bbox_crs.as_ref().map(|(_, e)| *e) == Some(dst_epsg) || (pq.bbox_crs.is_none() && dst_epsg == 4326) {
            normalize_render_bbox(raw_bbox, &dst_crs)?
        } else {
            normalize_render_bbox(reproject_wgs84_bounds(wb, &dst_crs)?, &dst_crs)?
        }
    } else {
        let wb = compute_epochs_wgs84_bounds(
            engine, &r.items, Some((&r.assets, &r.slot_epochs, &r.referenced_epochs, r.footprint_mode)), &pq,
        ).await?;
        normalize_render_bbox(reproject_wgs84_bounds(wb, &dst_crs)?, &dst_crs)?
    };
    let (def_w, def_h) = aspect_preserving_dims(out_bbox, pq.max_size);
    let (out_w, out_h) = resolve_query_dims(def_w, def_h, pq.width, pq.height);
    let ext = pq.format_param.clone().unwrap_or_else(|| "png".into());
    let style = prepare_render_style(engine, &mut pq, &r.assets, r.slot_bands.as_deref(), &ext, false).await?;
    let resample = primary_resample(engine, &pq, &r.assets[0], dst_epsg);
    render_and_finalize(
        engine, &r.assets, r.slot_bands.as_deref(), out_bbox, &dst_crs, false, out_w, out_h,
        None, resample, &style, &pq, &ortho, false, dst_epsg, stac_has_typed_retype, geo_meta,
    ).await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_preview(
    engine: &TileEngine,
    stac_source: &StacSource,
    stac_prefix: &str,
    mut pq: ParsedQuery,
    explicit_dims: Option<(u32, u32)>,
    ext_opt: Option<&str>,
    stac_has_typed_retype: bool,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq.ortho_options();
    let auto_fmt = explicit_dims.is_none() && ext_opt.is_none() && pq.format_param.is_none();
    let r = resolve_stac_epochs_for_render(engine, stac_source, &mut pq, stac_prefix, true).await?;
    let multi_epoch = r.items.len() > 1;
    let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png").to_string();
    let style = prepare_render_style(engine, &mut pq, &r.assets, r.slot_bands.as_deref(), &ext, auto_fmt).await?;
    let grid_asset = target_grid_asset(&r.assets, &style.bands);
    let first_cog = grid_asset.as_cog().map(|c| c.as_ref());
    let (crs, full_w, full_h, prim_wgs, _, nat_epsg, nat_bbox_opt) =
        asset_crs_and_bounds_with_ortho(engine, grid_asset, &ortho)?;
    let rpc_active = first_cog.map(|c| cogzilla_tiler::ortho::resolve_cog_rpc(c, &ortho)).transpose()?.flatten().is_some();
    let bbox = if multi_epoch {
        compute_epochs_wgs84_bounds(
            engine, &r.items, Some((&r.assets, &r.slot_epochs, &r.referenced_epochs, r.footprint_mode)), &pq,
        ).await?
    } else {
        prim_wgs
    };
    let nat_bbox = nat_bbox_opt.unwrap_or(bbox);
    let all_same_cog_grid = r.assets.iter().all(|a| matches!(a, StacRasterAsset::Cog(_))) && {
        let cogs: Vec<_> = r.assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
        crate::engine::cogs_share_base_grid(&cogs)
    };

    if let Some((ref dst_crs, dst_epsg)) = pq.dst_crs {
        let dst_bbox = reproject_wgs84_bounds(bbox, dst_crs)?;
        let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
            primary_query_dims_with_ortho(engine, grid_asset, dst_crs, bbox, dst_bbox, pq.max_size, pq.width, pq.height, &ortho)
        });
        let rs = primary_resample(engine, &pq, grid_asset, dst_epsg);
        return render_and_finalize(
            engine, &r.assets, r.slot_bands.as_deref(), dst_bbox, dst_crs, false, out_w, out_h,
            None, rs, &style, &pq, &ortho, auto_fmt, dst_epsg, stac_has_typed_retype, geo_meta,
        ).await;
    }
    if multi_epoch && (!all_same_cog_grid || r.footprint_mode == EpochFootprintMode::Union) {
        let (eval_crs, eval_epsg) = if nat_epsg.is_some() && !matches!(crs, cogzilla_proj::CrsModel::Geographic) {
            (crs, nat_epsg.unwrap_or(4326))
        } else {
            (cogzilla_proj::CrsModel::Geographic, 4326)
        };
        let eval_bbox = reproject_wgs84_bounds(bbox, &eval_crs)?;
        let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
            let (dw, dh) = aspect_preserving_dims(eval_bbox, pq.max_size);
            resolve_query_dims(dw, dh, pq.width, pq.height)
        });
        let rs = primary_resample(engine, &pq, grid_asset, eval_epsg);
        return render_and_finalize(
            engine, &r.assets, r.slot_bands.as_deref(), eval_bbox, &eval_crs, false, out_w, out_h,
            None, rs, &style, &pq, &cogzilla_tiler::ortho::OrthoOptions::default(), auto_fmt, eval_epsg, stac_has_typed_retype, geo_meta,
        ).await;
    }

    let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
        let scale = (pq.max_size as f64) / (full_w.max(full_h) as f64);
        resolve_query_dims(
            ((full_w as f64 * scale.min(1.0)).ceil() as u32).max(1),
            ((full_h as f64 * scale.min(1.0)).ceil() as u32).max(1),
            pq.width, pq.height,
        )
    });
    let north_up_aligned = first_cog.is_none_or(|c| {
        let f = c.index.full_res();
        f.pixel_to_crs.is_axis_aligned() && f.pixel_to_crs.a > 0.0 && f.pixel_to_crs.e < 0.0
    }) && match grid_asset {
        StacRasterAsset::Cog(_) => true,
        StacRasterAsset::Zarr(z) => z.geo.is_regular(),
    };
    if (style.ct == GEOTIFF_CONTENT_TYPE && (nat_epsg.is_none() || rpc_active)) || (rpc_active && ortho.is_explicitly_requested()) {
        let rs = primary_resample(engine, &pq, grid_asset, 4326);
        render_and_finalize(
            engine, &r.assets, r.slot_bands.as_deref(), bbox, &cogzilla_proj::CrsModel::Geographic,
            false, out_w, out_h, None, rs, &style, &pq, &ortho, auto_fmt, 4326, stac_has_typed_retype, geo_meta,
        ).await
    } else if style.ct == GEOTIFF_CONTENT_TYPE && !north_up_aligned {
        render_and_finalize(
            engine, &r.assets, r.slot_bands.as_deref(), nat_bbox, &crs, false, out_w, out_h,
            None, pq.resample, &style, &pq, &ortho, auto_fmt, nat_epsg.unwrap_or(4326), stac_has_typed_retype, geo_meta,
        ).await
    } else {
        let data = render_stac_raster_bbox_opt_with_ortho(
            engine, &r.assets, r.slot_bands.as_deref(), bbox, &cogzilla_proj::CrsModel::Geographic,
            true, out_w, out_h, None, &style.bands, pq.resample, style.fmt, pq.nodata,
            style.custom_lut.as_ref(), style.cf.as_ref(), pq.return_mask, pq.unscale, &ortho,
        ).await?;
        let out_epsg = nat_epsg.unwrap_or(4326);
        let (data, ct) = finalize_image_output(
            data, style.ct, style.fmt, auto_fmt, out_w, out_h, nat_bbox, out_epsg,
            pq.jpeg_quality, pq.return_mask, geotiff_stage_options(&pq, style.fmt, style.ct, stac_has_typed_retype),
        );
        *geo_meta = Some((nat_bbox, Some(out_epsg), false));
        Ok((data, ct))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_bbox(
    engine: &TileEngine,
    stac_source: &StacSource,
    stac_prefix: &str,
    mut pq: ParsedQuery,
    bbox_seg: &str,
    dims_ext_opt: Option<&str>,
    stac_has_typed_retype: bool,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq.ortho_options();
    let Some((raw_bbox, bbox_ext)) = parse_bbox4(bbox_seg) else {
        return Err(EngineError::BadRequest("invalid bbox".into()));
    };
    let bbox = resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?;
    let (explicit_dims, ext_opt) = match dims_ext_opt {
        Some(de) => { let (w, h, e) = parse_wxh_ext(de).map_err(EngineError::BadRequest)?; (Some((w, h)), e) }
        None => (None, bbox_ext),
    };
    let auto_fmt = explicit_dims.is_none() && ext_opt.is_none() && pq.format_param.is_none();
    let r = resolve_stac_epochs_for_render(engine, stac_source, &mut pq, stac_prefix, true).await?;
    let wgs_bbox = bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?;
    check_epochs_intersect_wgs84(engine, &r.items, &r.assets, &r.slot_epochs, &r.referenced_epochs, r.footprint_mode, wgs_bbox)?;
    let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png").to_string();
    let style = prepare_render_style(engine, &mut pq, &r.assets, r.slot_bands.as_deref(), &ext, auto_fmt).await?;
    let (dst_crs, out_bbox, epsg) = cogzilla_tiler::stac::server_render::select_bbox_target(
        bbox, wgs_bbox, resolve_bbox_dst_crs(&pq), pq.dst_crs.clone(), pq.coord_crs_epsg, pq.coord_crs_3857,
    )?;
    let grid_asset = if explicit_dims.is_none() { target_grid_asset(&r.assets, &style.bands) } else { &r.assets[0] };
    let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
        primary_query_dims_with_ortho(engine, grid_asset, &dst_crs, wgs_bbox, out_bbox, effective_bbox_max_size(&pq), pq.width, pq.height, &ortho)
    });
    let resample = primary_resample(engine, &pq, grid_asset, epsg);
    render_and_finalize(
        engine, &r.assets, r.slot_bands.as_deref(), out_bbox, &dst_crs, false, out_w, out_h,
        None, resample, &style, &pq, &ortho, auto_fmt, epsg, stac_has_typed_retype, geo_meta,
    ).await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_feature<B>(
    engine: &TileEngine,
    stac_source: &StacSource,
    stac_prefix: &str,
    mut pq: ParsedQuery,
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
    let ortho = pq.ortho_options();
    let (explicit_dims, ext_opt) = match dims_ext_opt {
        Some(de) => { let (w, h, e) = parse_wxh_ext(de).map_err(EngineError::BadRequest)?; (Some((w, h)), e) }
        None => (None, feat_ext_opt),
    };
    let auto_fmt = explicit_dims.is_none() && ext_opt.is_none() && pq.format_param.is_none();
    let body_bytes = read_limited_body(req.into_body()).await?;
    let geojson: serde_json::Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    let (mask, bbox) = PolygonMask::from_geojson_in_crs(&geojson, pq.coord_crs.as_ref())?;
    let r = resolve_stac_epochs_for_render(engine, stac_source, &mut pq, stac_prefix, true).await?;
    check_epochs_intersect_wgs84(engine, &r.items, &r.assets, &r.slot_epochs, &r.referenced_epochs, r.footprint_mode, bbox)?;
    let ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png").to_string();
    let style = prepare_render_style(engine, &mut pq, &r.assets, r.slot_bands.as_deref(), &ext, auto_fmt).await?;
    let grid_asset = target_grid_asset(&r.assets, &style.bands);
    let (dst_crs, out_bbox, out_epsg) = match resolve_bbox_dst_crs(&pq) {
        Some((c, e)) => (c.clone(), reproject_wgs84_bounds(bbox, &c)?, e),
        None => (cogzilla_proj::CrsModel::Geographic, bbox, 4326u16),
    };
    let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
        primary_query_dims_with_ortho(engine, grid_asset, &dst_crs, bbox, out_bbox, effective_bbox_max_size(&pq), pq.width, pq.height, &ortho)
    });
    let resample = primary_resample(engine, &pq, grid_asset, out_epsg);
    let mask_opt = pq.shape_mask.then_some(&mask);
    render_and_finalize(
        engine, &r.assets, r.slot_bands.as_deref(), out_bbox, &dst_crs, false, out_w, out_h,
        mask_opt, resample, &style, &pq, &ortho, auto_fmt, out_epsg, stac_has_typed_retype, geo_meta,
    ).await
}
