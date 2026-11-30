use super::*;

pub(super) fn validate_mosaic_tile_params(_pq: &ParsedQuery, tile_size: u32) -> Result<(), EngineError> {
    let max_ts = crate::config::Config::global().max_tilesize;
    if !(64..=max_ts).contains(&tile_size) {
        return Err(EngineError::BadRequest(format!(
            "mosaic tile_size must be in 64..={max_ts} (got {tile_size})"
        )));
    }
    Ok(())
}

pub(super) fn default_raw_band_count(bands: &BandRequest, pixel_selection: Selection) -> usize {
    if pixel_selection == Selection::Count {
        return 1;
    }
    let raw_nb = bands.output_bands();
    if pixel_selection.by_last_band() {
        raw_nb.saturating_sub(1).max(1)
    } else {
        raw_nb
    }
}

/// Hard memory budget (64 MiB) for `pixel_selection=median`, which must buffer
/// per-scene planes in order to compute exact per-pixel medians.
pub(super) const MAX_MEDIAN_BUFFER_BYTES: usize = 64 * 1024 * 1024;

/// Rewrite STAC asset names (e.g. `(nir-red)/(nir+red)`) in `pq.expr_raw` to positional `b1..bn`
/// when `pq.assets` lists the requested asset order, leaving presets like `ndvi` and positional `b1` intact.
pub(super) fn prepare_mosaic_pq(pq: &ParsedQuery) -> Result<ParsedQuery, EngineError> {
    if pq.assets.is_empty() {
        return Ok(pq.clone());
    }
    let Some(raw) = pq.expr_raw.as_deref() else {
        return Ok(pq.clone());
    };
    if !names_in_expression(raw, &pq.assets) {
        return Ok(pq.clone());
    }
    let mut out = pq.clone();
    out.expr_raw = Some(crate::stac::rewrite_stac_expr(raw, &pq.assets)?);
    Ok(out)
}

pub(super) async fn open_scene_cogs(
    engine: &TileEngine,
    scene: &[String],
    nodata: Option<f32>,
) -> Result<Vec<Arc<cogzilla_io::OpenedCog>>, EngineError> {
    match open_query_urls(engine, scene, nodata).await {
        Ok(cogs) => Ok(cogs),
        Err(EngineError::Io(e)) if !e.is_fatal() => Err(crate::engine::asset_fetch_error(
            scene.first().map(String::as_str).unwrap_or(""),
            e,
        )),
        Err(e) => Err(e),
    }
}

pub(super) async fn open_first_mosaic_scene_cogs(
    engine: &TileEngine,
    scenes: &[Vec<String>],
) -> Result<Vec<Arc<cogzilla_io::OpenedCog>>, EngineError> {
    let mut last_err: Option<EngineError> = None;
    for scene in scenes.iter().take(16) {
        match open_scene_cogs(engine, scene, None).await {
            Ok(cogs) => return Ok(cogs),
            Err(e) if e.is_fatal() => return Err(e),
            Err(e) => last_err = Some(e),
        }
    }
    Err(last_err.unwrap_or_else(|| {
        EngineError::BadGateway("mosaic contains no readable scenes".into())
    }))
}

pub(super) fn scene_data_bands_and_dtype(
    cogs: &[Arc<cogzilla_io::OpenedCog>],
) -> (u16, cogzilla_raster::SampleType) {
    if cogs.len() == 1 {
        let full = cogs[0].index.full_res();
        (data_band_count(full), full.sample_type)
    } else {
        (cogs.len().min(u16::MAX as usize) as u16, reads_type(cogs))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn render_scene_crs_bbox(
    engine: &TileEngine,
    cogs: &[Arc<cogzilla_io::OpenedCog>],
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&PolygonMask>,
    bands: &BandRequest,
    resample: ResampleMode,
    fmt: OutputFormat,
    nodata: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    cf: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
) -> Result<Bytes, EngineError> {
    if cogs.len() > 1 && !cogzilla_tiler::mosaic::on_one_grid(cogs) {
        let slot_bands = vec![1u16; cogs.len()];
        return cogzilla_tiler::stac::multi_asset::render_multi_asset_bbox(
            &engine.tiler,
            cogs,
            &slot_bands,
            bbox,
            dst_crs,
            false,
            out_w,
            out_h,
            poly_mask,
            bands,
            resample,
            fmt,
            nodata,
            custom_lut,
            cf,
            return_mask,
            unscale,
        )
        .await
        .map_err(Into::into);
    }
    render_crs_bbox(&engine.tiler,
        cogs,
        bbox,
        dst_crs,
        out_w,
        out_h,
        poly_mask,
        bands,
        resample,
        fmt,
        nodata,
        custom_lut,
        cf,
        return_mask,
        unscale,
    )
    .await
    .map_err(Into::into)
}

pub(super) async fn render_mosaic_scenes_pixel_selection(
    engine: &TileEngine,
    scenes: &[Vec<String>],
    treq: TileRequest,
    pq: &ParsedQuery,
    failed_out: &mut Vec<String>,
) -> Result<Bytes, EngineError> {
    let eff_pq = prepare_mosaic_pq(pq)?;
    let pq = &eff_pq;
    let scenes = &scenes[..scenes.len().min(64)];
    let out_dim = (treq.tile_size as f32 + 2.0 * pq.buffer).round() as u32;
    let bbox_3857 = web_mercator_buffered_3857_bbox(
        treq.tile.z,
        treq.tile.x,
        treq.tile.y,
        pq.buffer,
        treq.tile_size,
    );
    let n_px = (out_dim as usize) * (out_dim as usize);
    let mut first_lut: Option<cogzilla_kernel::CustomColormap> = None;

    // Only scene-holding methods (`median`, `p*`, `iqr`) retain scenes in MAX_MEDIAN_BUFFER_BYTES;
    // streaming methods keep a running figure for each pixel.
    let method = pq.pixel_selection;
    let mut fold: Option<Fold> = None;
    let mut taken = 0usize;
    let mut any_ok = false;
    let mut last_err: Option<EngineError> = None;

    for (scene_i, scene) in scenes.iter().enumerate() {
        if scene_i > 0 {
            tokio::task::consume_budget().await;
        }
        let cogs = match open_scene_cogs(engine, scene, pq.nodata).await {
            Ok(c) => c,
            Err(e) if e.is_fatal() => return Err(e),
            Err(e) => {
                failed_out.extend(scene.iter().cloned());
                last_err = Some(e);
                continue;
            }
        };
        let (data_bands, sample_type) = scene_data_bands_and_dtype(&cogs);
        let mut scene_bands = treq.bands.clone();
        if method.by_last_band()
            && pq.bidx.is_empty()
            && pq.expr_raw.is_none()
            && pq.algorithm.is_none()
            && data_bands >= 2
            && matches!(scene_bands, BandRequest::Single { .. } | BandRequest::Rgb { .. })
        {
            scene_bands = BandRequest::MultiBand {
                bands_1based: (1..=data_bands).collect(),
            };
        }
        if pq.unscale {
            apply_unscale_cogs(&mut scene_bands, &cogs, None);
        }
        if first_lut.is_none()
            && !(method.skips_custom_lut()
                && pq.custom_colormap_json.is_none())
        {
            first_lut = resolve_custom_lut(pq, &cogs[0], &scene_bands)?;
        }
        let resample = resolve_resample(Some(engine), pq, Some(&cogs[0]), 3857);
        let raw = match render_scene_crs_bbox(
            engine,
            &cogs,
            bbox_3857,
            &cogzilla_proj::CrsModel::Epsg3857,
            out_dim,
            out_dim,
            None,
            &scene_bands,
            resample,
            OutputFormat::RawF32,
            pq.nodata,
            None,
            None,
            pq.return_mask,
            pq.unscale,
        )
        .await
        {
            Ok(b) => b,
            Err(EngineError::NotFound(_)) => {
                any_ok = true;
                continue;
            }
            Err(EngineError::Io(e))
                if e.is_fatal() =>
            {
                return Err(EngineError::Io(e));
            }
            Err(e) => {
                failed_out.extend(scene.iter().cloned());
                last_err = Some(e);
                continue;
            }
        };
        any_ok = true;
        if n_px == 0 || raw.len() % (n_px * 4) != 0 {
            continue;
        }
        let nb = raw.len() / (n_px * 4);
        if nb == 0 {
            continue;
        }
        let fold = match &mut fold {
            Some(fold) => fold,
            None => {
                if method.by_last_band() && nb < 2 {
                    return Err(EngineError::BadRequest(
                        "pixel_selection by the last band needs at least two bands".into(),
                    ));
                }
                Fold::<f32>::check_working_limit(
                    method,
                    nb,
                    n_px,
                    MAX_MEDIAN_BUFFER_BYTES,
                    "tile_size, buffer, or band count",
                )?;
                let integer = reads_whole_numbers(pq.unscale, &scene_bands, sample_type);
                let absent = pq.nodata.or(cogs[0].index.nodata).unwrap_or(0.0);
                fold.insert(
                    Fold::new(method, nb, n_px, integer)
                        .absent_as(absent)
                        .with_quality_expr(pq.quality_expr.as_deref())?,
                )
            }
        };
        if fold.bands() != nb {
            continue;
        }
        taken += 1;
        Fold::<f32>::check_held_limit(
            method,
            taken,
            nb,
            n_px,
            MAX_MEDIAN_BUFFER_BYTES,
            "tile_size, buffer, or band count",
        )?;
        fold.add_le_bytes(&raw);
    }

    if !any_ok
        && let Some(err) = last_err
    {
        return Err(err);
    }
    let gpu_selected: Option<Selected<f32>> = fold
        .as_ref()
        .and_then(|f| f.try_gpu_composite(&engine.tiler, out_dim, out_dim));

    let offload_cpu = gpu_selected.is_none()
        && fold.is_some()
        && n_px >= 256 * 256
        && (method.holds_scenes() || n_px >= 512 * 512);
    crate::engine::block_in_place_if_multithread(offload_cpu, || {
        let selected = gpu_selected
            .or_else(|| fold.and_then(Fold::finish))
            .unwrap_or_else(|| {
                let bands = default_raw_band_count(&treq.bands, method);
                Selected { bands, values: vec![f32::NAN; bands * n_px] }
            });

        if matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy) {
            let mut out = bytes::BytesMut::with_capacity(selected.values.len() * 4);
            for v in &selected.values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            let raw = out.freeze();
            if matches!(treq.format, OutputFormat::Npy) {
                return Ok(cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(
                    raw,
                    selected.bands,
                    out_dim,
                    out_dim,
                    pq.return_mask,
                ));
            }
            return Ok(raw);
        }

        let rgba = paint_selected(selected, n_px, &treq.bands, pq, first_lut.as_ref())?;
        if let Some(gpu) = engine.accelerated() {
            return Ok(gpu.encode_rgba_output(
                out_dim as usize,
                out_dim as usize,
                &rgba,
                treq.format,
                pq.return_mask,
            ));
        }
        Ok(encode_rgba_output(
            out_dim as usize,
            out_dim as usize,
            &rgba,
            treq.format,
            pq.return_mask,
        ))
    })
}

/// The picture of what a pixel selection left: `pixels` RGBA pixels, by the rules in
/// [`paint`]. Three bands or more are red, green and blue (the first three); fewer are the
/// first band under the request's colour map. Kept from the single-scene renderer, where
/// rio-tiler has no equivalent or does otherwise: a raster's own palette and a colour map
/// given as JSON (`custom`, which the kernel looks up from the value). A range given
/// upside down is the ramp inverted, which is `rescale_byte`'s doing.
pub(super) fn paint_selected(
    mut selected: Selected,
    pixels: usize,
    bands: &BandRequest,
    pq: &ParsedQuery,
    custom: Option<&CustomColormap>,
) -> Result<Vec<u8>, EngineError> {
    let formula = pq.parse_color_formula()?;
    let three = selected.bands >= 3;
    // The request's own ranges and colour map where it has them for this many bands;
    // otherwise bytes as they are.
    let paint = match (Paint::of(bands), bands) {
        (Some(paint @ (Paint::Rgb { .. } | Paint::Lupton(_))), _) if three => paint,
        (Some(paint @ Paint::Gray { .. }), _) if !three => paint,
        (_, BandRequest::CustomExprRgb { rescale_min, rescale_max, .. }) if three => {
            Paint::Rgb { min: *rescale_min, max: *rescale_max }
        }
        (_, BandRequest::MultiBand { .. }) if three && !pq.rescale.is_empty() => {
            let r0 = pq.first_numeric_rescale()?.unwrap_or((0.0, 255.0));
            let r1 = pq.numeric_rescale_at(1)?.unwrap_or(r0);
            let r2 = pq.numeric_rescale_at(2)?.unwrap_or(r0);
            Paint::Rgb { min: [r0.0, r1.0, r2.0], max: [r0.1, r1.1, r2.1] }
        }
        (_, BandRequest::MultiBand { .. }) if !three && !pq.rescale.is_empty() => {
            let (min, max) = pq.first_numeric_rescale()?.unwrap_or((0.0, 255.0));
            Paint::Gray { min, max, colormap: pq.colormap }
        }
        _ if three => Paint::Rgb { min: [0.0; 3], max: [255.0; 3] },
        _ => Paint::Gray { min: 0.0, max: 255.0, colormap: pq.colormap },
    };
    if three {
        selected.bands = 3;
        let mut rgba = paint.rgba(&selected, pixels);
        if let Some(formula) = &formula {
            formula.apply_buffer_in_place(&mut rgba, 4);
        }
        return Ok(rgba);
    }
    if let (Some(custom), Paint::Gray { min, max, .. }) = (custom, paint) {
        let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(min, max);
        let mut rgba = vec![0u8; pixels * 4];
        for (px, v) in rgba.chunks_exact_mut(4).zip(&selected.values) {
            if v.is_finite() {
                px.copy_from_slice(&custom.lookup(*v, min, inv));
            }
        }
        // Under a colour map of the file's or the request's own, the formula is for the
        // finished picture.
        if let Some(formula) = &formula {
            formula.apply_buffer_in_place(&mut rgba, 4);
        }
        return Ok(rgba);
    }
    Ok(match &formula {
        Some(formula) => paint.rgba_through(&selected, pixels, &paint::formula_levels(formula)),
        None => paint.rgba(&selected, pixels),
    })
}

pub(super) async fn render_mosaic_tile_styled(
    engine: &TileEngine,
    urls: &[String],
    treq: TileRequest,
    pq: &ParsedQuery,
    first_has_colormap: bool,
    failed_out: &mut Vec<String>,
) -> Result<Bytes, EngineError> {
    let scenes: Vec<Vec<String>> = urls.iter().map(|u| vec![u.clone()]).collect();
    render_mosaic_scenes_styled(engine, &scenes, treq, pq, first_has_colormap, true, failed_out).await
}

pub(super) async fn render_mosaic_scenes_styled(
    engine: &TileEngine,
    scenes: &[Vec<String>],
    mut treq: TileRequest,
    pq: &ParsedQuery,
    first_has_colormap: bool,
    first_on_one_grid: bool,
    failed_out: &mut Vec<String>,
) -> Result<Bytes, EngineError> {
    let eff_pq = prepare_mosaic_pq(pq)?;
    let pq = &eff_pq;
    if pq.pixel_selection != Selection::First {
        return render_mosaic_scenes_pixel_selection(engine, scenes, treq, pq, failed_out).await;
    }
    let mut needs_bbox_mosaic = !first_on_one_grid
        || pq.nodata.is_some()
        || pq.custom_colormap_json.is_some()
        || pq.buffer > 0.0
        || matches!(treq.format, OutputFormat::Npy)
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
        || (matches!(
            treq.bands,
            BandRequest::CustomExprRgb { .. }
                | BandRequest::CustomExprMulti { .. }
                | BandRequest::MultiBand { .. }
                | BandRequest::Pansharpen { .. }
        ) && !matches!(treq.format, OutputFormat::RawF64 | OutputFormat::NpyF64))
        || matches!(treq.bands, BandRequest::Speckle { .. })
        || (treq.tile_size != 256 && treq.tile_size != 512);
    if !needs_bbox_mosaic
        && !pq.colormap_explicit
        && pq.custom_colormap_json.is_none()
        && first_has_colormap
    {
        needs_bbox_mosaic = true;
    }

    if needs_bbox_mosaic {
        let scenes = &scenes[..scenes.len().min(64)];
        let out_dim = (treq.tile_size as f32 + 2.0 * pq.buffer).round() as u32;
        let bbox_3857 = web_mercator_buffered_3857_bbox(
            treq.tile.z,
            treq.tile.x,
            treq.tile.y,
            pq.buffer,
            treq.tile_size,
        );
        let n_px = (out_dim as usize) * (out_dim as usize);
        if matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy) {
            let mut acc_f32: Option<(usize, Vec<f32>)> = None;
            let mut filled = 0usize;
            let mut any_ok = false;
            let mut last_err: Option<EngineError> = None;
            for (scene_i, scene) in scenes.iter().enumerate() {
                if scene_i > 0 {
                    tokio::task::consume_budget().await;
                }
                let cogs = match open_scene_cogs(engine, scene, pq.nodata).await {
                    Ok(c) => c,
                    Err(e) if e.is_fatal() => return Err(e),
                    Err(e) => {
                        failed_out.extend(scene.iter().cloned());
                        last_err = Some(e);
                        continue;
                    }
                };
                let mut scene_bands = treq.bands.clone();
                if pq.unscale {
                    apply_unscale_cogs(&mut scene_bands, &cogs, None);
                }
                let resample = resolve_resample(Some(engine), pq, Some(&cogs[0]), 3857);
                let raw = match render_scene_crs_bbox(
                    engine,
                    &cogs,
                    bbox_3857,
                    &cogzilla_proj::CrsModel::Epsg3857,
                    out_dim,
                    out_dim,
                    None,
                    &scene_bands,
                    resample,
                    OutputFormat::RawF32,
                    pq.nodata,
                    None,
                    None,
                    pq.return_mask,
                    pq.unscale,
                )
                .await
                {
                    Ok(b) => b,
                    Err(EngineError::NotFound(_)) => {
                        any_ok = true;
                        continue;
                    }
                    Err(EngineError::Io(e))
                        if e.is_fatal() =>
                    {
                        return Err(EngineError::Io(e));
                    }
                    Err(e) => {
                        failed_out.extend(scene.iter().cloned());
                        last_err = Some(e);
                        continue;
                    }
                };
                any_ok = true;
                if n_px == 0 || raw.len() % (n_px * 4) != 0 {
                    continue;
                }
                let nb = raw.len() / (n_px * 4);
                if nb == 0 {
                    continue;
                }
                let (acc_nb, acc) = acc_f32.get_or_insert_with(|| (nb, vec![f32::NAN; nb * n_px]));
                if *acc_nb != nb {
                    continue;
                }
                for i in 0..n_px {
                    if acc[i].is_nan() {
                        let mut all_valid = true;
                        for b in 0..nb {
                            let boff = (b * n_px + i) * 4;
                            let v = f32::from_le_bytes([
                                raw[boff],
                                raw[boff + 1],
                                raw[boff + 2],
                                raw[boff + 3],
                            ]);
                            if v.is_nan() {
                                all_valid = false;
                                break;
                            }
                        }
                        if all_valid {
                            for b in 0..nb {
                                let boff = (b * n_px + i) * 4;
                                acc[b * n_px + i] = f32::from_le_bytes([
                                    raw[boff],
                                    raw[boff + 1],
                                    raw[boff + 2],
                                    raw[boff + 3],
                                ]);
                            }
                            filled += 1;
                        }
                    }
                }
                if filled >= n_px {
                    break;
                }
            }
            if !any_ok
                && let Some(err) = last_err
            {
                return Err(err);
            }
            let default_nb = default_raw_band_count(&treq.bands, pq.pixel_selection);
            let (nb, acc) = acc_f32.unwrap_or_else(|| (default_nb, vec![f32::NAN; default_nb * n_px]));
            let mut out = bytes::BytesMut::with_capacity(acc.len() * 4);
            for v in acc {
                out.extend_from_slice(&v.to_le_bytes());
            }
            let raw = out.freeze();
            if matches!(treq.format, OutputFormat::Npy) {
                return Ok(cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(
                    raw,
                    nb,
                    out_dim,
                    out_dim,
                    pq.return_mask,
                ));
            }
            return Ok(raw);
        }
        let cf = pq.parse_color_formula()?;
        let mut comp = vec![0u8; n_px * 4];
        let mut filled = 0usize;
        let mut any_ok = false;
        let mut last_err: Option<EngineError> = None;

        for (scene_i, scene) in scenes.iter().enumerate() {
            if scene_i > 0 {
                tokio::task::consume_budget().await;
            }
            let cogs = match open_scene_cogs(engine, scene, pq.nodata).await {
                Ok(c) => c,
                Err(e) if e.is_fatal() => return Err(e),
                Err(e) => {
                    failed_out.extend(scene.iter().cloned());
                    last_err = Some(e);
                    continue;
                }
            };
            let mut scene_bands = treq.bands.clone();
            if pq.unscale {
                apply_unscale_cogs(&mut scene_bands, &cogs, None);
            }
            let scene_lut = resolve_custom_lut(pq, &cogs[0], &scene_bands)?;
            let resample = resolve_resample(Some(engine), pq, Some(&cogs[0]), 3857);
            let scene_rgba = match render_scene_crs_bbox(
                engine,
                &cogs,
                bbox_3857,
                &cogzilla_proj::CrsModel::Epsg3857,
                out_dim,
                out_dim,
                None,
                &scene_bands,
                resample,
                OutputFormat::RawRgba,
                pq.nodata,
                scene_lut.as_ref(),
                cf.as_ref(),
                true,
                pq.unscale,
            )
            .await
            {
                Ok(b) => b,
                Err(EngineError::NotFound(_)) => {
                    any_ok = true;
                    continue;
                }
                Err(EngineError::Io(e))
                    if e.is_fatal() =>
                {
                    return Err(EngineError::Io(e));
                }
                Err(e) => {
                    failed_out.extend(scene.iter().cloned());
                    last_err = Some(e);
                    continue;
                }
            };
            any_ok = true;
            if scene_rgba.len() != n_px * 4 {
                continue;
            }
            for i in 0..n_px {
                let o = i * 4;
                if comp[o + 3] == 0 && scene_rgba[o + 3] > 0 {
                    comp[o..o + 4].copy_from_slice(&scene_rgba[o..o + 4]);
                    filled += 1;
                }
            }
            if filled >= n_px {
                break;
            }
        }
        if !any_ok
            && let Some(err) = last_err
        {
            return Err(err);
        }
        return Ok(encode_rgba_output(
            out_dim as usize,
            out_dim as usize,
            &comp,
            treq.format,
            pq.return_mask,
        ));
    }

    if (pq.color_formula.is_some() || !pq.return_mask)
        && !matches!(treq.format, OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64)
    {
        let cf = pq.parse_color_formula()?;
        let orig_format = treq.format;
        treq.format = OutputFormat::RawRgba;
        let (raw, failed) = engine.tiler.render_mosaic_scenes_with_report(scenes, &treq).await?;
        failed_out.extend(failed);
        let dim = treq.tile_size as usize;
        let data = if let Some(cf) = cf {
            let mut buf = raw.to_vec();
            cf.apply_buffer_in_place(&mut buf, 4);
            encode_rgba_output(dim, dim, &buf, orig_format, pq.return_mask)
        } else {
            encode_rgba_output(dim, dim, &raw, orig_format, pq.return_mask)
        };
        Ok(data)
    } else {
        let (raw, failed) = engine.tiler.render_mosaic_scenes_with_report(scenes, &treq).await?;
        failed_out.extend(failed);
        Ok(raw)
    }
}

