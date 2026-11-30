use super::*;

/// Composite up to 64 intersecting MosaicJSON or catalog scenes for `/mosaicjson/{bbox,feature}`,
/// `/mosaic/{name}/{bbox,feature}`, and non-WebMercator tiles.
#[allow(clippy::too_many_arguments)]
pub(super) async fn render_mosaic_scenes_bbox_composite(
    engine: &TileEngine,
    scenes: &[Vec<String>],
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&PolygonMask>,
    pq: &ParsedQuery,
    fmt: OutputFormat,
    ct: &'static str,
    epsg: u16,
) -> Result<(Bytes, Vec<String>), EngineError> {
    if scenes.is_empty() {
        return Err(EngineError::NotFound("no mosaic scenes intersect requested bounds".into()));
    }
    let eff_pq = prepare_mosaic_pq(pq)?;
    let pq = &eff_pq;
    let out_w = out_w.clamp(1, 4096);
    let out_h = out_h.clamp(1, 4096);
    let scenes = &scenes[..scenes.len().min(64)];
    let method = pq.pixel_selection;
    let total_px = (out_w as usize).saturating_mul(out_h as usize);
    let mut eff_fmt: Option<OutputFormat> = None;
    let mut first_bands: Option<BandRequest> = None;
    let mut first_lut: Option<cogzilla_kernel::CustomColormap> = None;
    let mut acc_rgba: Option<Vec<u8>> = None;
    let mut fold: Option<Fold> = None;
    let mut taken = 0usize;
    let mut opaque_count = 0usize;
    let mut any_ok = false;
    let mut last_err: Option<EngineError> = None;
    let mut used_assets: Vec<String> = Vec::new();

    for (scene_i, scene) in scenes.iter().enumerate() {
        if scene_i > 0 {
            tokio::task::consume_budget().await;
        }
        let cogs = match open_scene_cogs(engine, scene, pq.nodata).await {
            Ok(c) => c,
            Err(e) if e.is_fatal() => return Err(e),
            Err(e) => {
                last_err = Some(e);
                continue;
            }
        };
        let (data_bands, sample_type) = scene_data_bands_and_dtype(&cogs);
        let mut bands =
            build_band_request_for_output(pq, data_bands, sample_type, fmt, ct)?;
        let scene_fmt = *eff_fmt.get_or_insert_with(|| {
            geotiff_render_format(fmt, ct, pq, Some(&cogs[0]), &bands, sample_type, false)
        });
        let is_f32_out = matches!(scene_fmt, OutputFormat::RawF32 | OutputFormat::Npy);
        if !is_f32_out {
            match bands {
                BandRequest::MultiBand { ref bands_1based }
                    if !(method.by_last_band() && matches!(bands_1based.len(), 2 | 4)) =>
                {
                    return Err(EngineError::BadRequest(
                        "multi-band bidx (2 or 4..=15 bands) is only supported for .tif, .npy, or .f32 output"
                            .into(),
                    ));
                }
                BandRequest::CustomExprMulti { ref progs }
                    if !(method.by_last_band() && matches!(progs.len(), 2 | 4)) =>
                {
                    return Err(EngineError::BadRequest(format!(
                        "unsupported expression count {} for visual image output (expected 1 or 3; use .tif, .npy, or .f32)",
                        progs.len()
                    )));
                }
                _ => {}
            }
        }
        if first_bands.is_none() {
            first_bands = Some(bands.clone());
        }
        if method.by_last_band()
            && pq.bidx.is_empty()
            && pq.expr_raw.is_none()
            && pq.algorithm.is_none()
            && data_bands >= 2
            && matches!(bands, BandRequest::Single { .. } | BandRequest::Rgb { .. })
        {
            bands = BandRequest::MultiBand {
                bands_1based: (1..=data_bands).collect(),
            };
        }
        if pq.unscale {
            apply_unscale_cogs(&mut bands, &cogs, None);
        }
        let custom_lut = if method.skips_custom_lut()
            && pq.custom_colormap_json.is_none()
        {
            None
        } else {
            resolve_custom_lut(pq, &cogs[0], &bands)?
        };
        if first_lut.is_none() && custom_lut.is_some() {
            first_lut = custom_lut.clone();
        }
        let cf = pq.parse_color_formula()?;
        let resample = resolve_resample(Some(engine), pq, Some(&cogs[0]), epsg);
        if scenes.len() == 1 && method == Selection::First {
            let d = render_scene_crs_bbox(
                engine,
                &cogs,
                bbox,
                dst_crs,
                out_w,
                out_h,
                poly_mask,
                &bands,
                resample,
                scene_fmt,
                pq.nodata,
                custom_lut.as_ref(),
                cf.as_ref(),
                pq.return_mask,
                pq.unscale,
            )
            .await?;
            return Ok((
                wrap_geotiff_fmt(
                    d,
                    ct,
                    scene_fmt,
                    out_w,
                    out_h,
                    bbox,
                    epsg,
                    pq.return_mask,
                    geotiff_stage_options(
                        pq,
                        scene_fmt,
                        ct,
                        matches!(array_asked(pq, None), Some(ArrayAsked::Typed(..))),
                    ),
                ),
                scene.clone(),
            ));
        }
        if is_f32_out || method != Selection::First {
            let raw = match render_scene_crs_bbox(
                engine,
                &cogs,
                bbox,
                dst_crs,
                out_w,
                out_h,
                poly_mask,
                &bands,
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
                Err(EngineError::NotFound(_)) => continue,
                Err(e) => return Err(e),
            };
            any_ok = true;
            if total_px == 0 || raw.len() % (total_px * 4) != 0 {
                continue;
            }
            let nb = raw.len() / (total_px * 4);
            if nb == 0 {
                continue;
            }
            let fold = match &mut fold {
                Some(f) => f,
                None => {
                    if method.by_last_band() && nb < 2 {
                        return Err(EngineError::BadRequest(
                            "pixel_selection by the last band needs at least two bands".into(),
                        ));
                    }
                    Fold::<f32>::check_working_limit(
                        method,
                        nb,
                        total_px,
                        MAX_MEDIAN_BUFFER_BYTES,
                        "width, height, or band count",
                    )?;
                    let integer = reads_whole_numbers(pq.unscale, &bands, sample_type);
                    let absent = pq.nodata.or(cogs[0].index.nodata).unwrap_or(0.0);
                    fold.insert(
                        Fold::new(method, nb, total_px, integer)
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
                total_px,
                MAX_MEDIAN_BUFFER_BYTES,
                "width, height, or band count",
            )?;
            fold.add_le_bytes(&raw);
            used_assets.extend(scene.iter().cloned());
            if fold.is_done() {
                break;
            }
            continue;
        }
        let raw = match render_scene_crs_bbox(
            engine,
            &cogs,
            bbox,
            dst_crs,
            out_w,
            out_h,
            poly_mask,
            &bands,
            resample,
            OutputFormat::RawRgba,
            pq.nodata,
            custom_lut.as_ref(),
            cf.as_ref(),
            true,
            pq.unscale,
        )
        .await
        {
            Ok(b) => b,
            Err(EngineError::NotFound(_)) => continue,
            Err(e) => return Err(e),
        };
        any_ok = true;
        used_assets.extend(scene.iter().cloned());
        if raw.len() != total_px * 4 {
            continue;
        }
        let acc = acc_rgba.get_or_insert_with(|| vec![0u8; total_px * 4]);
        for i in 0..total_px {
            let off = i * 4;
            if acc[off + 3] == 0 && raw[off + 3] > 0 {
                acc[off..off + 4].copy_from_slice(&raw[off..off + 4]);
                if raw[off + 3] == 255 {
                    opaque_count += 1;
                }
            }
        }
        if opaque_count >= total_px {
            break;
        }
    }
    if !any_ok {
        return Err(last_err.unwrap_or_else(|| {
            EngineError::NotFound("no readable mosaic scenes intersect requested bounds".into())
        }));
    }
    let final_fmt = eff_fmt.unwrap_or(fmt);
    if matches!(final_fmt, OutputFormat::RawF32 | OutputFormat::Npy) || method != Selection::First {
        let gpu_selected = fold
            .as_ref()
            .and_then(|f| f.try_gpu_composite(&engine.tiler, out_w, out_h));
        let (out_nb, mut combined): (usize, Vec<f32>) = match gpu_selected.or_else(|| fold.and_then(Fold::finish)) {
            Some(Selected { bands, values }) => (bands, values),
            None => {
                let nb = first_bands
                    .as_ref()
                    .map(|b| default_raw_band_count(b, method))
                    .unwrap_or(1);
                (nb, vec![f32::NAN; nb * total_px])
            }
        };
        if method == Selection::Count
            && let Some(mask) = poly_mask
        {
            let kept = mask.rasterize_all_touched(out_w as usize, out_h as usize, bbox, dst_crs);
            for (v, &inside) in combined.iter_mut().zip(&kept) {
                if !inside {
                    *v = f32::NAN;
                }
            }
        }
        if matches!(final_fmt, OutputFormat::RawF32 | OutputFormat::Npy) {
            let mut raw_buf = bytes::BytesMut::with_capacity(combined.len() * 4);
            for v in combined {
                raw_buf.extend_from_slice(&v.to_le_bytes());
            }
            let raw = raw_buf.freeze();
            if matches!(final_fmt, OutputFormat::Npy) && ct != GEOTIFF_CONTENT_TYPE {
                return Ok((
                    cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(
                        raw,
                        out_nb,
                        out_h,
                        out_w,
                        pq.return_mask,
                    ),
                    used_assets,
                ));
            }
            return Ok((
                wrap_geotiff_fmt(
                    raw,
                    ct,
                    final_fmt,
                    out_w,
                    out_h,
                    bbox,
                    epsg,
                    pq.return_mask,
                    geotiff_stage_options(
                        pq,
                        final_fmt,
                        ct,
                        matches!(array_asked(pq, None), Some(ArrayAsked::Typed(..))),
                    ),
                ),
                used_assets,
            ));
        }
        let fallback_bands = BandRequest::Single {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: pq.colormap,
        };
        let paint_bands = first_bands.as_ref().unwrap_or(&fallback_bands);
        let rgba = paint_selected(
            Selected {
                bands: out_nb,
                values: combined,
            },
            total_px,
            paint_bands,
            pq,
            first_lut.as_ref(),
        )?;
        let data = encode_rgba_output(out_w as usize, out_h as usize, &rgba, final_fmt, pq.return_mask);
        return Ok((
            wrap_geotiff_fmt(
                data,
                ct,
                final_fmt,
                out_w,
                out_h,
                bbox,
                epsg,
                pq.return_mask,
                pq.geotiff_write_options(),
            ),
            used_assets,
        ));
    }
    let acc = acc_rgba.unwrap_or_else(|| vec![0u8; total_px * 4]);
    let data = if let Some(gpu) = engine.accelerated() {
        gpu.encode_rgba_output(out_w as usize, out_h as usize, &acc, final_fmt, pq.return_mask)
    } else {
        encode_rgba_output(out_w as usize, out_h as usize, &acc, final_fmt, pq.return_mask)
    };
    Ok((
        wrap_geotiff_fmt(
            data,
            ct,
            final_fmt,
            out_w,
            out_h,
            bbox,
            epsg,
            pq.return_mask,
            pq.geotiff_write_options(),
        ),
        used_assets,
    ))
}

/// Compute statistics over a mosaicked set of assets folded through `cogzilla_catalog::pixel_selection::Fold`
/// (honouring all 9 `pixel_selection` methods, `bidx`, `unscale`, `nodata`, `width`/`height`,
/// `max_size`, and optional `poly_mask`), returning `(stats_json, used_assets)`.
pub(super) async fn compute_mosaic_scenes_statistics_with_fold(
    engine: &TileEngine,
    scenes: &[Vec<String>],
    wgs_bbox: [f64; 4],
    poly_mask: Option<&PolygonMask>,
    pq: &ParsedQuery,
    stats_opts: &crate::stats::StatsOptions,
) -> Result<(serde_json::Value, Vec<String>), EngineError> {
    if scenes.is_empty() {
        return Err(EngineError::NotFound(
            "no mosaic scenes intersect requested geometry".into(),
        ));
    }
    let eff_pq = prepare_mosaic_pq(pq)?;
    let orig_expr_raw = pq.expr_raw.as_deref();
    let pq = &eff_pq;
    let scenes = &scenes[..scenes.len().min(64)];
    let method = pq.pixel_selection;
    let dst_crs = cogzilla_proj::CrsModel::Geographic;
    let resample = pq.resample;

    // Exact analytical native-grid path for POST statistics when no explicit width/height or
    // band math expression was requested and each scene is a single COG sharing one grid.
    if let Some(mask) = poly_mask
        && pq.width.is_none()
        && pq.height.is_none()
        && pq.expr_raw.is_none()
        && scenes.iter().all(|s| s.len() == 1)
    {
        let mut opened: Vec<(String, Arc<cogzilla_io::OpenedCog>)> =
            Vec::with_capacity(scenes.len());
        let mut open_err: Option<EngineError> = None;
        for scene in scenes {
            let u = &scene[0];
            match engine.store.open_uri(u).await.map(|c| engine.store.with_nodata(&c, pq.nodata)) {
                Ok(c) => opened.push((u.clone(), c)),
                Err(e) if e.is_fatal() => {
                    return Err(EngineError::Io(e));
                }
                Err(e) => open_err = Some(crate::engine::asset_fetch_error(u, e)),
            }
        }
        if opened.is_empty() {
            return Err(open_err.unwrap_or_else(|| {
                EngineError::NotFound("no readable mosaic scenes intersect requested bounds".into())
            }));
        }
        let mut exact_opts = stats_opts.clone();
        if exact_opts.hist_dtype.is_none() {
            let band_dtype = cogzilla_zonal::histogram::HistDtype::for_sample_type(
                opened[0].1.index.full_res().sample_type,
                pq.unscale,
            );
            exact_opts.hist_dtype = Some(if method == Selection::Count {
                cogzilla_zonal::histogram::HistDtype::Float64
            } else {
                band_dtype
            });
        }
        if let Some(exact) = cogzilla_tiler::zonal_ext::compute_native_exact_mosaic_fold_stats(&engine.tiler,
            &opened,
            mask,
            pq.max_size,
            pq.unscale,
            pq.nodata,
            method,
            pq.quality_expr.as_deref(),
            MAX_MEDIAN_BUFFER_BYTES,
            &exact_opts,
        )
        .await?
        {
            return Ok(exact);
        }
    }

    let mut eff_bbox = wgs_bbox;
    let mut out_dims: Option<(u32, u32)> = None;
    let mut first_sample_type: Option<cogzilla_raster::SampleType> = None;
    let mut selected_bidx: Vec<u16> = Vec::new();
    let mut band_descs: Vec<String> = Vec::new();
    let mut expr_bands_tmpl: Option<BandRequest> = None;
    let mut fold: Option<Fold> = None;
    let mut taken = 0usize;
    let mut any_ok = false;
    let mut last_err: Option<EngineError> = None;
    let mut used_assets: Vec<String> = Vec::new();

    for (scene_i, scene) in scenes.iter().enumerate() {
        if scene_i > 0 {
            tokio::task::consume_budget().await;
        }
        let cogs = match open_scene_cogs(engine, scene, pq.nodata).await {
            Ok(c) => c,
            Err(e) if e.is_fatal() => return Err(e),
            Err(e) => {
                last_err = Some(e);
                continue;
            }
        };
        let full = cogs[0].index.full_res();
        let (data_bands, sample_type) = scene_data_bands_and_dtype(&cogs);
        first_sample_type.get_or_insert(sample_type);
        let (out_w, out_h) = match out_dims {
            Some(d) => d,
            None => {
                // Expand degenerate Point / axis-aligned LineString bboxes by one native
                // pixel along the zero-extent axis so render_crs_bbox can sample them.
                if eff_bbox[2] <= eff_bbox[0] || eff_bbox[3] <= eff_bbox[1] {
                    let (px_dx, px_dy) = if matches!(
                        engine.get_or_build_crs(&cogs[0]),
                        Ok(cogzilla_proj::CrsModel::Geographic)
                    ) && full.pixel_to_crs.a.abs() > 1e-12
                        && full.pixel_to_crs.e.abs() > 1e-12
                    {
                        (full.pixel_to_crs.a.abs(), full.pixel_to_crs.e.abs())
                    } else if let Ok(crs) = engine.get_or_build_crs(&cogs[0]) {
                        let b = crs.wgs84_bounds(&full.pixel_to_crs, full.gcp_poly.as_deref(), full.width, full.height);
                        (
                            ((b[2] - b[0]).abs() / full.width.max(1) as f64).max(1e-6),
                            ((b[3] - b[1]).abs() / full.height.max(1) as f64).max(1e-6),
                        )
                    } else {
                        (1e-5, 1e-5)
                    };
                    if eff_bbox[2] <= eff_bbox[0] {
                        eff_bbox[0] -= 0.5 * px_dx;
                        eff_bbox[2] += 0.5 * px_dx;
                    }
                    if eff_bbox[3] <= eff_bbox[1] {
                        eff_bbox[1] -= 0.5 * px_dy;
                        eff_bbox[3] += 0.5 * px_dy;
                    }
                }
                let cap = if pq.max_size == 0 {
                    4096
                } else {
                    pq.max_size.clamp(1, 4096)
                };
                let (w, h) = if matches!(
                    engine.get_or_build_crs(&cogs[0]),
                    Ok(cogzilla_proj::CrsModel::Geographic)
                ) && full.pixel_to_crs.b.abs() < 1e-12
                    && full.pixel_to_crs.d.abs() < 1e-12
                    && full.pixel_to_crs.a.abs() > 1e-12
                    && full.pixel_to_crs.e.abs() > 1e-12
                {
                    let nat_w_f = (eff_bbox[2] - eff_bbox[0]).abs() / full.pixel_to_crs.a.abs();
                    let nat_h_f = (eff_bbox[3] - eff_bbox[1]).abs() / full.pixel_to_crs.e.abs();
                    if pq.width.is_some() || pq.height.is_some() {
                        resolve_query_dims_f64(nat_w_f, nat_h_f, pq.width, pq.height)
                    } else {
                        let nat_w = nat_w_f.round().max(1.0) as u32;
                        let nat_h = nat_h_f.round().max(1.0) as u32;
                        if nat_w.max(nat_h) <= cap {
                            (nat_w, nat_h)
                        } else if nat_w >= nat_h {
                            let h = ((nat_h as f64 / nat_w as f64) * cap as f64)
                                .ceil()
                                .clamp(1.0, cap as f64) as u32;
                            (cap, h)
                        } else {
                            let w = ((nat_w as f64 / nat_h as f64) * cap as f64)
                                .ceil()
                                .clamp(1.0, cap as f64) as u32;
                            (w, cap)
                        }
                    }
                } else {
                    resolve_bbox_query_dims(engine, &cogs[0], &cogzilla_proj::CrsModel::Geographic, eff_bbox, eff_bbox, cap, pq.width, pq.height)
                };
                let dims = (w.clamp(1, 4096), h.clamp(1, 4096));
                out_dims = Some(dims);
                if pq.expr_raw.is_some() {
                    let req = build_band_request_for_output(
                        pq,
                        data_bands,
                        sample_type,
                        OutputFormat::RawF32,
                        "application/octet-stream",
                    )?;
                    let out_count = req.output_bands();
                    selected_bidx = (1..=out_count as u16).collect();
                    let raw_parts: Vec<String> = orig_expr_raw
                        .map(|r| expression_parts(r).map(str::to_string).collect())
                        .unwrap_or_default();
                    band_descs = (0..out_count)
                        .map(|i| raw_parts.get(i).cloned().unwrap_or_else(|| format!("b{}", i + 1)))
                        .collect();
                    expr_bands_tmpl = Some(req);
                } else {
                    selected_bidx = if pq.bidx.is_empty() {
                        (1..=data_bands.max(1)).collect()
                    } else {
                        for &b in &pq.bidx {
                            if b == 0 || b > data_bands {
                                return Err(EngineError::BadRequest(format!(
                                    "band index b{b} out of range (dataset has {data_bands} bands)"
                                )));
                            }
                        }
                        pq.bidx.clone()
                    };
                    band_descs = if cogs.len() > 1 {
                        selected_bidx
                            .iter()
                            .map(|&b| {
                                pq.assets
                                    .get((b - 1) as usize)
                                    .cloned()
                                    .unwrap_or_else(|| format!("b{b}"))
                            })
                            .collect()
                    } else {
                        selected_bidx
                            .iter()
                            .map(|&b| {
                                cogs[0]
                                    .index
                                    .band_descriptions
                                    .get((b - 1) as usize)
                                    .filter(|s| !s.is_empty())
                                    .cloned()
                                    .unwrap_or_else(|| format!("b{b}"))
                            })
                            .collect()
                    };
                }
                dims
            }
        };
        let total_px = (out_w as usize).saturating_mul(out_h as usize);
        let bands = expr_bands_tmpl.clone().unwrap_or_else(|| BandRequest::MultiBand {
            bands_1based: selected_bidx.clone(),
        });
        let raw = match render_scene_crs_bbox(
            engine,
            &cogs,
            eff_bbox,
            &dst_crs,
            out_w,
            out_h,
            None,
            &bands,
            resample,
            OutputFormat::RawF32,
            pq.nodata,
            None,
            None,
            true,
            pq.unscale,
        )
        .await
        {
            Ok(b) => b,
            Err(EngineError::NotFound(_)) => continue,
            Err(e) => return Err(e),
        };
        any_ok = true;
        if total_px == 0 || raw.len() % (total_px * 4) != 0 {
            continue;
        }
        let nb = raw.len() / (total_px * 4);
        if nb == 0 {
            continue;
        }
        let fold = match &mut fold {
            Some(f) => f,
            None => {
                if method.by_last_band() && nb < 2 {
                    return Err(EngineError::BadRequest(
                        "pixel_selection by the last band needs at least two bands".into(),
                    ));
                }
                Fold::<f32>::check_working_limit(
                    method,
                    nb,
                    total_px,
                    MAX_MEDIAN_BUFFER_BYTES,
                    "max_size, width, height, or band count",
                )?;
                let integer = reads_whole_numbers(pq.unscale, &bands, sample_type);
                let absent = pq.nodata.or(cogs[0].index.nodata).unwrap_or(0.0);
                fold.insert(
                    Fold::new(method, nb, total_px, integer)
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
            total_px,
            MAX_MEDIAN_BUFFER_BYTES,
            "max_size, width, height, or band count",
        )?;
        fold.add_le_bytes(&raw);
        used_assets.extend(scene.iter().cloned());
        if fold.is_done() {
            break;
        }
    }

    if !any_ok {
        return Err(last_err.unwrap_or_else(|| {
            EngineError::NotFound("no readable mosaic scenes intersect requested bounds".into())
        }));
    }

    let (out_w, out_h) = out_dims.unwrap_or((1, 1));
    let total_px = (out_w as usize).saturating_mul(out_h as usize);
    let (out_nb, combined): (usize, Vec<f32>) = match fold.and_then(Fold::finish) {
        Some(Selected { bands, values }) => (bands, values),
        None => {
            let nb = if method == Selection::Count {
                1
            } else if method.by_last_band() {
                selected_bidx.len().saturating_sub(1).max(1)
            } else {
                selected_bidx.len().max(1)
            };
            (nb, vec![f32::NAN; nb * total_px])
        }
    };
    let mut eff_opts = stats_opts.clone();
    if eff_opts.hist_dtype.is_none()
        && let Some(st) = first_sample_type
    {
        let band_dtype = cogzilla_zonal::histogram::HistDtype::for_sample_type(st, pq.unscale);
        eff_opts.hist_dtype = Some(if method == Selection::Count {
            cogzilla_zonal::histogram::HistDtype::Float64
        } else if let Some(expr) = pq.expr_raw.as_deref() {
            cogzilla_zonal::histogram::HistDtype::for_expression(expr, band_dtype)
        } else {
            band_dtype
        });
    }
    if let Some(mask) = poly_mask {
        let mut keys_descs: Vec<(String, String)> = Vec::with_capacity(out_nb);
        for bi in 0..out_nb {
            let key = if method == Selection::Count {
                "b1".to_string()
            } else {
                let b_num = selected_bidx.get(bi).copied().unwrap_or((bi + 1) as u16);
                format!("b{b_num}")
            };
            let desc = if method == Selection::Count {
                "count".to_string()
            } else {
                band_descs.get(bi).cloned().unwrap_or_else(|| key.clone())
            };
            keys_descs.push((key, desc));
        }
        let plane_refs: Vec<(&str, &str, &[f32])> = keys_descs
            .iter()
            .enumerate()
            .map(|(bi, (k, d))| {
                (
                    k.as_str(),
                    d.as_str(),
                    &combined[bi * total_px..(bi + 1) * total_px],
                )
            })
            .collect();
        let json = cogzilla_zonal::compute_exact_grid_polygon_stats(
            &plane_refs,
            eff_bbox,
            out_w as usize,
            out_h as usize,
            mask,
            &eff_opts,
        );
        return Ok((json, used_assets));
    }

    let mut out = serde_json::Map::new();
    for bi in 0..out_nb {
        let plane = &combined[bi * total_px..(bi + 1) * total_px];
        let key = if method == Selection::Count {
            "b1".to_string()
        } else {
            let b_num = selected_bidx.get(bi).copied().unwrap_or((bi + 1) as u16);
            format!("b{b_num}")
        };
        let desc = if method == Selection::Count {
            "count".to_string()
        } else {
            band_descs.get(bi).cloned().unwrap_or_else(|| key.clone())
        };
        out.insert(key, compute_f32_band_stats(plane, &desc, &eff_opts));
    }
    Ok((serde_json::Value::Object(out), used_assets))
}

