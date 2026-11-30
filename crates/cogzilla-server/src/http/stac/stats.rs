//! `/stac/asset_statistics`, `GET /stac/statistics`, and `POST /stac/statistics` handlers.

use super::*;

pub(super) fn check_stats_algorithm(
    alg: Option<&str>,
    include_pansharpen: bool,
) -> Result<(bool, bool), EngineError> {
    let dem_def = alg.and_then(cogzilla_tiler::algorithms::lookup_algorithm);
    if let Some(def) = dem_def
        && def.is_visual_only()
    {
        return Err(EngineError::BadRequest(format!(
            "algorithm '{}' produces visual colorized RGB and is not supported on /statistics",
            def.name
        )));
    }
    let is_dem_alg = dem_def.is_some_and(|d| {
        d.kind == cogzilla_tiler::algorithms::AlgorithmKind::Dem
            || matches!(
                d.id,
                cogzilla_tiler::algorithms::AlgorithmId::LuptonRgb
                    | cogzilla_tiler::algorithms::AlgorithmId::Pansharpen
            )
    });
    let is_spatial_alg = dem_def.is_some_and(|d| {
        matches!(
            d.kind,
            cogzilla_tiler::algorithms::AlgorithmKind::Dem
                | cogzilla_tiler::algorithms::AlgorithmKind::Windowed
        ) || d.id == cogzilla_tiler::algorithms::AlgorithmId::LuptonRgb
            || (include_pansharpen && d.id == cogzilla_tiler::algorithms::AlgorithmId::Pansharpen)
    });
    Ok((is_dem_alg, is_spatial_alg))
}

pub(super) fn raw_f32_planes_to_stats_map(
    engine: &TileEngine,
    raw: &Bytes,
    n_px: usize,
    alg_name: &str,
    stats_opts: &StatsOptions,
) -> serde_json::Value {
    let nb = if n_px > 0 && raw.len() >= n_px * 4 {
        (raw.len() / (n_px * 4)).clamp(1, 16)
    } else {
        1
    };
    let mut map = serde_json::Map::new();
    for b in 0..nb {
        let start = b * n_px * 4;
        let end = (start + n_px * 4).min(raw.len());
        let plane: Vec<f32> = raw[start..end]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let desc = if nb == 1 {
            alg_name.to_string()
        } else {
            format!("{alg_name}_b{}", b + 1)
        };
        map.insert(
            format!("b{}", b + 1),
            compute_f32_band_stats_with_engine(engine, &plane, &desc, stats_opts),
        );
    }
    serde_json::Value::Object(map)
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn fanout_per_asset_stats(
    engine: &Arc<TileEngine>,
    assets: Vec<StacRasterAsset>,
    entry_opts: &[(Option<String>, Option<Vec<u16>>)],
    stats_opts: &StatsOptions,
    max_size: u32,
    mask: Option<Arc<PolygonMask>>,
    area_weighted: bool,
    unscale: bool,
    nodata: Option<f32>,
    ortho: Option<&cogzilla_tiler::ortho::OrthoOptions>,
    reject_spatial_own_expr: bool,
) -> Result<Vec<Option<(usize, serde_json::Value)>>, EngineError> {
    let n = assets.len();
    let mut set = tokio::task::JoinSet::new();
    for (idx, asset) in assets.into_iter().enumerate() {
        let eng = Arc::clone(engine);
        let mask_c = mask.clone();
        let ortho_i = ortho.cloned();
        let mut opts_c = stats_opts.clone();
        if let Some(expr_str) = entry_opts[idx].0.as_deref() {
            let prog = ExprProgram::compile(expr_str).map_err(EngineError::BadRequest)?;
            if reject_spatial_own_expr && prog.halo_pixels() > 0 {
                return Err(EngineError::BadRequest(format!(
                    "spatial operator '{}' requires a 2D raster neighborhood and is not supported on statistics routes",
                    prog.first_spatial_op_name().unwrap_or("focal")
                )));
            }
            opts_c.expressions = Some(vec![(expr_str.to_string(), prog)]);
        } else if let Some(sel) = entry_opts[idx].1.as_deref() {
            opts_c.bidx = Some(sel.to_vec());
        }
        set.spawn(async move {
            let (nb, st) = match asset {
                StacRasterAsset::Cog(cog) => {
                    let nb = cog.index.full_res().samples_per_pixel as usize;
                    let st = if let Some(ref o) = ortho_i {
                        compute_statistics_with_options_and_ortho(
                            &eng,
                            &cog,
                            max_size,
                            mask_c.as_deref(),
                            unscale,
                            nodata,
                            &opts_c,
                            o,
                        )
                        .await?
                    } else {
                        compute_statistics_with_options(
                            &eng,
                            &cog,
                            max_size,
                            mask_c.as_deref(),
                            unscale,
                            nodata,
                            &opts_c,
                        )
                        .await?
                    };
                    (nb, st)
                }
                StacRasterAsset::Zarr(zarr) => {
                    let st = if let Some(ref m) = mask_c {
                        zarr::compute_zarr_polygon_stats(
                            &eng,
                            &zarr,
                            m,
                            area_weighted,
                            unscale,
                            nodata,
                            &opts_c,
                        )
                        .await?
                    } else {
                        crate::http::zarr::compute_zarr_asset_stats(
                            &eng, &zarr, max_size, unscale, nodata, &opts_c,
                        )
                        .await?
                    };
                    (1usize, st)
                }
            };
            Ok::<_, EngineError>((idx, nb, st))
        });
    }
    let mut ordered: Vec<Option<(usize, serde_json::Value)>> = vec![None; n];
    while let Some(res) = set.join_next().await {
        let (idx, nb, st) = res.map_err(|e| EngineError::BadRequest(format!("join error: {e}")))??;
        ordered[idx] = Some((nb, st));
    }
    Ok(ordered)
}

pub(super) fn merge_per_asset_stats(
    names: &[String],
    ordered: Vec<Option<(usize, serde_json::Value)>>,
    entry_opts: &[(Option<String>, Option<Vec<u16>>)],
    asset_as_band: bool,
    fallback_bidx: &[u16],
) -> serde_json::Value {
    let mut map = serde_json::Map::new();
    let mut band_idx = 1usize;
    for ((name, slot), (own, sel)) in names.iter().zip(ordered).zip(entry_opts) {
        let Some((nb, st)) = slot else { continue };
        let Some(obj) = st.as_object() else { continue };
        let bands_iter: Vec<usize> = if own.is_some() {
            vec![1]
        } else {
            match sel.as_deref() {
                Some(sel) => sel.iter().map(|&b| b as usize).collect(),
                None if asset_as_band => vec![1],
                None if !fallback_bidx.is_empty() => fallback_bidx.iter().map(|&b| b as usize).collect(),
                None => (1..=nb).collect(),
            }
        };
        for i in bands_iter {
            if let Some(v) = obj.get(&format!("b{i}")) {
                let mut band_val = v.clone();
                if let Some(bobj) = band_val.as_object_mut() {
                    let desc = if asset_as_band {
                        name.clone()
                    } else {
                        format!("{name}_b{i}")
                    };
                    bobj.insert("description".to_string(), serde_json::json!(desc));
                }
                map.insert(format!("b{band_idx}"), band_val);
                band_idx += 1;
            }
        }
    }
    serde_json::Value::Object(map)
}

pub(super) async fn handle_asset_statistics(
    engine: &Arc<TileEngine>,
    stac_source: &StacSource,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), EngineError> {
    let raw = resolve_stac_epochs_raw(engine, stac_source, pq, None, pq.nodata, true).await?;
    let names = raw.names;
    let assets = raw.resolved.as_polymorphic();
    let stats_opts = build_stats_options(pq, false)?;
    let entry_opts: Vec<(Option<String>, Option<Vec<u16>>)> = if let Some(ref plan) = raw.plan {
        plan.selections
            .iter()
            .map(|s| (s.own_expr.clone(), s.explicit_bidx.clone()))
            .collect()
    } else {
        stac_entry_options(pq, &names)
    };
    let ordered = fanout_per_asset_stats(
        engine,
        assets,
        &entry_opts,
        &stats_opts,
        pq.max_size,
        None,
        false,
        pq.unscale,
        pq.nodata,
        None,
        true,
    )
    .await?;
    let mut map = serde_json::Map::new();
    for ((name, slot), (_, sel_opt)) in names.into_iter().zip(ordered).zip(&entry_opts) {
        if let Some((_, mut st)) = slot {
            let sel_bands = sel_opt.as_deref().or_else(|| stac_asset_selected_bands(pq, &name));
            if let Some(sel) = sel_bands
                && let Some(obj) = st.as_object()
            {
                let mut filtered = serde_json::Map::new();
                for &b in sel {
                    let k = format!("b{b}");
                    if let Some(v) = obj.get(&k) {
                        filtered.insert(k, v.clone());
                    }
                }
                st = serde_json::Value::Object(filtered);
            }
            map.insert(name, st);
        }
    }
    Ok((
        Bytes::from(serde_json::Value::Object(map).to_string()),
        "application/json",
    ))
}

pub(super) async fn handle_get_statistics(
    engine: &Arc<TileEngine>,
    stac_source: StacSource,
    stac_prefix: &str,
    pq: ParsedQuery,
) -> Result<(Bytes, &'static str), EngineError> {
    if matches!(&stac_source, StacSource::Urls(urls) if urls.len() > 1) {
        return handle_get_statistics_multi_epoch(engine, &stac_source, stac_prefix, pq).await;
    }

    let item = stac_source.load(engine).await?;
    let (names, resolved, rewritten_expr) =
        resolve_stac_poly(engine, &item, &pq, pq.expr_raw.as_deref(), pq.nodata, true).await?;
    let all_cog = matches!(resolved, ResolvedAssets::AllCog(_));
    let assets = resolved.as_polymorphic();
    let rewritten_expr = if stac_prefix != "stac" {
        pq.expr_raw.clone()
    } else {
        rewritten_expr
    };
    #[cfg(feature = "pgstac")]
    if stac_prefix != "stac"
        && let Some(expression) = pq.expr_raw.as_deref()
    {
        pgstac::check_item_band_math_names(expression)?;
    }

    let (is_dem_alg, is_spatial_alg) = check_stats_algorithm(pq.algorithm.as_deref(), true)?;
    let run_spatial = if all_cog { is_spatial_alg } else { is_dem_alg };
    if run_spatial {
        let mut pq_dem = pq.clone();
        let (assets, dem_slots) = if !all_cog
            || (is_dem_alg && (pq.expr_raw.is_some() || !pq.asset_exprs.is_empty()))
        {
            expand_stac_asset_bidx(
                &mut pq_dem,
                &names,
                assets,
                rewritten_expr.clone(),
                stac_prefix == "stac",
            )?
        } else {
            if let Some(ref rw) = rewritten_expr {
                pq_dem.expr_raw = Some(rw.clone());
            }
            (assets, None)
        };
        let db = if assets.len() > 1 {
            assets.len() as u16
        } else {
            assets[0].band_count()
        };
        let st = widest_sample_type(&assets);
        let mut bands = build_band_request(&pq_dem, db, st)?;
        if pq_dem.unscale {
            apply_unscale_cogs(&mut bands, &assets, dem_slots.as_deref());
        }
        let grid_asset = target_grid_asset(&assets, &bands);
        let (_, full_w, full_h, bbox, _, _, _) = asset_crs_and_bounds(engine, grid_asset)?;
        let scale = (pq_dem.max_size as f64) / (full_w.max(full_h) as f64);
        let def_w = ((full_w as f64 * scale.min(1.0)).ceil() as u32).max(1);
        let def_h = ((full_h as f64 * scale.min(1.0)).ceil() as u32).max(1);
        let (out_w, out_h) = resolve_query_dims(def_w, def_h, pq_dem.width, pq_dem.height);
        let stats_opts = build_stats_options(&pq_dem, false)?;
        let alg_name = pq_dem.algorithm.as_deref().unwrap_or("algorithm");
        if all_cog
            && dem_slots.is_none()
            && bands.output_bands() == 1
            && matches!(
                bands,
                BandRequest::Single { .. }
                    | BandRequest::Dem { .. }
                    | BandRequest::CustomExpr { .. }
                    | BandRequest::Spectral { .. }
                    | BandRequest::Speckle { .. }
            )
        {
            let cogs: Vec<Arc<cogzilla_io::OpenedCog>> =
                assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
            let stat = render_native_preview_stats(
                engine,
                &cogs,
                bbox,
                out_w,
                out_h,
                &bands,
                pq_dem.resample,
                pq_dem.nodata,
                pq_dem.unscale,
                alg_name,
                &stats_opts,
            )
            .await?;
            return Ok((
                Bytes::from(serde_json::json!({ "b1": stat }).to_string()),
                "application/json",
            ));
        }
        let raw = if all_cog {
            let cogs: Vec<Arc<cogzilla_io::OpenedCog>> =
                assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
            render_stac_bbox_opt(
                engine,
                &cogs,
                dem_slots.as_deref(),
                bbox,
                &cogzilla_proj::CrsModel::Geographic,
                true,
                out_w,
                out_h,
                None,
                &bands,
                pq_dem.resample,
                OutputFormat::RawF32,
                pq_dem.nodata,
                None,
                None,
                true,
                pq_dem.unscale,
            )
            .await?
        } else {
            render_stac_raster_bbox_opt(
                engine,
                &assets,
                dem_slots.as_deref(),
                bbox,
                &cogzilla_proj::CrsModel::Geographic,
                true,
                out_w,
                out_h,
                None,
                &bands,
                pq_dem.resample,
                OutputFormat::RawF32,
                pq_dem.nodata,
                None,
                None,
                true,
                pq_dem.unscale,
            )
            .await?
        };
        let val = raw_f32_planes_to_stats_map(
            engine,
            &raw,
            (out_w as usize) * (out_h as usize),
            alg_name,
            &stats_opts,
        );
        return Ok((Bytes::from(val.to_string()), "application/json"));
    }

    let (assets, slot_bands, math) =
        stac_stats_band_math(&pq, &names, assets, rewritten_expr, stac_prefix == "stac")?;
    let (mut expr_progs, expr_hist) = match math {
        Some((compiled, hist)) => (Some(compiled), hist),
        None => (None, None),
    };
    if expr_progs.is_none() && pq.algorithm.is_some() {
        let db = if assets.len() > 1 {
            assets.len() as u16
        } else {
            assets[0].band_count()
        };
        expr_progs =
            build_stats_options_with_bands(&pq, true, db, Some(reads_type(&assets)))?.expressions;
    }
    if let Some(compiled) = expr_progs {
        let (_, w, h, bbox, _, _, _) = asset_crs_and_bounds(engine, &assets[0])?;
        let scale = (pq.max_size as f64) / (w.max(h) as f64);
        let def_w = ((w as f64 * scale.min(1.0)).ceil() as u32).max(1);
        let def_h = ((h as f64 * scale.min(1.0)).ceil() as u32).max(1);
        let (out_w, out_h) = resolve_query_dims(def_w, def_h, pq.width, pq.height);
        let mut stats_opts = build_stats_options(&pq, false)?;
        if expr_hist.is_some() {
            stats_opts.hist_dtype = expr_hist;
        }
        let cogs_fast: Option<Vec<Arc<cogzilla_io::OpenedCog>>> = (all_cog && slot_bands.is_none())
            .then(|| assets.iter().filter_map(|a| a.as_cog().cloned()).collect());
        let mut map = serde_json::Map::new();
        for (idx, (desc, prog)) in compiled.into_iter().enumerate() {
            let mut bands = BandRequest::CustomExpr {
                prog,
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
            };
            if pq.unscale {
                apply_unscale_cogs(&mut bands, &assets, slot_bands.as_deref());
            }
            let stat = if let Some(ref cogs) = cogs_fast {
                render_native_preview_stats(
                    engine,
                    cogs,
                    bbox,
                    out_w,
                    out_h,
                    &bands,
                    pq.resample,
                    pq.nodata,
                    pq.unscale,
                    &desc,
                    &stats_opts,
                )
                .await?
            } else {
                let raw = render_stac_raster_bbox_opt(
                    engine,
                    &assets,
                    slot_bands.as_deref(),
                    bbox,
                    &cogzilla_proj::CrsModel::Geographic,
                    true,
                    out_w,
                    out_h,
                    None,
                    &bands,
                    pq.resample,
                    OutputFormat::RawF32,
                    pq.nodata,
                    None,
                    None,
                    true,
                    pq.unscale,
                )
                .await?;
                let n_px = (out_w as usize) * (out_h as usize);
                let pixels: Vec<f32> = raw
                    .chunks_exact(4)
                    .take(n_px)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                compute_f32_band_stats_with_engine(engine, &pixels, &desc, &stats_opts)
            };
            map.insert(format!("b{}", idx + 1), stat);
        }
        return Ok((
            Bytes::from(serde_json::Value::Object(map).to_string()),
            "application/json",
        ));
    }

    let stats_opts = build_stats_options(&pq, false)?;
    let entry_opts = stac_entry_options(&pq, &names);
    let ordered = fanout_per_asset_stats(
        engine,
        assets,
        &entry_opts,
        &stats_opts,
        pq.max_size,
        None,
        false,
        pq.unscale,
        pq.nodata,
        None,
        all_cog,
    )
    .await?;
    let merged = merge_per_asset_stats(&names, ordered, &entry_opts, pq.asset_as_band, &pq.bidx);
    Ok((Bytes::from(merged.to_string()), "application/json"))
}

async fn handle_get_statistics_multi_epoch(
    engine: &Arc<TileEngine>,
    stac_source: &StacSource,
    stac_prefix: &str,
    mut pq_stac: ParsedQuery,
) -> Result<(Bytes, &'static str), EngineError> {
    let (_, is_spatial_alg) = check_stats_algorithm(pq_stac.algorithm.as_deref(), true)?;
    if pq_stac.expr_raw.is_none() && pq_stac.algorithm.is_none() && pq_stac.asset_exprs.is_empty() {
        let raw =
            resolve_stac_epochs_raw(engine, stac_source, &pq_stac, None, pq_stac.nodata, true).await?;
        let plan = raw.plan.expect("multi-epoch plan present");
        let entry_opts: Vec<(Option<String>, Option<Vec<u16>>)> = plan
            .selections
            .iter()
            .map(|s| (s.own_expr.clone(), s.explicit_bidx.clone()))
            .collect();
        let stats_opts = build_stats_options(&pq_stac, false)?;
        let ordered = fanout_per_asset_stats(
            engine,
            raw.resolved.as_polymorphic(),
            &entry_opts,
            &stats_opts,
            pq_stac.max_size,
            None,
            false,
            pq_stac.unscale,
            pq_stac.nodata,
            None,
            false,
        )
        .await?;
        let fallback_bidx: &[u16] = if pq_stac.asset_entries.len() > 1 {
            &pq_stac.bidx
        } else {
            &[]
        };
        let merged = merge_per_asset_stats(
            &raw.names,
            ordered,
            &entry_opts,
            pq_stac.asset_as_band,
            fallback_bidx,
        );
        return Ok((Bytes::from(merged.to_string()), "application/json"));
    }

    let r = resolve_stac_epochs_for_render(engine, stac_source, &mut pq_stac, stac_prefix, true)
        .await?;
    let eval_wgs = compute_epochs_wgs84_bounds(
        engine,
        &r.items,
        Some((&r.assets, &r.slot_epochs, &r.referenced_epochs, r.footprint_mode)),
        &pq_stac,
    )
    .await?;
    let (prim_crs, _, _, _, _, prim_epsg, _) = asset_crs_and_bounds(engine, &r.assets[0])?;
    let eval_crs = if let Some((ref dst_crs, _)) = pq_stac.dst_crs {
        dst_crs.clone()
    } else if prim_epsg.is_some() && !matches!(prim_crs, cogzilla_proj::CrsModel::Geographic) {
        prim_crs
    } else {
        cogzilla_proj::CrsModel::Geographic
    };
    let eval_bbox = reproject_wgs84_bounds(eval_wgs, &eval_crs)?;
    let (def_w, def_h) = aspect_preserving_dims(eval_bbox, pq_stac.max_size);
    let (out_w, out_h) = resolve_query_dims(def_w, def_h, pq_stac.width, pq_stac.height);

    if is_spatial_alg {
        let db = if r.assets.len() > 1 {
            r.assets.len() as u16
        } else {
            r.assets[0].band_count()
        };
        let st = widest_sample_type(&r.assets);
        let mut bands = build_band_request(&pq_stac, db, st)?;
        if pq_stac.unscale {
            apply_unscale_cogs(&mut bands, &r.assets, r.slot_bands.as_deref());
        }
        let stats_opts = build_stats_options(&pq_stac, false)?;
        let raw = render_stac_raster_bbox_opt(
            engine,
            &r.assets,
            r.slot_bands.as_deref(),
            eval_bbox,
            &eval_crs,
            false,
            out_w,
            out_h,
            None,
            &bands,
            pq_stac.resample,
            OutputFormat::RawF32,
            pq_stac.nodata,
            None,
            None,
            true,
            pq_stac.unscale,
        )
        .await?;
        let val = raw_f32_planes_to_stats_map(
            engine,
            &raw,
            (out_w as usize) * (out_h as usize),
            pq_stac.algorithm.as_deref().unwrap_or("algorithm"),
            &stats_opts,
        );
        return Ok((Bytes::from(val.to_string()), "application/json"));
    }

    let stack_names = r.slot_descriptions.as_deref().unwrap_or(&[]);
    let (compiled, expr_hist) = if let Some(ref rw) = r.rewritten_expr {
        let parts: Vec<(String, String)> = expression_parts(rw)
            .map(|part| {
                let desc = substitute_band_tokens(part, |k| {
                    stack_names.get(k.wrapping_sub(1)).cloned()
                });
                (desc, part.to_string())
            })
            .collect();
        compile_stats_parts(&pq_stac, parts, Some(reads_type(&r.assets)))?
    } else {
        let db = if r.assets.len() > 1 {
            r.assets.len() as u16
        } else {
            r.assets[0].band_count()
        };
        let opts = build_stats_options_with_bands(&pq_stac, true, db, Some(reads_type(&r.assets)))?;
        (opts.expressions.unwrap_or_default(), opts.hist_dtype)
    };
    let mut stats_opts = build_stats_options(&pq_stac, false)?;
    if expr_hist.is_some() {
        stats_opts.hist_dtype = expr_hist;
    }
    let mut map = serde_json::Map::new();
    let n_px = (out_w as usize) * (out_h as usize);
    for (idx, (desc, prog)) in compiled.into_iter().enumerate() {
        let mut bands = BandRequest::CustomExpr {
            prog,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        if pq_stac.unscale {
            apply_unscale_cogs(&mut bands, &r.assets, r.slot_bands.as_deref());
        }
        let raw = render_stac_raster_bbox_opt(
            engine,
            &r.assets,
            r.slot_bands.as_deref(),
            eval_bbox,
            &eval_crs,
            false,
            out_w,
            out_h,
            None,
            &bands,
            pq_stac.resample,
            OutputFormat::RawF32,
            pq_stac.nodata,
            None,
            None,
            true,
            pq_stac.unscale,
        )
        .await?;
        let pixels: Vec<f32> = raw
            .chunks_exact(4)
            .take(n_px)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        map.insert(
            format!("b{}", idx + 1),
            compute_f32_band_stats_with_engine(engine, &pixels, &desc, &stats_opts),
        );
    }
    Ok((
        Bytes::from(serde_json::Value::Object(map).to_string()),
        "application/json",
    ))
}

