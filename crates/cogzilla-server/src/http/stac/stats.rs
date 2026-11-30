//! Thin `/stac/asset_statistics` and `GET /stac/statistics` handlers delegating to [`cogzilla_tiler::stac`].

use cogzilla_tiler::stac::server_helpers::{
    check_stats_algorithm, filter_asset_stats_bands, merge_per_asset_stats,
    raw_f32_planes_to_stats_map,
};
use cogzilla_tiler::stac::server_ops::{
    eval_compiled_expr_stats_native, fanout_per_asset_stats_native,
};

use super::*;

pub(super) async fn handle_asset_statistics(
    engine: &Arc<TileEngine>,
    stac_source: &StacSource,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), EngineError> {
    let raw = resolve_stac_epochs_raw(engine, stac_source, pq, None, pq.nodata, true).await?;
    let stats_opts = build_stats_options(pq, false)?;
    let entry_opts: Vec<_> = match raw.plan {
        Some(ref plan) => plan.selections.iter().map(|s| (s.own_expr.clone(), s.explicit_bidx.clone())).collect(),
        None => stac_entry_options(pq, &raw.names),
    };
    let ordered = fanout_per_asset_stats_native(
        &engine.tiler, raw.resolved.as_polymorphic(), &entry_opts, &stats_opts,
        pq.max_size, None, false, pq.unscale, pq.nodata, None, true,
    ).await?;
    let mut map = serde_json::Map::new();
    for ((name, slot), (_, sel_opt)) in raw.names.into_iter().zip(ordered).zip(&entry_opts) {
        if let Some((_, mut st)) = slot {
            if let Some(sel) = sel_opt.as_deref().or_else(|| stac_asset_selected_bands(pq, &name)) {
                st = filter_asset_stats_bands(st, sel);
            }
            map.insert(name, st);
        }
    }
    Ok((Bytes::from(serde_json::Value::Object(map).to_string()), "application/json"))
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
    let rewritten_expr = if stac_prefix != "stac" { pq.expr_raw.clone() } else { rewritten_expr };
    #[cfg(feature = "pgstac")]
    if stac_prefix != "stac" && let Some(expression) = pq.expr_raw.as_deref() {
        pgstac::check_item_band_math_names(expression)?;
    }

    let (is_dem_alg, is_spatial_alg) = check_stats_algorithm(pq.algorithm.as_deref(), true)?;
    if if all_cog { is_spatial_alg } else { is_dem_alg } {
        let mut pq_dem = pq.clone();
        let (assets, dem_slots) = if !all_cog || (is_dem_alg && (pq.expr_raw.is_some() || !pq.asset_exprs.is_empty())) {
            expand_stac_asset_bidx(&mut pq_dem, &names, assets, rewritten_expr, stac_prefix == "stac")?
        } else {
            if let Some(ref rw) = rewritten_expr { pq_dem.expr_raw = Some(rw.clone()); }
            (assets, None)
        };
        let db = if assets.len() > 1 { assets.len() as u16 } else { assets[0].band_count() };
        let mut bands = build_band_request(&pq_dem, db, widest_sample_type(&assets))?;
        if pq_dem.unscale { apply_unscale_cogs(&mut bands, &assets, dem_slots.as_deref()); }
        let grid_asset = target_grid_asset(&assets, &bands);
        let (_, full_w, full_h, bbox, _, _, _) = asset_crs_and_bounds(engine, grid_asset)?;
        let scale = (pq_dem.max_size as f64) / (full_w.max(full_h) as f64);
        let (out_w, out_h) = resolve_query_dims(
            ((full_w as f64 * scale.min(1.0)).ceil() as u32).max(1),
            ((full_h as f64 * scale.min(1.0)).ceil() as u32).max(1),
            pq_dem.width, pq_dem.height,
        );
        let stats_opts = build_stats_options(&pq_dem, false)?;
        let alg_name = pq_dem.algorithm.as_deref().unwrap_or("algorithm");
        if all_cog && dem_slots.is_none() && bands.output_bands() == 1
            && matches!(bands, BandRequest::Single { .. } | BandRequest::Dem { .. } | BandRequest::CustomExpr { .. } | BandRequest::Spectral { .. } | BandRequest::Speckle { .. })
        {
            let cogs: Vec<_> = assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
            let stat = render_native_preview_stats(
                &engine.tiler, &cogs, bbox, out_w, out_h, &bands, pq_dem.resample, pq_dem.nodata, pq_dem.unscale, alg_name, &stats_opts,
            ).await?;
            return Ok((Bytes::from(serde_json::json!({ "b1": stat }).to_string()), "application/json"));
        }
        let raw = if all_cog {
            let cogs: Vec<_> = assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
            render_stac_bbox_opt(
                engine, &cogs, dem_slots.as_deref(), bbox, &cogzilla_proj::CrsModel::Geographic, true,
                out_w, out_h, None, &bands, pq_dem.resample, OutputFormat::RawF32, pq_dem.nodata, None, None, true, pq_dem.unscale,
            ).await?
        } else {
            render_stac_raster_bbox_opt(
                engine, &assets, dem_slots.as_deref(), bbox, &cogzilla_proj::CrsModel::Geographic, true,
                out_w, out_h, None, &bands, pq_dem.resample, OutputFormat::RawF32, pq_dem.nodata, None, None, true, pq_dem.unscale,
            ).await?
        };
        let val = raw_f32_planes_to_stats_map(&engine.tiler, &raw, (out_w as usize) * (out_h as usize), alg_name, &stats_opts);
        return Ok((Bytes::from(val.to_string()), "application/json"));
    }

    let (assets, slot_bands, math) = stac_stats_band_math(&pq, &names, assets, rewritten_expr, stac_prefix == "stac")?;
    let (mut expr_progs, expr_hist) = math.map_or((None, None), |(c, h)| (Some(c), h));
    if expr_progs.is_none() && pq.algorithm.is_some() {
        let db = if assets.len() > 1 { assets.len() as u16 } else { assets[0].band_count() };
        expr_progs = build_stats_options_with_bands(&pq, true, db, Some(reads_type(&assets)))?.expressions;
    }
    if let Some(compiled) = expr_progs {
        let (_, w, h, bbox, _, _, _) = asset_crs_and_bounds(engine, &assets[0])?;
        let scale = (pq.max_size as f64) / (w.max(h) as f64);
        let (out_w, out_h) = resolve_query_dims(
            ((w as f64 * scale.min(1.0)).ceil() as u32).max(1),
            ((h as f64 * scale.min(1.0)).ceil() as u32).max(1),
            pq.width, pq.height,
        );
        let mut stats_opts = build_stats_options(&pq, false)?;
        if expr_hist.is_some() { stats_opts.hist_dtype = expr_hist; }
        let val = eval_compiled_expr_stats_native(
            &engine.tiler, &assets, slot_bands.as_deref(), compiled, bbox,
            &cogzilla_proj::CrsModel::Geographic, true, out_w, out_h, pq.resample,
            pq.nodata, pq.unscale, &stats_opts,
            |b| apply_unscale_cogs(b, &assets, slot_bands.as_deref()),
        ).await?;
        return Ok((Bytes::from(val.to_string()), "application/json"));
    }

    let stats_opts = build_stats_options(&pq, false)?;
    let entry_opts = stac_entry_options(&pq, &names);
    let ordered = fanout_per_asset_stats_native(
        &engine.tiler, assets, &entry_opts, &stats_opts, pq.max_size, None, false,
        pq.unscale, pq.nodata, None, all_cog,
    ).await?;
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
        let raw = resolve_stac_epochs_raw(engine, stac_source, &pq_stac, None, pq_stac.nodata, true).await?;
        let plan = raw.plan.expect("multi-epoch plan present");
        let entry_opts: Vec<_> = plan.selections.iter().map(|s| (s.own_expr.clone(), s.explicit_bidx.clone())).collect();
        let stats_opts = build_stats_options(&pq_stac, false)?;
        let ordered = fanout_per_asset_stats_native(
            &engine.tiler, raw.resolved.as_polymorphic(), &entry_opts, &stats_opts,
            pq_stac.max_size, None, false, pq_stac.unscale, pq_stac.nodata, None, false,
        ).await?;
        let fallback_bidx: &[u16] = if pq_stac.asset_entries.len() > 1 { &pq_stac.bidx } else { &[] };
        let merged = merge_per_asset_stats(&raw.names, ordered, &entry_opts, pq_stac.asset_as_band, fallback_bidx);
        return Ok((Bytes::from(merged.to_string()), "application/json"));
    }

    let r = resolve_stac_epochs_for_render(engine, stac_source, &mut pq_stac, stac_prefix, true).await?;
    let eval_wgs = compute_epochs_wgs84_bounds(
        engine, &r.items, Some((&r.assets, &r.slot_epochs, &r.referenced_epochs, r.footprint_mode)), &pq_stac,
    ).await?;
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
        let db = if r.assets.len() > 1 { r.assets.len() as u16 } else { r.assets[0].band_count() };
        let mut bands = build_band_request(&pq_stac, db, widest_sample_type(&r.assets))?;
        if pq_stac.unscale { apply_unscale_cogs(&mut bands, &r.assets, r.slot_bands.as_deref()); }
        let stats_opts = build_stats_options(&pq_stac, false)?;
        let raw = render_stac_raster_bbox_opt(
            engine, &r.assets, r.slot_bands.as_deref(), eval_bbox, &eval_crs, false, out_w, out_h,
            None, &bands, pq_stac.resample, OutputFormat::RawF32, pq_stac.nodata, None, None, true, pq_stac.unscale,
        ).await?;
        let val = raw_f32_planes_to_stats_map(
            &engine.tiler, &raw, (out_w as usize) * (out_h as usize),
            pq_stac.algorithm.as_deref().unwrap_or("algorithm"), &stats_opts,
        );
        return Ok((Bytes::from(val.to_string()), "application/json"));
    }

    let stack_names = r.slot_descriptions.as_deref().unwrap_or(&[]);
    let (compiled, expr_hist) = if let Some(ref rw) = r.rewritten_expr {
        let parts: Vec<(String, String)> = expression_parts(rw)
            .map(|part| (substitute_band_tokens(part, |k| stack_names.get(k.wrapping_sub(1)).cloned()), part.to_string()))
            .collect();
        compile_stats_parts(&pq_stac, parts, Some(reads_type(&r.assets)))?
    } else {
        let db = if r.assets.len() > 1 { r.assets.len() as u16 } else { r.assets[0].band_count() };
        let opts = build_stats_options_with_bands(&pq_stac, true, db, Some(reads_type(&r.assets)))?;
        (opts.expressions.unwrap_or_default(), opts.hist_dtype)
    };
    let mut stats_opts = build_stats_options(&pq_stac, false)?;
    if expr_hist.is_some() { stats_opts.hist_dtype = expr_hist; }
    let val = eval_compiled_expr_stats_native(
        &engine.tiler, &r.assets, r.slot_bands.as_deref(), compiled, eval_bbox, &eval_crs,
        false, out_w, out_h, pq_stac.resample, pq_stac.nodata, pq_stac.unscale, &stats_opts,
        |b| apply_unscale_cogs(b, &r.assets, r.slot_bands.as_deref()),
    ).await?;
    Ok((Bytes::from(val.to_string()), "application/json"))
}
