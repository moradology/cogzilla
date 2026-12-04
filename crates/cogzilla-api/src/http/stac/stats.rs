//! Thin `/stac/asset_statistics` and `GET /stac/statistics` handlers delegating to [`cogzilla_tiler::stac`].

use crate::http::stac::helpers::{compute_epochs_wgs84_bounds, resolve_stac_epochs_for_render, resolve_stac_epochs_raw, resolve_stac_multi_epoch_raw, resolve_stac_poly, target_grid_asset};
use crate::stac::ResolvedAssets;
#[cfg(feature = "pgstac")]
use crate::http::pgstac;
use bytes::Bytes;
use cogzilla_tiler::deps::kernel::OutputFormat;
use crate::engine::{EngineError, TileEngine};
use crate::http::band_request::{apply_unscale_cogs, build_render_style};
use crate::http::format::widest_sample_type;
use crate::http::ogc::{build_stats_options, build_stats_options_with_bands, compile_stats_parts, reads_type};
use crate::http::query::ParsedQuery;
use crate::http::stac_helpers::{expand_stac_asset_bidx, stac_asset_selected_bands, stac_entry_options, stac_stats_band_math};
use crate::stac::StacSource;
use std::sync::Arc;
use cogzilla_tiler::stac::route_ops::{ResolvedStacRaw, assemble_asset_statistics_map, describe_multi_epoch_expr_parts};
use cogzilla_tiler::stac::server_helpers::{
    check_stats_algorithm, merge_per_asset_stats, raw_f32_planes_to_stats_map,
};
use cogzilla_tiler::stac::server_ops::{eval_compiled_expr_stats_native, fanout_per_asset_stats_native};
use cogzilla_tiler::stac::server_render::{preview_scaled_dims, select_multi_epoch_stats_grid};
use cogzilla_tiler::stac::tile_helpers::{
    eval_single_epoch_spatial_alg_stats_native, render_stac_raster_bbox_opt_with_ortho,
};


pub(super) async fn handle_asset_statistics(
    engine: &Arc<TileEngine>, stac_source: &StacSource, pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), EngineError> {
    let raw = resolve_stac_epochs_raw(engine, stac_source, pq, None, pq.nodata, true).await?;
    let stats_opts = build_stats_options(pq, false)?;
    let (names, assets, entry_opts) = match raw {
        ResolvedStacRaw::Multi(multi) => {
            let entry_opts = multi.selection_opts();
            (multi.plan.qualified_names, multi.resolved.as_polymorphic(), entry_opts)
        }
        ResolvedStacRaw::Single { names, resolved, .. } => {
            let entry_opts = stac_entry_options(pq, &names);
            (names, resolved.as_polymorphic(), entry_opts)
        }
    };
    let ordered = fanout_per_asset_stats_native(&engine.tiler, assets, &entry_opts, &stats_opts, pq.max_size, None, false, pq.unscale, pq.nodata, None, true).await?;
    Ok((Bytes::from(assemble_asset_statistics_map(names, ordered, &entry_opts, |name| stac_asset_selected_bands(pq, name)).to_string()), "application/json"))
}

pub(super) async fn handle_get_statistics(
    engine: &Arc<TileEngine>, stac_source: StacSource, stac_prefix: &str, pq: ParsedQuery,
) -> Result<(Bytes, &'static str), EngineError> {
    if matches!(&stac_source, StacSource::Urls(urls) if urls.len() > 1) {
        return handle_get_statistics_multi_epoch(engine, &stac_source, stac_prefix, pq).await;
    }
    let (ortho_def, item) = (cogzilla_tiler::ortho::OrthoOptions::default(), stac_source.load(engine).await?);
    let (names, resolved, rewritten_expr) = resolve_stac_poly(engine, &item, &pq, pq.expr_raw.as_deref(), pq.nodata, true).await?;
    let (all_cog, assets) = (matches!(resolved, ResolvedAssets::AllCog(_)), resolved.as_polymorphic());
    let rewritten_expr = if stac_prefix != "stac" { pq.expr_raw.clone() } else { rewritten_expr };
    #[cfg(feature = "pgstac")]
    if stac_prefix != "stac" && let Some(expression) = pq.expr_raw.as_deref() { pgstac::check_item_band_math_names(expression)?; }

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
        let mut bands = build_render_style(&pq_dem, db, widest_sample_type(&assets))?;
        if pq_dem.unscale { apply_unscale_cogs(&mut bands, &assets, dem_slots.as_deref()); }
        let (_, full_w, full_h, bbox, _, _, _) = target_grid_asset(&assets, &bands).crs_and_bounds_with_ortho(&engine.tiler, &ortho_def)?;
        let (out_w, out_h) = preview_scaled_dims(full_w, full_h, pq_dem.max_size, pq_dem.width, pq_dem.height);
        let val = eval_single_epoch_spatial_alg_stats_native(
            &engine.tiler, &assets, all_cog, dem_slots.as_deref(), &bands, bbox, out_w, out_h,
            pq_dem.resample, pq_dem.nodata, pq_dem.unscale, pq_dem.algorithm.as_deref().unwrap_or("algorithm"), &build_stats_options(&pq_dem, false)?,
        ).await?;
        return Ok((Bytes::from(val.to_string()), "application/json"));
    }

    let (assets, slot_bands, math) = stac_stats_band_math(&pq, &names, assets, rewritten_expr, stac_prefix == "stac")?;
    let (mut expr_progs, expr_hist) = math.map_or((None, None), |(c, h)| (Some(c), h));
    if expr_progs.is_none() && pq.algorithm.is_some() {
        let db = if assets.len() > 1 { assets.len() as u16 } else { assets[0].band_count() };
        expr_progs = build_stats_options_with_bands(&pq, true, db, Some(reads_type(&assets)))?.expressions;
    }
    if let Some(compiled) = expr_progs {
        let (_, w, h, bbox, _, _, _) = assets[0].crs_and_bounds_with_ortho(&engine.tiler, &ortho_def)?;
        let (out_w, out_h) = preview_scaled_dims(w, h, pq.max_size, pq.width, pq.height);
        let mut stats_opts = build_stats_options(&pq, false)?;
        if expr_hist.is_some() { stats_opts.hist_dtype = expr_hist; }
        let val = eval_compiled_expr_stats_native(&engine.tiler, &assets, slot_bands.as_deref(), compiled, bbox, &cogzilla_tiler::deps::proj::CrsModel::Geographic, true, out_w, out_h, pq.resample, pq.nodata, pq.unscale, &stats_opts, |b| apply_unscale_cogs(b, &assets, slot_bands.as_deref())).await?;
        return Ok((Bytes::from(val.to_string()), "application/json"));
    }

    let (stats_opts, entry_opts) = (build_stats_options(&pq, false)?, stac_entry_options(&pq, &names));
    let ordered = fanout_per_asset_stats_native(&engine.tiler, assets, &entry_opts, &stats_opts, pq.max_size, None, false, pq.unscale, pq.nodata, None, all_cog).await?;
    Ok((Bytes::from(merge_per_asset_stats(&names, ordered, &entry_opts, pq.asset_as_band, &pq.bidx).to_string()), "application/json"))
}

async fn handle_get_statistics_multi_epoch(
    engine: &Arc<TileEngine>, stac_source: &StacSource, stac_prefix: &str, mut pq_stac: ParsedQuery,
) -> Result<(Bytes, &'static str), EngineError> {
    let (_, is_spatial_alg) = check_stats_algorithm(pq_stac.algorithm.as_deref(), true)?;
    if pq_stac.expr_raw.is_none() && pq_stac.algorithm.is_none() && pq_stac.asset_exprs.is_empty() {
        let multi = resolve_stac_multi_epoch_raw(engine, stac_source, &pq_stac, None, pq_stac.nodata, true).await?;
        let entry_opts = multi.selection_opts();
        let ordered = fanout_per_asset_stats_native(&engine.tiler, multi.resolved.as_polymorphic(), &entry_opts, &build_stats_options(&pq_stac, false)?, pq_stac.max_size, None, false, pq_stac.unscale, pq_stac.nodata, None, false).await?;
        let fallback_bidx: &[u16] = if pq_stac.asset_entries.len() > 1 { &pq_stac.bidx } else { &[] };
        return Ok((Bytes::from(merge_per_asset_stats(&multi.plan.qualified_names, ordered, &entry_opts, pq_stac.asset_as_band, fallback_bidx).to_string()), "application/json"));
    }

    let ortho_def = cogzilla_tiler::ortho::OrthoOptions::default();
    let r = resolve_stac_epochs_for_render(engine, stac_source, &mut pq_stac, stac_prefix, true).await?;
    let eval_wgs = compute_epochs_wgs84_bounds(engine, &r.items, Some((&r.assets, &r.slot_epochs, &r.referenced_epochs, r.footprint_mode)), &pq_stac).await?;
    let (prim_crs, _, _, _, _, prim_epsg, _) = r.assets[0].crs_and_bounds_with_ortho(&engine.tiler, &ortho_def)?;
    let (eval_crs, eval_bbox, out_w, out_h) = select_multi_epoch_stats_grid(eval_wgs, pq_stac.dst_crs.as_ref().map(|(c, _)| c), prim_crs, prim_epsg, pq_stac.max_size, pq_stac.width, pq_stac.height)?;

    if is_spatial_alg {
        let db = if r.assets.len() > 1 { r.assets.len() as u16 } else { r.assets[0].band_count() };
        let mut bands = build_render_style(&pq_stac, db, widest_sample_type(&r.assets))?;
        if pq_stac.unscale { apply_unscale_cogs(&mut bands, &r.assets, r.slot_bands.as_deref()); }
        let raw = render_stac_raster_bbox_opt_with_ortho(
            &engine.tiler,
            &r.assets,
            r.slot_bands.as_deref(),
            &cogzilla_tiler::bbox::BboxRenderRequest {
                bbox: eval_bbox,
                dst_crs: &eval_crs,
                native_preview: false,
                width: out_w,
                height: out_h,
                poly_mask: None,
                style: &bands,
                resample: pq_stac.resample,
                format: OutputFormat::RawF32,
                nodata_override: pq_stac.nodata,
                custom_lut: None,
                color_formula: None,
                return_mask: true,
                unscale: pq_stac.unscale,
                ortho: &ortho_def,
            },
        )
        .await?;
        let val = raw_f32_planes_to_stats_map(&engine.tiler, &raw, (out_w as usize) * (out_h as usize), pq_stac.algorithm.as_deref().unwrap_or("algorithm"), &build_stats_options(&pq_stac, false)?);
        return Ok((Bytes::from(val.to_string()), "application/json"));
    }

    let stack_names = r.slot_descriptions.as_deref().unwrap_or(&[]);
    let (compiled, expr_hist) = if let Some(ref rw) = r.rewritten_expr {
        compile_stats_parts(&pq_stac, describe_multi_epoch_expr_parts(rw, stack_names), Some(reads_type(&r.assets)))?
    } else {
        let db = if r.assets.len() > 1 { r.assets.len() as u16 } else { r.assets[0].band_count() };
        let opts = build_stats_options_with_bands(&pq_stac, true, db, Some(reads_type(&r.assets)))?;
        (opts.expressions.unwrap_or_default(), opts.hist_dtype)
    };
    let mut stats_opts = build_stats_options(&pq_stac, false)?;
    if expr_hist.is_some() { stats_opts.hist_dtype = expr_hist; }
    let val = eval_compiled_expr_stats_native(&engine.tiler, &r.assets, r.slot_bands.as_deref(), compiled, eval_bbox, &eval_crs, false, out_w, out_h, pq_stac.resample, pq_stac.nodata, pq_stac.unscale, &stats_opts, |b| apply_unscale_cogs(b, &r.assets, r.slot_bands.as_deref())).await?;
    Ok((Bytes::from(val.to_string()), "application/json"))
}
