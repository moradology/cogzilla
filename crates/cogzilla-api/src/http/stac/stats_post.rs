//! Thin `POST /stac/statistics` and `zones_url` zonal statistics handler delegating to [`cogzilla_tiler::stac`].

use crate::http::stac::helpers::{compute_epochs_wgs84_bounds, resolve_stac_epochs_for_render, resolve_stac_epochs_raw, resolve_stac_poly};
use crate::stac::{EpochFootprintMode, StacRasterAsset};
use bytes::Bytes;
use cogzilla_tiler::deps::kernel::ExprProgram;
use crate::engine::{EngineError, TileEngine};
use crate::http::band_request::{apply_unscale_cogs, build_render_style};
use crate::http::ogc::{build_stats_options, build_stats_options_with_bands, compile_stats_parts, reads_type};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::read_limited_body;
use crate::http::stac_helpers::{expand_stac_asset_bidx, expression_parts, stac_entry_options, stac_stats_band_math};
use crate::stac::{StacItem, StacSource};
use crate::stats::PolygonMask;
use hyper::{Method, Request};
use std::sync::Arc;
use cogzilla_tiler::stac::route_ops::{
    describe_multi_epoch_expr_parts, eval_stac_post_polygon_stats_native,
};
use cogzilla_tiler::stac::server_helpers::check_stats_algorithm;
use cogzilla_tiler::stac::tile_helpers::union_assets_wgs84_bounds;


struct PostStatsState {
    pq: ParsedQuery, items: Vec<Arc<StacItem>>, names: Vec<String>, assets: Vec<StacRasterAsset>,
    cogs_opt: Option<Vec<Arc<cogzilla_tiler::deps::io::OpenedCog>>>, post_slots: Option<Vec<u16>>,
    slot_epochs: Vec<usize>, referenced_epochs: Vec<usize>, footprint_mode: EpochFootprintMode,
    post_expr_progs: Option<Vec<(String, ExprProgram)>>, post_hist: Option<cogzilla_tiler::deps::zonal::HistDtype>,
    is_dem_alg: bool, dem_slots: Option<Vec<u16>>, entry_opts: Vec<(Option<String>, Option<Vec<u16>>)>,
}

fn cogs_if_all_cog(assets: &[StacRasterAsset]) -> Option<Vec<Arc<cogzilla_tiler::deps::io::OpenedCog>>> {
    assets.iter().all(|a| matches!(a, StacRasterAsset::Cog(_)))
        .then(|| assets.iter().filter_map(|a| a.as_cog().cloned()).collect())
}

fn alg_stats_progs(pq: &ParsedQuery, assets: &[StacRasterAsset]) -> Result<Option<Vec<(String, ExprProgram)>>, EngineError> {
    let db = if assets.len() > 1 { assets.len() as u16 } else { assets[0].band_count() };
    Ok(build_stats_options_with_bands(pq, true, db, Some(reads_type(assets)))?.expressions)
}

async fn prepare_post_stats(
    engine: &TileEngine, stac_source: StacSource, stac_prefix: &str, pq: ParsedQuery,
) -> Result<PostStatsState, EngineError> {
    let (_, is_dem_alg) = check_stats_algorithm(pq.algorithm.as_deref(), false)?;
    if matches!(&stac_source, StacSource::Urls(urls) if urls.len() > 1) {
        let mut pq_stac = pq;
        if pq_stac.expr_raw.is_none() && pq_stac.algorithm.is_none() && pq_stac.asset_exprs.is_empty() {
            let raw = resolve_stac_epochs_raw(engine, &stac_source, &pq_stac, None, pq_stac.nodata, true).await?;
            let plan = raw.plan.ok_or_else(|| {
                EngineError::Io(cogzilla_tiler::deps::io::IoError::Fs(std::io::Error::other("multi-epoch plan missing")))
            })?;
            let entry_opts = plan.selections.iter().map(|s| (s.own_expr.clone(), s.explicit_bidx.clone())).collect();
            let assets = raw.resolved.as_polymorphic();
            let cogs_opt = cogs_if_all_cog(&assets);
            return Ok(PostStatsState {
                pq: pq_stac, items: raw.items, names: raw.names, assets, cogs_opt,
                post_slots: None, slot_epochs: raw.slot_epochs, referenced_epochs: raw.referenced_epochs,
                footprint_mode: raw.footprint_mode, post_expr_progs: None, post_hist: None,
                is_dem_alg: false, dem_slots: None, entry_opts,
            });
        }
        let r = resolve_stac_epochs_for_render(engine, &stac_source, &mut pq_stac, stac_prefix, true).await?;
        let stack_names = r.slot_descriptions.as_deref().unwrap_or(&[]);
        let mut post_hist = None;
        let post_expr_progs = if let Some(ref rw) = r.rewritten_expr {
            let (compiled, hist) = compile_stats_parts(&pq_stac, describe_multi_epoch_expr_parts(rw, stack_names), Some(reads_type(&r.assets)))?;
            post_hist = hist;
            Some(compiled)
        } else if pq_stac.algorithm.is_some() && !is_dem_alg {
            alg_stats_progs(&pq_stac, &r.assets)?
        } else { None };
        let cogs_opt = cogs_if_all_cog(&r.assets);
        let (post_slots, dem_slots) = if is_dem_alg { (None, r.slot_bands) } else { (r.slot_bands, None) };
        return Ok(PostStatsState {
            pq: pq_stac, items: r.items, names: r.names, assets: r.assets, cogs_opt, post_slots,
            slot_epochs: r.slot_epochs, referenced_epochs: r.referenced_epochs, footprint_mode: r.footprint_mode,
            post_expr_progs, post_hist, is_dem_alg, dem_slots, entry_opts: r.selection_opts,
        });
    }

    let item = stac_source.load(engine).await?;
    let (names, resolved, rewritten_expr) = resolve_stac_poly(engine, &item, &pq, pq.expr_raw.as_deref(), pq.nodata, true).await?;
    let assets = resolved.as_polymorphic();
    let mut post_hist = None;
    let (assets, post_slots, math) = if is_dem_alg { (assets, None, None) } else {
        stac_stats_band_math(&pq, &names, assets, rewritten_expr.clone(), stac_prefix == "stac")?
    };
    let post_expr_progs = if let Some((compiled, hist)) = math {
        post_hist = hist; Some(compiled)
    } else if rewritten_expr.is_some() && is_dem_alg {
        let parts = expression_parts(rewritten_expr.as_deref().unwrap_or_default()).map(|p| (p.to_string(), p.to_string())).collect();
        let (compiled, hist) = compile_stats_parts(&pq, parts, Some(reads_type(&assets)))?;
        post_hist = hist; Some(compiled)
    } else if pq.algorithm.is_some() && !is_dem_alg {
        alg_stats_progs(&pq, &assets)?
    } else { None };
    let (assets, pq, dem_slots) = if is_dem_alg && (pq.expr_raw.is_some() || !pq.asset_exprs.is_empty()) {
        let mut pq_dem = pq.clone();
        let (assets, slots) = expand_stac_asset_bidx(&mut pq_dem, &names, assets, rewritten_expr, stac_prefix == "stac")?;
        (assets, pq_dem, slots)
    } else { (assets, pq, None) };
    let (cogs_opt, entry_opts, slot_epochs) = (cogs_if_all_cog(&assets), stac_entry_options(&pq, &names), vec![1usize; assets.len()]);
    Ok(PostStatsState {
        pq, items: vec![item], names, assets, cogs_opt, post_slots, slot_epochs,
        referenced_epochs: vec![1], footprint_mode: EpochFootprintMode::Union,
        post_expr_progs, post_hist, is_dem_alg, dem_slots, entry_opts,
    })
}

pub(super) async fn handle_post_statistics<B>(
    engine: &Arc<TileEngine>, method: &Method, stac_source: StacSource, stac_prefix: &str, pq: ParsedQuery, req: Request<B>,
) -> Result<super::Resp, EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let accept_hdr = req.headers().get(hyper::header::ACCEPT).and_then(|v| v.to_str().ok()).map(str::to_string);
    let ndjson = crate::http::statistics::wants_ndjson(accept_hdr.as_deref(), pq.format_param.as_deref());
    let body_bytes = if *method == Method::POST { read_limited_body(req.into_body()).await? } else { Bytes::new() };
    crate::http::statistics::reject_zones_url_with_body(pq.zones_url.as_deref(), &body_bytes)?;

    let st = prepare_post_stats(engine, stac_source, stac_prefix, pq).await?;
    let mut stats_opts_post = build_stats_options(&st.pq, false)?;
    if st.post_hist.is_some() { stats_opts_post.hist_dtype = st.post_hist; }
    let ds_bounds = if st.items.len() > 1 {
        compute_epochs_wgs84_bounds(engine, &st.items, Some((&st.assets, &st.slot_epochs, &st.referenced_epochs, st.footprint_mode)), &st.pq).await.ok()
    } else {
        st.items[0].bbox.or_else(|| union_assets_wgs84_bounds(&engine.tiler, &st.assets))
    };

    let (eng_stac, pq_stac, ortho_outer) = (Arc::clone(engine), st.pq.clone(), st.pq.ortho_options());
    let compute_stac_merged_stats = Arc::new(move |mask: Arc<PolygonMask>, poly_bbox: [f64; 4]| {
        let (cogs_opt_c, assets_c, names_c) = (st.cogs_opt.clone(), st.assets.clone(), st.names.clone());
        let (eng, pq_c, stats_opts) = (Arc::clone(&eng_stac), pq_stac.clone(), stats_opts_post.clone());
        let (expr_progs_c, slots_c, dem_slots_c) = (st.post_expr_progs.clone(), st.post_slots.clone(), st.dem_slots.clone());
        let (ortho_c, entry_opts_c, is_dem_alg) = (ortho_outer.clone(), st.entry_opts.clone(), st.is_dem_alg);
        async move {
            let dem_bands = if is_dem_alg {
                let db = if assets_c.len() > 1 { assets_c.len() as u16 } else { assets_c[0].band_count() };
                let mut bands = build_render_style(&pq_c, db, assets_c[0].sample_type())?;
                if pq_c.unscale { apply_unscale_cogs(&mut bands, &assets_c, dem_slots_c.as_deref()); }
                Some(bands)
            } else { None };
            eval_stac_post_polygon_stats_native(
                &eng.tiler, &assets_c, cogs_opt_c.as_deref(), &names_c, &entry_opts_c, slots_c.as_deref(),
                dem_slots_c.as_deref(), expr_progs_c, dem_bands.as_ref(), pq_c.algorithm.as_deref().unwrap_or("algorithm"),
                mask, poly_bbox, pq_c.dst_crs.as_ref().map(|(c, _)| c), pq_c.coord_crs.as_ref(),
                pq_c.max_size, pq_c.width, pq_c.height, pq_c.resample, pq_c.nodata, pq_c.unscale,
                pq_c.area_weighted, pq_c.asset_as_band, &pq_c.bidx, &stats_opts, &ortho_c,
                |b| apply_unscale_cogs(b, &assets_c, slots_c.as_deref()),
            ).await
        }
    });

    if let Some(zones_url) = st.pq.zones_url.as_deref() {
        return crate::http::statistics::execute_zones_statistics(
            engine,
            &crate::http::statistics::ZonesStatsRequest {
                zones_url,
                id_field: st.pq.id_field.as_deref(),
                columns: st.pq.columns.as_deref(),
                return_geometry: st.pq.return_geometry,
                explicit_coord_crs: st.pq.coord_crs.as_ref(),
                dataset_wgs84_bounds: ds_bounds,
                bbox_param: st.pq.bbox_param,
                bbox_crs: st.pq.bbox_crs.as_ref().map(|(c, _)| c),
                ndjson,
            },
            move |mask, poly_bbox| { let c = Arc::clone(&compute_stac_merged_stats); async move { Ok((c(mask, poly_bbox).await?, Vec::new())) } },
        ).await;
    }

    crate::http::statistics::dispatch_geojson_stats(
        &body_bytes, st.pq.coord_crs.as_ref(), st.pq.return_geometry, ndjson, false,
        Arc::new(move |mask, poly_bbox| {
            let c = Arc::clone(&compute_stac_merged_stats);
            async move { Ok((c(mask, poly_bbox).await?, Vec::new())) }
        }),
    ).await
}
