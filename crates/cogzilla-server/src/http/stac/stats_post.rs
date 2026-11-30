//! Thin `POST /stac/statistics` and `zones_url` zonal statistics handler delegating to [`cogzilla_tiler::stac`].

use cogzilla_tiler::stac::server_helpers::{check_stats_algorithm, merge_per_asset_stats};
use cogzilla_tiler::stac::server_ops::{
    eval_post_dem_polygon_stats_native, eval_post_expr_polygon_stats_native,
    fanout_per_asset_stats_native,
};

use super::*;

struct PostStatsState {
    pq: ParsedQuery,
    items: Vec<Arc<StacItem>>,
    names: Vec<String>,
    assets: Vec<StacRasterAsset>,
    cogs_opt: Option<Vec<Arc<cogzilla_io::OpenedCog>>>,
    post_slots: Option<Vec<u16>>,
    slot_epochs: Vec<usize>,
    referenced_epochs: Vec<usize>,
    footprint_mode: EpochFootprintMode,
    post_expr_progs: Option<Vec<(String, ExprProgram)>>,
    post_hist: Option<cogzilla_zonal::HistDtype>,
    is_dem_alg: bool,
    dem_slots: Option<Vec<u16>>,
    entry_opts: Vec<(Option<String>, Option<Vec<u16>>)>,
}

fn cogs_if_all_cog(assets: &[StacRasterAsset]) -> Option<Vec<Arc<cogzilla_io::OpenedCog>>> {
    assets
        .iter()
        .all(|a| matches!(a, StacRasterAsset::Cog(_)))
        .then(|| assets.iter().filter_map(|a| a.as_cog().cloned()).collect())
}

async fn prepare_post_stats(
    engine: &TileEngine,
    stac_source: StacSource,
    stac_prefix: &str,
    pq: ParsedQuery,
) -> Result<PostStatsState, EngineError> {
    let multi_epoch = matches!(&stac_source, StacSource::Urls(urls) if urls.len() > 1);
    let (_, is_dem_alg) = check_stats_algorithm(pq.algorithm.as_deref(), false)?;

    if multi_epoch {
        let mut pq_stac = pq;
        if pq_stac.expr_raw.is_none() && pq_stac.algorithm.is_none() && pq_stac.asset_exprs.is_empty() {
            let raw = resolve_stac_epochs_raw(engine, &stac_source, &pq_stac, None, pq_stac.nodata, true).await?;
            let plan = raw.plan.expect("multi-epoch plan present");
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
            let parts = expression_parts(rw)
                .map(|part| (substitute_band_tokens(part, |k| stack_names.get(k.wrapping_sub(1)).cloned()), part.to_string()))
                .collect();
            let (compiled, hist) = compile_stats_parts(&pq_stac, parts, Some(reads_type(&r.assets)))?;
            post_hist = hist;
            Some(compiled)
        } else if pq_stac.algorithm.is_some() && !is_dem_alg {
            let db = if r.assets.len() > 1 { r.assets.len() as u16 } else { r.assets[0].band_count() };
            build_stats_options_with_bands(&pq_stac, true, db, Some(reads_type(&r.assets)))?.expressions
        } else {
            None
        };
        let cogs_opt = cogs_if_all_cog(&r.assets);
        let (post_slots, dem_slots) = if is_dem_alg { (None, r.slot_bands) } else { (r.slot_bands, None) };
        return Ok(PostStatsState {
            pq: pq_stac, items: r.items, names: r.names, assets: r.assets, cogs_opt,
            post_slots, slot_epochs: r.slot_epochs, referenced_epochs: r.referenced_epochs,
            footprint_mode: r.footprint_mode, post_expr_progs, post_hist, is_dem_alg, dem_slots,
            entry_opts: r.selection_opts,
        });
    }

    let item = stac_source.load(engine).await?;
    let (names, resolved, rewritten_expr) =
        resolve_stac_poly(engine, &item, &pq, pq.expr_raw.as_deref(), pq.nodata, true).await?;
    let assets = resolved.as_polymorphic();
    let mut post_hist = None;
    let (assets, post_slots, math) = if is_dem_alg {
        (assets, None, None)
    } else {
        stac_stats_band_math(&pq, &names, assets, rewritten_expr.clone(), stac_prefix == "stac")?
    };
    let post_expr_progs = if let Some((compiled, hist)) = math {
        post_hist = hist;
        Some(compiled)
    } else if rewritten_expr.is_some() && is_dem_alg {
        let parts = expression_parts(rewritten_expr.as_deref().unwrap_or_default())
            .map(|p| (p.to_string(), p.to_string()))
            .collect();
        let (compiled, hist) = compile_stats_parts(&pq, parts, Some(reads_type(&assets)))?;
        post_hist = hist;
        Some(compiled)
    } else if pq.algorithm.is_some() && !is_dem_alg {
        let db = if assets.len() > 1 { assets.len() as u16 } else { assets[0].band_count() };
        build_stats_options_with_bands(&pq, true, db, Some(reads_type(&assets)))?.expressions
    } else {
        None
    };
    let (assets, pq, dem_slots) = if is_dem_alg && (pq.expr_raw.is_some() || !pq.asset_exprs.is_empty()) {
        let mut pq_dem = pq.clone();
        let (assets, slots) = expand_stac_asset_bidx(&mut pq_dem, &names, assets, rewritten_expr, stac_prefix == "stac")?;
        (assets, pq_dem, slots)
    } else {
        (assets, pq, None)
    };
    let cogs_opt = cogs_if_all_cog(&assets);
    let entry_opts = stac_entry_options(&pq, &names);
    let slot_epochs = vec![1usize; assets.len()];
    Ok(PostStatsState {
        pq, items: vec![item], names, assets, cogs_opt, post_slots, slot_epochs,
        referenced_epochs: vec![1], footprint_mode: EpochFootprintMode::Union,
        post_expr_progs, post_hist, is_dem_alg, dem_slots, entry_opts,
    })
}

pub(super) async fn handle_post_statistics<B>(
    engine: &Arc<TileEngine>,
    method: &Method,
    stac_source: StacSource,
    stac_prefix: &str,
    pq: ParsedQuery,
    req: Request<B>,
) -> Result<super::Resp, EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let accept_hdr = req.headers().get(hyper::header::ACCEPT).and_then(|v| v.to_str().ok()).map(str::to_string);
    let ndjson = super::statistics::wants_ndjson(accept_hdr.as_deref(), pq.format_param.as_deref());
    let body_bytes = if *method == Method::POST { read_limited_body(req.into_body()).await? } else { Bytes::new() };
    super::statistics::reject_zones_url_with_body(pq.zones_url.as_deref(), &body_bytes)?;

    let st = prepare_post_stats(engine, stac_source, stac_prefix, pq).await?;
    let mut stats_opts_post = build_stats_options(&st.pq, false)?;
    if st.post_hist.is_some() { stats_opts_post.hist_dtype = st.post_hist; }
    let ds_bounds = if st.items.len() > 1 {
        compute_epochs_wgs84_bounds(
            engine, &st.items, Some((&st.assets, &st.slot_epochs, &st.referenced_epochs, st.footprint_mode)), &st.pq,
        ).await.ok()
    } else {
        st.items[0].bbox.or_else(|| {
            let mut acc = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
            for asset in &st.assets {
                if let Ok((_, _, _, b, _, _, _)) = asset_crs_and_bounds(engine, asset) {
                    acc = [acc[0].min(b[0]), acc[1].min(b[1]), acc[2].max(b[2]), acc[3].max(b[3])];
                }
            }
            acc.iter().all(|v| v.is_finite()).then_some(acc)
        })
    };

    let eng_stac = Arc::clone(engine);
    let pq_stac = st.pq.clone();
    let ortho_outer = st.pq.ortho_options();
    let compute_stac_merged_stats = Arc::new(move |mask: Arc<PolygonMask>, poly_bbox: [f64; 4]| {
        let (cogs_opt_c, assets_c, names_c) = (st.cogs_opt.clone(), st.assets.clone(), st.names.clone());
        let (eng, pq_c, stats_opts) = (Arc::clone(&eng_stac), pq_stac.clone(), stats_opts_post.clone());
        let (expr_progs_c, slots_c, dem_slots_c) = (st.post_expr_progs.clone(), st.post_slots.clone(), st.dem_slots.clone());
        let (ortho_c, entry_opts_c, is_dem_alg) = (ortho_outer.clone(), st.entry_opts.clone(), st.is_dem_alg);
        async move {
            if is_dem_alg {
                let db = if assets_c.len() > 1 { assets_c.len() as u16 } else { assets_c[0].band_count() };
                let mut bands = build_band_request(&pq_c, db, assets_c[0].sample_type())?;
                if pq_c.unscale { apply_unscale_cogs(&mut bands, &assets_c, dem_slots_c.as_deref()); }
                return eval_post_dem_polygon_stats_native(
                    &eng.tiler, &assets_c, cogs_opt_c.as_deref(), dem_slots_c.as_deref(), &bands,
                    pq_c.algorithm.as_deref().unwrap_or("algorithm"), &mask, poly_bbox, pq_c.max_size,
                    pq_c.width, pq_c.height, pq_c.resample, pq_c.nodata, pq_c.unscale, &stats_opts, &ortho_c,
                ).await.map_err(Into::into);
            }
            if let Some(compiled) = expr_progs_c {
                return eval_post_expr_polygon_stats_native(
                    &eng.tiler, &assets_c, cogs_opt_c.as_deref(), slots_c.as_deref(), compiled, &mask,
                    poly_bbox, pq_c.dst_crs.as_ref().map(|(c, _)| c), pq_c.coord_crs.as_ref(),
                    pq_c.max_size, pq_c.width, pq_c.height, pq_c.resample, pq_c.nodata, pq_c.unscale,
                    &stats_opts, &ortho_c, |b| apply_unscale_cogs(b, &assets_c, slots_c.as_deref()),
                ).await.map_err(Into::into);
            }
            let ordered = fanout_per_asset_stats_native(
                &eng.tiler, assets_c, &entry_opts_c, &stats_opts, pq_c.max_size, Some(mask),
                pq_c.area_weighted, pq_c.unscale, pq_c.nodata, Some(&ortho_c), true,
            ).await?;
            Ok::<_, EngineError>(merge_per_asset_stats(&names_c, ordered, &entry_opts_c, pq_c.asset_as_band, &pq_c.bidx))
        }
    });

    if let Some(zones_url) = st.pq.zones_url.as_deref() {
        return super::statistics::execute_zones_statistics(
            engine, zones_url, st.pq.id_field.as_deref(), st.pq.columns.as_deref(), st.pq.return_geometry,
            st.pq.coord_crs.as_ref(), ds_bounds, st.pq.bbox_param, st.pq.bbox_crs.as_ref().map(|(c, _)| c), ndjson,
            move |mask, poly_bbox| {
                let compute_c = Arc::clone(&compute_stac_merged_stats);
                async move { Ok((compute_c(mask, poly_bbox).await?, Vec::new())) }
            },
        ).await;
    }

    let mut geojson: serde_json::Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    if geojson.get("type").and_then(|v| v.as_str()) == Some("FeatureCollection") {
        let fc_crs = match st.pq.coord_crs.as_ref() {
            Some(c) => Some(c.clone()),
            None => crate::stats::extract_geojson_crs(&geojson)?,
        };
        run_feature_collection_stats(&mut geojson, fc_crs.as_ref(), move |mask, poly_bbox| {
            let compute_c = Arc::clone(&compute_stac_merged_stats);
            async move { Ok((compute_c(mask, poly_bbox).await?, ())) }
        }).await?;
        Ok(super::statistics::format_statistics_response(geojson, st.pq.return_geometry, ndjson, None))
    } else {
        let (mask, poly_bbox) = parse_feature_mask_or_null(&geojson, st.pq.coord_crs.as_ref())?;
        let stats = compute_stac_merged_stats(Arc::new(mask), poly_bbox).await?;
        let feat = cogzilla_tiler::stac::server_render::attach_feature_statistics(geojson, stats);
        Ok(super::statistics::format_statistics_response(feat, st.pq.return_geometry, ndjson, None))
    }
}
