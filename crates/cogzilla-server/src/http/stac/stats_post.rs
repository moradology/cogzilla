//! `POST /stac/statistics` and `zones_url` zonal statistics handler.

use super::*;
use super::stats::{check_stats_algorithm, fanout_per_asset_stats, merge_per_asset_stats, raw_f32_planes_to_stats_map};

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
        let raw_no_expr = pq_stac.expr_raw.is_none()
            && pq_stac.algorithm.is_none()
            && pq_stac.asset_exprs.is_empty();
        if raw_no_expr {
            let raw =
                resolve_stac_epochs_raw(engine, &stac_source, &pq_stac, None, pq_stac.nodata, true)
                    .await?;
            let plan = raw.plan.expect("multi-epoch plan present");
            let entry_opts = plan
                .selections
                .iter()
                .map(|s| (s.own_expr.clone(), s.explicit_bidx.clone()))
                .collect();
            let assets = raw.resolved.as_polymorphic();
            let cogs_opt = cogs_if_all_cog(&assets);
            return Ok(PostStatsState {
                pq: pq_stac,
                items: raw.items,
                names: raw.names,
                assets,
                cogs_opt,
                post_slots: None,
                slot_epochs: raw.slot_epochs,
                referenced_epochs: raw.referenced_epochs,
                footprint_mode: raw.footprint_mode,
                post_expr_progs: None,
                post_hist: None,
                is_dem_alg: false,
                dem_slots: None,
                entry_opts,
            });
        }
        let r = resolve_stac_epochs_for_render(engine, &stac_source, &mut pq_stac, stac_prefix, true)
            .await?;
        let stack_names = r.slot_descriptions.as_deref().unwrap_or(&[]);
        let mut post_hist = None;
        let post_expr_progs = if let Some(ref rw) = r.rewritten_expr {
            let parts: Vec<(String, String)> = expression_parts(rw)
                .map(|part| {
                    let desc = substitute_band_tokens(part, |k| {
                        stack_names.get(k.wrapping_sub(1)).cloned()
                    });
                    (desc, part.to_string())
                })
                .collect();
            let (compiled, hist) = compile_stats_parts(&pq_stac, parts, Some(reads_type(&r.assets)))?;
            post_hist = hist;
            Some(compiled)
        } else if pq_stac.algorithm.is_some() && !is_dem_alg {
            let db = if r.assets.len() > 1 {
                r.assets.len() as u16
            } else {
                r.assets[0].band_count()
            };
            build_stats_options_with_bands(&pq_stac, true, db, Some(reads_type(&r.assets)))?
                .expressions
        } else {
            None
        };
        let cogs_opt = cogs_if_all_cog(&r.assets);
        let (post_slots, dem_slots) = if is_dem_alg {
            (None, r.slot_bands)
        } else {
            (r.slot_bands, None)
        };
        return Ok(PostStatsState {
            pq: pq_stac,
            items: r.items,
            names: r.names,
            assets: r.assets,
            cogs_opt,
            post_slots,
            slot_epochs: r.slot_epochs,
            referenced_epochs: r.referenced_epochs,
            footprint_mode: r.footprint_mode,
            post_expr_progs,
            post_hist,
            is_dem_alg,
            dem_slots,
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
        let db = if assets.len() > 1 {
            assets.len() as u16
        } else {
            assets[0].band_count()
        };
        build_stats_options_with_bands(&pq, true, db, Some(reads_type(&assets)))?.expressions
    } else {
        None
    };
    let (assets, pq, dem_slots) =
        if is_dem_alg && (pq.expr_raw.is_some() || !pq.asset_exprs.is_empty()) {
            let mut pq_dem = pq.clone();
            let (assets, slots) = expand_stac_asset_bidx(
                &mut pq_dem,
                &names,
                assets,
                rewritten_expr.clone(),
                stac_prefix == "stac",
            )?;
            (assets, pq_dem, slots)
        } else {
            (assets, pq, None)
        };
    let cogs_opt = cogs_if_all_cog(&assets);
    let entry_opts = stac_entry_options(&pq, &names);
    let slot_epochs = vec![1usize; assets.len()];
    Ok(PostStatsState {
        pq,
        items: vec![item],
        names,
        assets,
        cogs_opt,
        post_slots,
        slot_epochs,
        referenced_epochs: vec![1],
        footprint_mode: EpochFootprintMode::Union,
        post_expr_progs,
        post_hist,
        is_dem_alg,
        dem_slots,
        entry_opts,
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
    let accept_hdr = req
        .headers()
        .get(hyper::header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let ndjson = super::statistics::wants_ndjson(accept_hdr.as_deref(), pq.format_param.as_deref());
    let body_bytes = if *method == Method::POST {
        read_limited_body(req.into_body()).await?
    } else {
        Bytes::new()
    };
    super::statistics::reject_zones_url_with_body(pq.zones_url.as_deref(), &body_bytes)?;

    let st = prepare_post_stats(engine, stac_source, stac_prefix, pq).await?;
    let mut stats_opts_post = build_stats_options(&st.pq, false)?;
    if st.post_hist.is_some() {
        stats_opts_post.hist_dtype = st.post_hist;
    }
    let ds_bounds = if st.items.len() > 1 {
        compute_epochs_wgs84_bounds(
            engine,
            &st.items,
            Some((
                &st.assets,
                &st.slot_epochs,
                &st.referenced_epochs,
                st.footprint_mode,
            )),
            &st.pq,
        )
        .await
        .ok()
    } else {
        st.items[0].bbox.or_else(|| {
            let mut acc = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
            for asset in &st.assets {
                if let Ok((_, _, _, b, _, _, _)) = asset_crs_and_bounds(engine, asset) {
                    acc[0] = acc[0].min(b[0]);
                    acc[1] = acc[1].min(b[1]);
                    acc[2] = acc[2].max(b[2]);
                    acc[3] = acc[3].max(b[3]);
                }
            }
            acc.iter().all(|v| v.is_finite()).then_some(acc)
        })
    };

    let eng_stac = Arc::clone(engine);
    let pq_stac = st.pq.clone();
    let ortho_outer = st.pq.ortho_options();
    let compute_stac_merged_stats = move |mask: Arc<PolygonMask>, poly_bbox: [f64; 4]| {
        let cogs_opt_c = st.cogs_opt.clone();
        let assets_c = st.assets.clone();
        let names_c = st.names.clone();
        let eng = Arc::clone(&eng_stac);
        let pq_clone = pq_stac.clone();
        let stats_opts = stats_opts_post.clone();
        let expr_progs_c = st.post_expr_progs.clone();
        let slots_c = st.post_slots.clone();
        let dem_slots_c = st.dem_slots.clone();
        let ortho_c = ortho_outer.clone();
        let entry_opts_c = st.entry_opts.clone();
        let is_dem_alg = st.is_dem_alg;
        async move {
            if is_dem_alg {
                let db = if assets_c.len() > 1 {
                    assets_c.len() as u16
                } else {
                    assets_c[0].band_count()
                };
                let mut bands = build_band_request(&pq_clone, db, assets_c[0].sample_type())?;
                let alg_name = pq_clone.algorithm.as_deref().unwrap_or("algorithm");
                if mask.is_empty() {
                    let nb = cogzilla_tiler::algorithms::lookup_algorithm(alg_name)
                        .and_then(|d| d.out_bands)
                        .unwrap_or(1) as usize;
                    let mut map = serde_json::Map::new();
                    for b in 0..nb {
                        let desc = if nb == 1 {
                            alg_name.to_string()
                        } else {
                            format!("{alg_name}_b{}", b + 1)
                        };
                        let mut empty = compute_f32_band_stats(&[], &desc, &stats_opts);
                        if let Some(o) = empty.as_object_mut() {
                            o.insert("area".into(), serde_json::Value::Null);
                        }
                        map.insert(format!("b{}", b + 1), empty);
                    }
                    return Ok::<_, EngineError>(serde_json::Value::Object(map));
                }
                let (def_w, def_h) = aspect_preserving_dims(poly_bbox, pq_clone.max_size);
                let (out_w, out_h) = resolve_query_dims(def_w, def_h, pq_clone.width, pq_clone.height);
                if pq_clone.unscale {
                    apply_unscale_cogs(&mut bands, &assets_c, dem_slots_c.as_deref());
                }
                if let Some(ref cogs_c) = cogs_opt_c
                    && dem_slots_c.is_none()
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
                    let stat = render_wgs84_bbox_stats_with_ortho(
                        &eng,
                        cogs_c,
                        poly_bbox,
                        out_w,
                        out_h,
                        Some(&mask),
                        &bands,
                        pq_clone.resample,
                        pq_clone.nodata,
                        pq_clone.unscale,
                        alg_name,
                        &stats_opts,
                        &ortho_c,
                    )
                    .await?;
                    return Ok(serde_json::json!({ "b1": stat }));
                }
                let raw = render_stac_raster_bbox_opt_with_ortho(
                    &eng,
                    &assets_c,
                    dem_slots_c.as_deref(),
                    poly_bbox,
                    &cogzilla_proj::CrsModel::Geographic,
                    false,
                    out_w,
                    out_h,
                    Some(&mask),
                    &bands,
                    pq_clone.resample,
                    OutputFormat::RawF32,
                    pq_clone.nodata,
                    None,
                    None,
                    true,
                    pq_clone.unscale,
                    &ortho_c,
                )
                .await?;
                return Ok(raw_f32_planes_to_stats_map(
                    &eng,
                    &raw,
                    (out_w as usize) * (out_h as usize),
                    alg_name,
                    &stats_opts,
                ));
            }

            if let Some(compiled) = expr_progs_c {
                if mask.is_empty() {
                    let mut map = serde_json::Map::new();
                    for (idx, (desc, _)) in compiled.into_iter().enumerate() {
                        let mut empty = compute_f32_band_stats(&[], &desc, &stats_opts);
                        if let Some(o) = empty.as_object_mut() {
                            o.insert("area".into(), serde_json::Value::Null);
                        }
                        map.insert(format!("b{}", idx + 1), empty);
                    }
                    return Ok(serde_json::Value::Object(map));
                }
                if pq_clone.width.is_none()
                    && pq_clone.height.is_none()
                    && !ortho_c.is_explicitly_requested()
                    && let Some(ref cogs_c) = cogs_opt_c
                    && cogs_c.iter().all(|c| c.index.has_geo_transform)
                    && let Some(exact) = crate::zonal::compute_native_exact_multi_cog_expr_stats(
                        &eng,
                        cogs_c,
                        slots_c.as_deref(),
                        &mask,
                        pq_clone.max_size,
                        pq_clone.unscale,
                        pq_clone.nodata,
                        &compiled,
                        &stats_opts,
                    )
                    .await?
                {
                    return Ok(exact);
                }
                let eval_crs = if let Some((ref dst, _)) = pq_clone.dst_crs {
                    dst.clone()
                } else if let Some(ref cc) = pq_clone.coord_crs
                    && !matches!(cc, cogzilla_proj::CrsModel::Geographic)
                {
                    cc.clone()
                } else if let Some(first) = assets_c.first()
                    && let Ok((c, _, _, _, _, epsg_opt, _)) =
                        asset_crs_and_bounds_with_ortho(&eng, first, &ortho_c)
                    && epsg_opt.is_some()
                    && !matches!(c, cogzilla_proj::CrsModel::Geographic)
                {
                    c
                } else {
                    cogzilla_proj::CrsModel::Geographic
                };
                let mut eval_bbox = if matches!(eval_crs, cogzilla_proj::CrsModel::Geographic) {
                    poly_bbox
                } else {
                    reproject_wgs84_bounds(poly_bbox, &eval_crs)?
                };
                if eval_bbox[2] <= eval_bbox[0] || eval_bbox[3] <= eval_bbox[1] {
                    let (px_dx, px_dy) = if matches!(eval_crs, cogzilla_proj::CrsModel::Geographic) {
                        if let Some(first) = assets_c.first()
                            && let Ok((_, fw, fh, b, _, _, _)) =
                                asset_crs_and_bounds_with_ortho(&eng, first, &ortho_c)
                        {
                            (
                                ((b[2] - b[0]).abs() / fw.max(1) as f64).max(1e-6),
                                ((b[3] - b[1]).abs() / fh.max(1) as f64).max(1e-6),
                            )
                        } else {
                            (1e-5, 1e-5)
                        }
                    } else {
                        (10.0, 10.0)
                    };
                    if eval_bbox[2] <= eval_bbox[0] {
                        eval_bbox[0] -= 0.5 * px_dx;
                        eval_bbox[2] += 0.5 * px_dx;
                    }
                    if eval_bbox[3] <= eval_bbox[1] {
                        eval_bbox[1] -= 0.5 * px_dy;
                        eval_bbox[3] += 0.5 * px_dy;
                    }
                }
                let (def_w, def_h) = aspect_preserving_dims(eval_bbox, pq_clone.max_size);
                let (out_w, out_h) = resolve_query_dims(def_w, def_h, pq_clone.width, pq_clone.height);
                let mut rendered = Vec::with_capacity(compiled.len());
                for (idx, (desc, prog)) in compiled.into_iter().enumerate() {
                    let mut bands = BandRequest::CustomExpr {
                        prog,
                        rescale: (0.0, 1.0),
                        colormap: ColormapName::Grayscale,
                    };
                    if pq_clone.unscale {
                        apply_unscale_cogs(&mut bands, &assets_c, slots_c.as_deref());
                    }
                    let raw = render_stac_raster_bbox_opt_with_ortho(
                        &eng,
                        &assets_c,
                        slots_c.as_deref(),
                        eval_bbox,
                        &eval_crs,
                        false,
                        out_w,
                        out_h,
                        None,
                        &bands,
                        pq_clone.resample,
                        OutputFormat::RawF32,
                        pq_clone.nodata,
                        None,
                        None,
                        true,
                        pq_clone.unscale,
                        &ortho_c,
                    )
                    .await?;
                    let pixels: Vec<f32> = raw
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    rendered.push((format!("b{}", idx + 1), desc, pixels));
                }
                let plane_refs: Vec<(&str, &str, &[f32])> = rendered
                    .iter()
                    .map(|(k, d, p)| (k.as_str(), d.as_str(), p.as_slice()))
                    .collect();
                return Ok(crate::zonal::compute_exact_grid_polygon_stats_in_crs(
                    &plane_refs,
                    eval_bbox,
                    &eval_crs,
                    out_w as usize,
                    out_h as usize,
                    &mask,
                    &stats_opts,
                ));
            }

            let ordered = fanout_per_asset_stats(
                &eng,
                assets_c,
                &entry_opts_c,
                &stats_opts,
                pq_clone.max_size,
                Some(mask),
                pq_clone.area_weighted,
                pq_clone.unscale,
                pq_clone.nodata,
                Some(&ortho_c),
                true,
            )
            .await?;
            Ok(merge_per_asset_stats(
                &names_c,
                ordered,
                &entry_opts_c,
                pq_clone.asset_as_band,
                &pq_clone.bidx,
            ))
        }
    };

    if let Some(zones_url) = st.pq.zones_url.as_deref() {
        let compute_shared = Arc::new(compute_stac_merged_stats);
        return super::statistics::execute_zones_statistics(
            engine,
            zones_url,
            st.pq.id_field.as_deref(),
            st.pq.columns.as_deref(),
            st.pq.return_geometry,
            st.pq.coord_crs.as_ref(),
            ds_bounds,
            st.pq.bbox_param,
            st.pq.bbox_crs.as_ref().map(|(c, _)| c),
            ndjson,
            move |mask, poly_bbox| {
                let compute_c = Arc::clone(&compute_shared);
                async move { Ok((compute_c(mask, poly_bbox).await?, Vec::new())) }
            },
        )
        .await;
    }

    let mut geojson: serde_json::Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    if geojson.get("type").and_then(|v| v.as_str()) == Some("FeatureCollection") {
        let fc_crs = match st.pq.coord_crs.as_ref() {
            Some(c) => Some(c.clone()),
            None => crate::stats::extract_geojson_crs(&geojson)?,
        };
        let compute_shared = Arc::new(compute_stac_merged_stats);
        run_feature_collection_stats(&mut geojson, fc_crs.as_ref(), move |mask, poly_bbox| {
            let compute_c = Arc::clone(&compute_shared);
            async move { Ok((compute_c(mask, poly_bbox).await?, ())) }
        })
        .await?;
        Ok(super::statistics::format_statistics_response(
            geojson,
            st.pq.return_geometry,
            ndjson,
            None,
        ))
    } else {
        let (mask, poly_bbox) = parse_feature_mask_or_null(&geojson, st.pq.coord_crs.as_ref())?;
        let stats = compute_stac_merged_stats(Arc::new(mask), poly_bbox).await?;
        let feat = if geojson.get("type").and_then(|v| v.as_str()) == Some("Feature") {
            if let Some(props) = geojson.get_mut("properties").and_then(|v| v.as_object_mut()) {
                props.insert("statistics".into(), stats);
            } else if let Some(obj) = geojson.as_object_mut() {
                obj.insert("properties".into(), serde_json::json!({"statistics": stats}));
            }
            geojson
        } else {
            serde_json::json!({
                "type": "Feature",
                "geometry": geojson,
                "properties": { "statistics": stats },
            })
        };
        Ok(super::statistics::format_statistics_response(
            feat,
            st.pq.return_geometry,
            ndjson,
            None,
        ))
    }
}
