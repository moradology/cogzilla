//! Single-item and multi-epoch `/stac/point/{lon},{lat}` handler.

use super::*;

pub(super) async fn handle_point(
    engine: &Arc<TileEngine>,
    stac_source: &StacSource,
    stac_prefix: &str,
    pq: &ParsedQuery,
    coord: &str,
) -> Result<(Bytes, &'static str), EngineError> {
    let ortho = pq.ortho_options();
    let Some((x, y)) = parse_point_coord(coord) else {
        return Err(EngineError::BadRequest(
            "expected /stac/point/{lon},{lat}".into(),
        ));
    };
    let (lon, lat) = coord_to_lonlat(x, y, pq.coord_crs.as_ref())?;
    let raw = resolve_stac_epochs_raw(engine, stac_source, pq, pq.expr_raw.as_deref(), pq.nodata, true)
        .await?;

    if raw.items.len() > 1 {
        return handle_multi_epoch_point(engine, pq, raw, (x, y), (lon, lat)).await;
    }

    let names = raw.names;
    let rewritten_expr = raw.rewritten_expr;
    let assets = raw.resolved.as_polymorphic();
    let n = names.len();
    let mut set = tokio::task::JoinSet::new();
    for (idx, asset) in assets.into_iter().enumerate() {
        let eng = Arc::clone(engine);
        let unscale = pq.unscale;
        let nodata = pq.nodata;
        let ortho_i = ortho.clone();
        set.spawn(async move {
            let pt = match asset {
                StacRasterAsset::Cog(cog) => {
                    query_point_with_ortho(&eng, &cog, lon, lat, unscale, nodata, &ortho_i).await?
                }
                StacRasterAsset::Zarr(zarr) => {
                    crate::http::zarr::query_zarr_point_value(&zarr, lon, lat, x, y, unscale, nodata)
                        .await?
                }
            };
            Ok::<_, EngineError>((idx, pt))
        });
    }
    let mut ordered: Vec<Option<serde_json::Value>> = vec![None; n];
    while let Some(res) = set.join_next().await {
        let (idx, pt) = res.map_err(|e| EngineError::BadRequest(format!("join error: {e}")))??;
        ordered[idx] = Some(pt);
    }

    let mut all_vals = Vec::new();
    let mut all_names = Vec::new();
    let entry_opts = stac_entry_options(pq, &names);
    let single_pick: Option<Vec<u16>> = match entry_opts.as_slice() {
        [(None, Some(sel))] if rewritten_expr.is_some() => Some(sel.clone()),
        _ => None,
    };
    let single_asset_expr = names.len() == 1
        && rewritten_expr.is_some()
        && (single_pick.is_some()
            || entry_opts.iter().all(|(own, sel)| own.is_none() && sel.is_none()));
    let single_band_per_asset = pq.asset_as_band;
    let mut used_asset_bidx = false;
    let named = stac_prefix == "stac"
        && names.len() > 1
        && pq
            .expr_raw
            .as_deref()
            .is_some_and(|expr| names_in_expression(expr, &names));
    if named && entry_opts.iter().any(|(own, _)| own.is_some()) {
        return Err(EngineError::BadRequest(
            "an expression over the results of the assets' own band math takes b1..bn, not asset names"
                .into(),
        ));
    }
    let asset_names = names.clone();
    let mut stacked: Vec<Vec<u16>> = Vec::with_capacity(names.len());
    for ((name, pt), (own, sel)) in names.into_iter().zip(ordered).zip(entry_opts) {
        let mut on_stack: Vec<u16> = Vec::new();
        if let Some(vs) = pt.as_ref().and_then(|p| p["values"].as_array()) {
            if pq.asset_as_band {
                let gives = match (own.as_deref(), sel.as_deref()) {
                    (Some(own), _) => expression_parts(own).count(),
                    (None, Some(sel)) => sel.len(),
                    (None, None) => vs.len(),
                };
                if gives > 1 {
                    return Err(EngineError::BadRequest(format!(
                        "Can't use `asset_as_band` for multibands asset ('{name}' gives {gives} bands)"
                    )));
                }
            }
            if !single_asset_expr
                && let Some(expr_str) = own.as_deref()
            {
                for expr in expr_str.split(';').map(str::trim).filter(|s| !s.is_empty()) {
                    let prog = ExprProgram::compile(expr).map_err(EngineError::BadRequest)?;
                    if prog.halo_pixels() > 0 {
                        return Err(EngineError::BadRequest(format!(
                            "spatial operator '{}' requires a 2D neighborhood and cannot be evaluated on point queries",
                            prog.first_spatial_op_name().unwrap_or("focal")
                        )));
                    }
                    let mut slot_vals = Vec::with_capacity(prog.used_bands.len());
                    for &b in &prog.used_bands {
                        if b == 0 || (b as usize) > vs.len() {
                            return Err(EngineError::BadRequest(format!(
                                "expression references b{b} out of range for asset '{name}' (dataset has {} bands)",
                                vs.len()
                            )));
                        }
                        slot_vals.push(
                            vs[(b - 1) as usize]
                                .as_f64()
                                .map(|v| v as f32)
                                .unwrap_or(f32::NAN),
                        );
                    }
                    let r = prog.eval(&slot_vals);
                    all_vals.push(if r.is_finite() {
                        serde_json::json!(r)
                    } else {
                        serde_json::Value::Null
                    });
                    all_names.push(format!("{name}_{expr}"));
                    on_stack.push(0);
                }
            } else if !single_asset_expr
                && let Some(sel) = sel.as_deref()
            {
                used_asset_bidx = true;
                let iter_sel = if single_band_per_asset {
                    &sel[..sel.len().min(1)]
                } else {
                    sel
                };
                for &b in iter_sel {
                    if b == 0 || (b as usize) > vs.len() {
                        return Err(EngineError::BadRequest(format!(
                            "band {b} out of range for asset '{name}' (dataset has {} bands)",
                            vs.len()
                        )));
                    }
                    all_vals.push(vs[(b as usize) - 1].clone());
                    all_names.push(if pq.asset_as_band {
                        name.clone()
                    } else {
                        format!("{name}_b{b}")
                    });
                    on_stack.push(b);
                }
            } else if single_band_per_asset && single_pick.is_none() {
                if let Some(v) = vs.first() {
                    all_vals.push(v.clone());
                    all_names.push(if pq.asset_as_band {
                        name.clone()
                    } else {
                        format!("{name}_b1")
                    });
                    on_stack.push(1);
                }
            } else {
                for (i, v) in vs.iter().enumerate() {
                    all_vals.push(v.clone());
                    all_names.push(if pq.asset_as_band {
                        name.clone()
                    } else {
                        format!("{name}_b{}", i + 1)
                    });
                    on_stack.push((i + 1) as u16);
                }
            }
        }
        stacked.push(on_stack);
    }
    let stack_names = all_names.clone();
    let rewritten_expr = match pq.expr_raw.as_deref() {
        Some(expr) if named => {
            let mut at = 0usize;
            let offsets: Vec<usize> = stacked
                .iter()
                .map(|bands| {
                    let first = at;
                    at += bands.len();
                    first
                })
                .collect();
            Some(crate::stac::rewrite_stac_expr_to(
                expr,
                &asset_names,
                |asset, name, band| {
                    let place = match band {
                        None => Some(0),
                        Some(k) => stacked[asset - 1].iter().position(|&b| usize::from(b) == k),
                    };
                    place.map(|p| offsets[asset - 1] + p + 1).ok_or_else(|| {
                        EngineError::BadRequest(format!(
                            "band {} of asset '{name}' is not read",
                            band.unwrap_or(0)
                        ))
                    })
                },
            )?)
        }
        Some(expr) if single_pick.is_some() => {
            let sel = single_pick.as_deref().unwrap_or_default();
            let read: &[String] = if stac_prefix == "stac" {
                &asset_names
            } else {
                &[]
            };
            Some(crate::stac::rewrite_stac_expr_with(
                expr,
                read,
                |_, _, band| Ok(band.unwrap_or_else(|| sel.first().map_or(1, |&b| usize::from(b)))),
                |k| match sel.get(k.wrapping_sub(1)) {
                    Some(&b) => Ok(Some(usize::from(b))),
                    None => Err(EngineError::BadRequest(format!(
                        "band {k} out of range for asset '{}' ({} bands chosen)",
                        asset_names[0],
                        sel.len()
                    ))),
                },
            )?)
        }
        _ => rewritten_expr,
    };
    let band_names: Vec<String> = (1..=all_vals.len()).map(|i| format!("b{i}")).collect();
    let mut pt_json = serde_json::json!({
        "coordinates": [x, y],
        "values": all_vals,
        "band_names": band_names,
        "band_descriptions": all_names,
    });
    let point_bidx: &[u16] = if used_asset_bidx && rewritten_expr.is_none() {
        &[]
    } else {
        &pq.bidx
    };
    apply_point_filters(&mut pt_json, rewritten_expr.as_deref(), point_bidx)?;
    let describe = if single_pick.is_some() {
        rewritten_expr.as_deref()
    } else {
        pq.expr_raw.as_deref()
    };
    if let Some(request) = describe {
        let described: Vec<serde_json::Value> = expression_parts(request)
            .map(|part| {
                serde_json::json!(substitute_band_tokens(part, |k| {
                    let token = format!("b{k}");
                    if single_pick.is_none() && stac_prefix == "stac" && asset_names.contains(&token)
                    {
                        return None;
                    }
                    stack_names.get(k.wrapping_sub(1)).cloned()
                }))
            })
            .collect();
        pt_json["band_descriptions"] = serde_json::Value::Array(described);
    }
    Ok((Bytes::from(pt_json.to_string()), "application/json"))
}

async fn handle_multi_epoch_point(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    raw: ResolvedStacRaw,
    (x, y): (f64, f64),
    (lon, lat): (f64, f64),
) -> Result<(Bytes, &'static str), EngineError> {
    let plan = raw.plan.expect("multi-epoch plan present");
    let assets = raw.resolved.as_polymorphic();
    let band_counts: Vec<usize> = assets.iter().map(|a| a.band_count() as usize).collect();
    let n = assets.len();
    let mut set = tokio::task::JoinSet::new();
    for (idx, asset) in assets.iter().cloned().enumerate() {
        let eng = Arc::clone(engine);
        let unscale = pq.unscale;
        let nodata = pq.nodata;
        set.spawn(async move {
            let res = match asset {
                StacRasterAsset::Cog(cog) => query_point(&eng, &cog, lon, lat, unscale, nodata).await,
                StacRasterAsset::Zarr(zarr) => {
                    crate::http::zarr::query_zarr_point_value(&zarr, lon, lat, x, y, unscale, nodata)
                        .await
                }
            };
            (idx, res)
        });
    }
    let mut ordered: Vec<Option<serde_json::Value>> = vec![None; n];
    let mut any_epoch_hit = false;
    while let Some(res) = set.join_next().await {
        let (idx, pt_res) = res.map_err(|e| EngineError::BadRequest(format!("join error: {e}")))?;
        match pt_res {
            Ok(pt) => {
                ordered[idx] = Some(pt);
                any_epoch_hit = true;
            }
            Err(e @ EngineError::NotFound(_)) => {
                if plan.footprint_mode == EpochFootprintMode::Intersection {
                    return Err(e);
                }
            }
            Err(e) => return Err(e),
        }
    }
    if !any_epoch_hit {
        return Err(EngineError::NotFound(
            "Point is outside all STAC epoch bounds".into(),
        ));
    }
    let (_exp_assets, _slot_bands, rewritten_expr, slot_descriptions) =
        crate::stac::finalize_multi_epoch_expr(
            &raw.items,
            &plan,
            assets,
            pq.expr_raw.as_deref(),
            pq.asset_as_band,
        )?;
    let mut all_vals = Vec::with_capacity(slot_descriptions.len());
    for (idx, (sel, pt_opt)) in plan.selections.iter().zip(ordered).enumerate() {
        let vs_opt = pt_opt
            .as_ref()
            .and_then(|p| p.get("values"))
            .and_then(|v| v.as_array());
        let nb = band_counts[idx].max(1);
        let picked: Vec<u16> = match &sel.explicit_bidx {
            Some(b) => b.clone(),
            None if pq.asset_as_band => vec![1],
            None => (1..=nb as u16).collect(),
        };
        for b in picked {
            let val = vs_opt
                .and_then(|vs| vs.get((b - 1) as usize))
                .cloned()
                .unwrap_or(serde_json::Value::Null);
            all_vals.push(val);
        }
    }
    let band_names: Vec<String> = (1..=all_vals.len()).map(|i| format!("b{i}")).collect();
    let mut pt_json = serde_json::json!({
        "coordinates": [x, y],
        "values": all_vals,
        "band_names": band_names,
        "band_descriptions": slot_descriptions,
    });
    let point_bidx: &[u16] = if rewritten_expr.is_none() && pq.asset_entries.len() > 1 {
        &pq.bidx
    } else {
        &[]
    };
    apply_point_filters(&mut pt_json, rewritten_expr.as_deref(), point_bidx)?;
    if let Some(ref rw) = rewritten_expr {
        let described: Vec<serde_json::Value> = expression_parts(rw)
            .map(|part| {
                serde_json::json!(substitute_band_tokens(part, |k| {
                    slot_descriptions.get(k.wrapping_sub(1)).cloned()
                }))
            })
            .collect();
        pt_json["band_descriptions"] = serde_json::Value::Array(described);
    }
    Ok((Bytes::from(pt_json.to_string()), "application/json"))
}
