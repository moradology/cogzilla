//! Point, batch-points, and elevation/transect profile handlers for multi-window mosaics.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_catalog::catalog::{DatetimeRange, SceneCatalog};
use cogzilla_catalog::pixel_selection::{Fold, Selection};
use cogzilla_tiler::profile::{
    MAX_PROFILE_OUTPUT_SAMPLES, ProfileSampling, discretize_geodesic_profile,
    discretize_native_profile, normalize_profile_parts, parse_profile_body, parse_profile_params,
    select_cog_profile_ifd,
};
use serde_json::Value;

use crate::engine::{EngineError, TileEngine};
use crate::stats::point_batch::{
    SampledPointMatrix, normalize_batch_coords, sample_cog_points_at_ifd,
};
use crate::stats::query_point;

use super::super::analytics::{
    apply_batch_expression, build_points_response_json, build_profile_response_json,
    parse_points_body,
};
use super::super::query::EpochWindow;
use super::super::{
    ParsedQuery, coord_to_lonlat, expression_parts, lonlat_deg_to_mercator, parse_point_coord,
};
use super::{check_windows_availability, parse_window_specs, query_catalog_windows};

pub(super) async fn handle_temporal_mosaic_point(
    engine: &TileEngine,
    catalog: &dyn SceneCatalog,
    coord: &str,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str, Vec<String>), EngineError> {
    let windows = parse_window_specs(pq)?;
    let expr_raw = pq.expr_raw.as_deref().ok_or_else(|| {
        EngineError::BadRequest("dual-window mosaic point requires ?expression=".into())
    })?;
    let (mode, referenced_epochs) =
        crate::stac::inspect_temporal_window_expr(expr_raw, windows.len())?;
    let Some((x, y)) = parse_point_coord(coord) else {
        return Err(EngineError::BadRequest("expected /point/{lon},{lat}".into()));
    };
    let (lon, lat) = coord_to_lonlat(x, y, pq.coord_crs.as_ref())?;
    let (mx, my) = if pq.coord_crs_3857 {
        (x, y)
    } else {
        lonlat_deg_to_mercator(lon, lat)
    };
    let eps = 1e-6;
    let window_urls = query_catalog_windows(
        catalog,
        &windows,
        [mx - eps, my - eps, mx + eps, my + eps],
        None,
    )
    .await?;
    check_windows_availability(&window_urls, &referenced_epochs, mode, || EngineError::NoContent)?;

    let mut per_win_vals: Vec<Option<Vec<f64>>> = Vec::with_capacity(windows.len());
    let mut used_assets = Vec::new();
    let mut ref_bands = None;

    for (w_idx, (_, _, method)) in windows.iter().enumerate() {
        let urls = &window_urls[w_idx][..window_urls[w_idx].len().min(64)];
        if urls.is_empty() {
            per_win_vals.push(None);
            continue;
        }
        let mut fold: Option<Fold<f64>> = None;
        let mut raw_nb_opt: Option<usize> = None;
        let mut any_hit = false;

        for u in urls {
            let cog = match engine
                .store
                .open_uri(u)
                .await
                .map(|c| engine.store.with_nodata(&c, pq.nodata))
            {
                Ok(c) => c,
                Err(e) if e.is_fatal() => return Err(EngineError::Io(e)),
                Err(_) => continue,
            };
            let pt = match query_point(engine, &cog, lon, lat, pq.unscale, pq.nodata).await {
                Ok(p) => p,
                Err(EngineError::NotFound(_)) => continue,
                Err(e) => return Err(e),
            };
            let vals_all: Vec<f64> = pt["values"]
                .as_array()
                .map(|arr| arr.iter().map(|v| v.as_f64().unwrap_or(f64::NAN)).collect())
                .unwrap_or_default();
            let sel_vals: Vec<f64> = if pq.bidx.is_empty() {
                vals_all
            } else {
                let mut out = Vec::with_capacity(pq.bidx.len());
                for &b in &pq.bidx {
                    if b == 0 || b as usize > vals_all.len() {
                        return Err(EngineError::BadRequest(format!(
                            "band index b{b} out of range (dataset has {} bands)",
                            vals_all.len()
                        )));
                    }
                    out.push(vals_all[b as usize - 1]);
                }
                out
            };
            let nb = sel_vals.len();
            if nb == 0 {
                continue;
            }
            let f = match &mut fold {
                Some(f) => f,
                None => {
                    if method.by_last_band() && nb < 2 {
                        return Err(EngineError::BadRequest(
                            "lastbandlow/lastbandhigh pixel_selection requires at least 2 bands"
                                .into(),
                        ));
                    }
                    raw_nb_opt = Some(nb);
                    let mut nf = Fold::<f64>::new(*method, nb, 1, false);
                    if let Some(nd) = pq.nodata {
                        nf = nf.absent_as(f64::from(nd));
                    }
                    if let Some(qe) = pq.quality_expr.as_deref() {
                        nf = nf.with_quality_expr(Some(qe))?;
                    }
                    fold.insert(nf)
                }
            };
            if raw_nb_opt == Some(nb) {
                any_hit = true;
                used_assets.push(format!("t{}:{u}", w_idx + 1));
                f.add(sel_vals.into_iter());
                if f.is_done() {
                    break;
                }
            }
        }
        if !any_hit {
            per_win_vals.push(None);
            continue;
        }
        let res_vals = match fold.and_then(Fold::finish) {
            Some(sel) => sel.values,
            None => vec![f64::NAN; raw_nb_opt.unwrap_or(1)],
        };
        ref_bands.get_or_insert(res_vals.len());
        per_win_vals.push(Some(res_vals));
    }

    if per_win_vals.iter().all(Option::is_none) {
        return Err(EngineError::NoContent);
    }
    let fallback_nb = ref_bands
        .unwrap_or(if pq.bidx.is_empty() { 1 } else { pq.bidx.len() })
        .max(1);
    let mut window_bands = Vec::with_capacity(windows.len());
    let mut stacked_row: Vec<f64> = Vec::new();
    for v_opt in per_win_vals {
        match v_opt {
            Some(v) => {
                window_bands.push(v.len());
                stacked_row.extend_from_slice(&v);
            }
            None => {
                window_bands.push(fallback_nb);
                stacked_row.resize(stacked_row.len() + fallback_nb, f64::NAN);
            }
        }
    }
    let (rewritten, _, _) =
        crate::stac::rewrite_temporal_window_expr(expr_raw, &window_bands, None)?;
    let prog = cogzilla_catalog::point_expr::Program::parse(&rewritten, stacked_row.len())
        .map_err(EngineError::BadRequest)?;
    let n_parts = prog.len();
    let orig_parts: Vec<String> = expression_parts(expr_raw).map(str::to_string).collect();
    let mut out_json = Vec::with_capacity(n_parts);
    let mut band_names = Vec::with_capacity(n_parts);
    for p in 0..n_parts {
        let val = prog.eval(p, &stacked_row);
        out_json.push(if val.is_finite() {
            Value::from(val)
        } else {
            Value::Null
        });
        band_names.push(format!("b{}", p + 1));
    }
    if out_json.iter().all(Value::is_null)
        && mode == crate::stac::EpochFootprintMode::Intersection
    {
        return Err(EngineError::NoContent);
    }
    let body = serde_json::json!({
        "coordinates": [x, y],
        "values": out_json,
        "band_names": band_names,
        "band_descriptions": orig_parts,
    });
    Ok((Bytes::from(body.to_string()), "application/json", used_assets))
}

#[allow(clippy::too_many_arguments)]
async fn sample_temporal_mosaic_matrix(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    catalog: &dyn SceneCatalog,
    windows: &[(EpochWindow, DatetimeRange, Selection)],
    lonlat_pts: &[(f64, f64)],
    resample: cogzilla_kernel::ResampleMode,
    ds_m: Option<f64>,
) -> Result<(SampledPointMatrix, Vec<String>), EngineError> {
    let expr_raw = pq.expr_raw.as_deref().ok_or_else(|| {
        EngineError::BadRequest("dual-window mosaic batch sampling requires ?expression=".into())
    })?;
    let (mode, referenced_epochs) =
        crate::stac::inspect_temporal_window_expr(expr_raw, windows.len())?;

    let cfg = crate::config::Config::global();
    let n_pts = lonlat_pts.len();
    let band_sel: &[u16] = &pq.bidx;
    let eps = 1e-6;
    let mut per_window_mats: Vec<Option<(Vec<String>, Vec<Vec<f64>>)>> =
        Vec::with_capacity(windows.len());
    let mut used_assets = Vec::new();
    let mut ref_nb: Option<usize> = None;

    for (w_idx, (_, range, method)) in windows.iter().enumerate() {
        let mut point_scene_order: Vec<Vec<String>> = vec![Vec::new(); n_pts];
        let mut asset_point_indices: HashMap<String, Vec<usize>> = HashMap::new();
        let mut ordered_assets: Vec<String> = Vec::new();
        let mut seen_assets: HashSet<String> = HashSet::new();

        for (pt_i, &(lon, lat)) in lonlat_pts.iter().enumerate() {
            let (mx, my) = cogzilla_proj::mercator::lonlat_deg_to_mercator(lon, lat);
            let urls = catalog
                .query_bbox_3857_in_datetime_async(mx - eps, my - eps, mx + eps, my + eps, range, None)
                .await?;
            let capped: Vec<String> = urls.into_iter().take(64).collect();
            for url in &capped {
                if seen_assets.insert(url.clone()) {
                    ordered_assets.push(url.clone());
                }
                asset_point_indices.entry(url.clone()).or_default().push(pt_i);
            }
            point_scene_order[pt_i] = capped;
        }

        if ordered_assets.is_empty() {
            per_window_mats.push(None);
            continue;
        }

        let mut asset_samples: HashMap<String, SampledPointMatrix> =
            HashMap::with_capacity(ordered_assets.len());
        let mut ref_names: Option<Vec<String>> = None;
        for asset_url in ordered_assets {
            let pt_idxs = &asset_point_indices[&asset_url];
            let sub_pts: Vec<(f64, f64)> = pt_idxs.iter().map(|&i| lonlat_pts[i]).collect();
            let cog = match engine
                .store
                .open_uri(&asset_url)
                .await
                .map(|c| engine.store.with_nodata(&c, pq.nodata))
            {
                Ok(c) => c,
                Err(e) if e.is_fatal() => return Err(EngineError::Io(e)),
                Err(_) => continue,
            };
            let ifd_idx = match ds_m {
                Some(d) if d > 0.0 => {
                    let crs = engine.get_or_build_crs(&cog)?;
                    select_cog_profile_ifd(&cog, &crs, d)
                }
                _ => 0,
            };
            let mat = sample_cog_points_at_ifd(
                engine,
                &cog,
                ifd_idx,
                &sub_pts,
                (!band_sel.is_empty()).then_some(band_sel),
                resample,
                pq.unscale,
                pq.nodata,
                cfg.max_batch_blocks,
            )
            .await?;
            if ref_names.is_none() {
                ref_names = Some(mat.band_names.clone());
            }
            used_assets.push(format!("t{}:{asset_url}", w_idx + 1));
            asset_samples.insert(asset_url, mat);
        }

        let Some(band_names) = ref_names else {
            per_window_mats.push(None);
            continue;
        };
        let raw_nb = band_names.len().max(1);
        if method.by_last_band() && raw_nb < 2 {
            return Err(EngineError::BadRequest(
                "lastbandlow/lastbandhigh pixel_selection requires at least 2 bands".into(),
            ));
        }

        let mut scene_local_pos: HashMap<String, HashMap<usize, usize>> = HashMap::new();
        for (url, idxs) in &asset_point_indices {
            let mut m = HashMap::with_capacity(idxs.len());
            for (slot, &pt_i) in idxs.iter().enumerate() {
                m.insert(pt_i, slot);
            }
            scene_local_pos.insert(url.clone(), m);
        }

        let mut out_rows = Vec::with_capacity(n_pts);
        for (pt_i, scene_urls) in point_scene_order.iter().enumerate() {
            let mut fold = Fold::<f64>::new(*method, raw_nb, 1, false);
            if let Some(nd) = pq.nodata {
                fold = fold.absent_as(f64::from(nd));
            }
            if let Some(qe) = pq.quality_expr.as_deref() {
                fold = fold.with_quality_expr(Some(qe))?;
            }
            for url in scene_urls {
                if let Some(mat) = asset_samples.get(url)
                    && let Some(&local_i) = scene_local_pos.get(url).and_then(|m| m.get(&pt_i))
                {
                    let row = &mat.rows[local_i];
                    if row.len() == raw_nb {
                        fold.add(row.iter().copied());
                        if fold.is_done() {
                            break;
                        }
                    }
                }
            }
            let out_nb = if *method == Selection::Count {
                1
            } else if method.by_last_band() {
                raw_nb - 1
            } else {
                raw_nb
            };
            let folded = match fold.finish() {
                Some(sel) => sel.values,
                None => vec![f64::NAN; out_nb],
            };
            out_rows.push(folded);
        }
        let eff_nb = out_rows.first().map_or(raw_nb, Vec::len);
        ref_nb.get_or_insert(eff_nb);
        per_window_mats.push(Some((band_names, out_rows)));
    }

    let any_missing = referenced_epochs
        .iter()
        .any(|&ep| per_window_mats.get(ep - 1).is_none_or(Option::is_none));
    let all_missing = referenced_epochs
        .iter()
        .all(|&ep| per_window_mats.get(ep - 1).is_none_or(Option::is_none));
    if (mode == crate::stac::EpochFootprintMode::Intersection && any_missing) || all_missing {
        return Err(EngineError::NotFound(
            "no intersecting scenes across temporal windows for requested points".into(),
        ));
    }

    let fallback_nb = ref_nb.unwrap_or(1).max(1);
    let mut window_bands = Vec::with_capacity(windows.len());
    let mut merged_rows: Vec<Vec<f64>> = vec![Vec::new(); n_pts];
    let mut merged_names = Vec::new();
    for (w_idx, mat_opt) in per_window_mats.into_iter().enumerate() {
        match mat_opt {
            Some((names, rows)) => {
                let nb = rows.first().map_or(names.len(), Vec::len).max(1);
                window_bands.push(nb);
                for k in 0..nb {
                    merged_names.push(format!("t{}_b{}", w_idx + 1, k + 1));
                }
                for (pt_i, row) in rows.into_iter().enumerate() {
                    merged_rows[pt_i].extend(row);
                }
            }
            None => {
                window_bands.push(fallback_nb);
                for k in 0..fallback_nb {
                    merged_names.push(format!("t{}_b{}", w_idx + 1, k + 1));
                }
                for row in &mut merged_rows {
                    row.resize(row.len() + fallback_nb, f64::NAN);
                }
            }
        }
    }

    let (rewritten, _, _) =
        crate::stac::rewrite_temporal_window_expr(expr_raw, &window_bands, None)?;
    let mat = SampledPointMatrix {
        band_names: merged_names.clone(),
        band_descriptions: merged_names,
        rows: merged_rows,
        blocks_fetched: 0,
        in_bounds_points: n_pts,
    };
    let out_mat = apply_batch_expression(mat, Some(&rewritten))?;
    Ok((out_mat, used_assets))
}

pub(super) async fn handle_temporal_mosaic_points(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    catalog: &dyn SceneCatalog,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str, Vec<String>), EngineError> {
    let windows = parse_window_specs(pq)?;
    let (raw_coords, body_crs) = parse_points_body(body_bytes)?;
    let cfg = crate::config::Config::global();
    let eff_crs = pq.coord_crs.as_ref().or(body_crs.as_ref());
    let lonlat_pts = normalize_batch_coords(&raw_coords, eff_crs, cfg.max_batch_points)?;
    let (matrix, used) = sample_temporal_mosaic_matrix(
        engine,
        pq,
        catalog,
        &windows,
        &lonlat_pts,
        pq.resample,
        None,
    )
    .await?;
    let body = build_points_response_json(&raw_coords, &matrix);
    Ok((Bytes::from(body.to_string()), "application/json", used))
}

pub(super) async fn handle_temporal_mosaic_profile(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    catalog: &dyn SceneCatalog,
    raw_query: &str,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str, Vec<String>), EngineError> {
    let windows = parse_window_specs(pq)?;
    let resample_explicit = pq
        .keys
        .iter()
        .any(|k| matches!(k.as_str(), "resample" | "resampling"));
    let params = parse_profile_params(raw_query, pq.resample, resample_explicit)?;
    let (raw_parts, is_multi, body_crs) = parse_profile_body(body_bytes)?;
    let eff_crs = pq.coord_crs.as_ref().or(body_crs.as_ref());
    let norm_parts = normalize_profile_parts(&raw_parts, eff_crs)?;

    let (prof, ds_m) = match params.sampling {
        ProfileSampling::NativeGrid => {
            let mut mx_min = f64::INFINITY;
            let mut my_min = f64::INFINITY;
            let mut mx_max = f64::NEG_INFINITY;
            let mut my_max = f64::NEG_INFINITY;
            for part in &norm_parts {
                for &(lon, lat) in part {
                    let (mx, my) = cogzilla_proj::mercator::lonlat_deg_to_mercator(lon, lat);
                    if mx.is_finite() && my.is_finite() {
                        mx_min = mx_min.min(mx);
                        my_min = my_min.min(my);
                        mx_max = mx_max.max(mx);
                        my_max = my_max.max(my);
                    }
                }
            }
            let candidates = if mx_min.is_finite() {
                catalog
                    .query_bbox_3857_in_datetime_async(
                        mx_min,
                        my_min,
                        mx_max,
                        my_max,
                        &windows[0].1,
                        None,
                    )
                    .await?
            } else {
                Vec::new()
            };
            let first_url = candidates.first().ok_or_else(|| {
                EngineError::NotFound("profile transect is completely outside mosaic bounds".into())
            })?;
            let cog = engine
                .store
                .open_uri(first_url)
                .await
                .map_err(|e| crate::engine::asset_fetch_error(first_url, e))?;
            let crs = engine.get_or_build_crs(&cog)?;
            let ifd0 = cog.index.full_res();
            let p = discretize_native_profile(
                &norm_parts,
                is_multi,
                &crs,
                &ifd0.pixel_to_crs,
                ifd0.width,
                ifd0.height,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            (p, None)
        }
        sampling => {
            let p = discretize_geodesic_profile(
                &norm_parts,
                is_multi,
                &sampling,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            let step = p.avg_step_m();
            (p, Some(step))
        }
    };

    let (matrix, used) = sample_temporal_mosaic_matrix(
        engine,
        pq,
        catalog,
        &windows,
        &prof.lonlat_pts,
        params.resample,
        ds_m,
    )
    .await?;
    let body = build_profile_response_json(&prof, &matrix)?;
    Ok((Bytes::from(body.to_string()), "application/json", used))
}
