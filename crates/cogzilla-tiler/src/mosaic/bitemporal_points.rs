//! Multi-window temporal mosaic point, batch-points, and transect profile sampling over
//! [`TilerContext`] and [`SceneCatalog`].

use std::collections::{HashMap, HashSet};

use cogzilla_catalog::catalog::SceneCatalog;
use cogzilla_kernel::pixel_selection::{Fold, Selection};
use cogzilla_kernel::ResampleMode;
use cogzilla_proj::mercator::lonlat_deg_to_mercator;
use serde_json::{Value, json};

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::{TilerError, asset_fetch_error};
use crate::mosaic::bitemporal::{
    TemporalWindow, check_windows_availability, query_catalog_windows,
};
use crate::ortho::OrthoOptions;
use crate::point_batch::{SampledPointMatrix, sample_cog_points_at_ifd};
use crate::profile::{
    DiscretizedProfile, MAX_PROFILE_OUTPUT_SAMPLES, ProfileSampling, discretize_geodesic_profile,
    discretize_native_profile, select_cog_profile_ifd,
};
use crate::stac::item::{
    EpochFootprintMode, inspect_temporal_window_expr, rewrite_temporal_window_expr,
};
use crate::stac::server_helpers::expression_parts;
use crate::stac::server_ops::query_cog_point_json;

/// Evaluate a single point across 2..=4 temporal windows and evaluate `expr_raw`.
#[allow(clippy::too_many_arguments)]
pub async fn query_temporal_mosaic_point_native<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    catalog: &dyn SceneCatalog,
    windows: &[TemporalWindow],
    expr_raw: &str,
    (x, y): (f64, f64),
    (lon, lat): (f64, f64),
    (mx, my): (f64, f64),
    bidx: &[u16],
    unscale: bool,
    nodata: Option<f64>,
    quality_expr: Option<&str>,
) -> Result<(Value, Vec<String>), TilerError> {
    let (mode, referenced_epochs) = inspect_temporal_window_expr(expr_raw, windows.len())?;
    let eps = 1e-6;
    let window_urls =
        query_catalog_windows(catalog, windows, [mx - eps, my - eps, mx + eps, my + eps], None)
            .await?;
    check_windows_availability(&window_urls, &referenced_epochs, mode, || TilerError::NoContent)?;

    let mut per_win_vals: Vec<Option<Vec<f64>>> = Vec::with_capacity(windows.len());
    let mut used_assets = Vec::new();
    let mut ref_bands = None;
    let default_ortho = OrthoOptions::default();

    for (w_idx, win) in windows.iter().enumerate() {
        let method = win.selection;
        let urls = &window_urls[w_idx][..window_urls[w_idx].len().min(64)];
        if urls.is_empty() {
            per_win_vals.push(None);
            continue;
        }
        let mut fold: Option<Fold<f64>> = None;
        let mut raw_nb_opt: Option<usize> = None;
        let mut any_hit = false;

        for u in urls {
            let cog = match ctx
                .open_cog(u)
                .await
                .map(|c| ctx.store.with_nodata(&c, nodata))
            {
                Ok(c) => c,
                Err(e) if e.is_fatal() => return Err(e),
                Err(_) => continue,
            };
            let pt = match query_cog_point_json(ctx, &cog, lon, lat, unscale, None, &default_ortho)
                .await
            {
                Ok(p) => p,
                Err(TilerError::NotFound(_)) => continue,
                Err(e) => return Err(e),
            };
            let vals_all: Vec<f64> = pt["values"]
                .as_array()
                .map(|arr| arr.iter().map(|v| v.as_f64().unwrap_or(f64::NAN)).collect())
                .unwrap_or_default();
            let sel_vals: Vec<f64> = if bidx.is_empty() {
                vals_all
            } else {
                let mut out = Vec::with_capacity(bidx.len());
                for &b in bidx {
                    if b == 0 || b as usize > vals_all.len() {
                        return Err(TilerError::BadRequest(format!(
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
                        return Err(TilerError::BadRequest(
                            "lastbandlow/lastbandhigh pixel_selection requires at least 2 bands"
                                .into(),
                        ));
                    }
                    raw_nb_opt = Some(nb);
                    let mut nf = Fold::<f64>::new(method, nb, 1, false);
                    if let Some(nd) = nodata {
                        nf = nf.absent_as(nd);
                    }
                    if let Some(qe) = quality_expr {
                        nf = nf
                            .with_quality_expr(Some(qe))
                            .map_err(crate::mosaic::engine::catalog_err_to_tiler)?;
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
        return Err(TilerError::NoContent);
    }
    let fallback_nb = ref_bands
        .unwrap_or(if bidx.is_empty() { 1 } else { bidx.len() })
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
    let (rewritten, _, _) = rewrite_temporal_window_expr(expr_raw, &window_bands, None)?;
    let prog = cogzilla_kernel::point_expr::Program::parse(&rewritten, stacked_row.len())
        .map_err(TilerError::BadRequest)?;
    let n_parts = prog.len();
    let orig_parts: Vec<String> = expression_parts(expr_raw).map(str::to_string).collect();
    let mut out_json = Vec::with_capacity(n_parts);
    let mut band_names = Vec::with_capacity(n_parts);
    for p in 0..n_parts {
        let val = prog.eval(p, &stacked_row);
        out_json.push(if val.is_finite() { Value::from(val) } else { Value::Null });
        band_names.push(format!("b{}", p + 1));
    }
    if out_json.iter().all(Value::is_null) && mode == EpochFootprintMode::Intersection {
        return Err(TilerError::NoContent);
    }
    Ok((
        json!({
            "coordinates": [x, y],
            "values": out_json,
            "band_names": band_names,
            "band_descriptions": orig_parts,
        }),
        used_assets,
    ))
}

/// Sample a batch of WGS84 points across 2..=4 temporal windows, returning the stacked
/// [`SampledPointMatrix`], rewritten expression string, and used asset labels.
#[allow(clippy::too_many_arguments)]
pub async fn sample_temporal_mosaic_matrix_native<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    catalog: &dyn SceneCatalog,
    windows: &[TemporalWindow],
    expr_raw: &str,
    lonlat_pts: &[(f64, f64)],
    bidx: &[u16],
    resample: ResampleMode,
    unscale: bool,
    nodata: Option<f64>,
    quality_expr: Option<&str>,
    max_batch_blocks: usize,
    ds_m: Option<f64>,
) -> Result<(SampledPointMatrix, String, Vec<String>), TilerError> {
    let (mode, referenced_epochs) = inspect_temporal_window_expr(expr_raw, windows.len())?;
    let n_pts = lonlat_pts.len();
    let eps = 1e-6;
    type WindowSampleMatrix = (Vec<String>, Vec<Vec<f64>>);
    let mut per_window_mats: Vec<Option<WindowSampleMatrix>> =
        Vec::with_capacity(windows.len());
    let mut used_assets = Vec::new();
    let mut ref_nb: Option<usize> = None;

    for (w_idx, win) in windows.iter().enumerate() {
        let method = win.selection;
        let mut point_scene_order: Vec<Vec<String>> = vec![Vec::new(); n_pts];
        let mut asset_point_indices: HashMap<String, Vec<usize>> = HashMap::new();
        let mut ordered_assets: Vec<String> = Vec::new();
        let mut seen_assets: HashSet<String> = HashSet::new();

        for (pt_i, &(lon, lat)) in lonlat_pts.iter().enumerate() {
            let (mx, my) = lonlat_deg_to_mercator(lon, lat);
            let urls = catalog
                .query_bbox_3857_in_datetime_async(mx - eps, my - eps, mx + eps, my + eps, &win.range, None)
                .await
                .map_err(crate::mosaic::engine::catalog_err_to_tiler)?;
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
            let cog = match ctx
                .open_cog(&asset_url)
                .await
                .map(|c| ctx.store.with_nodata(&c, nodata))
            {
                Ok(c) => c,
                Err(e) if e.is_fatal() => return Err(e),
                Err(_) => continue,
            };
            let ifd_idx = match ds_m {
                Some(d) if d > 0.0 => {
                    let crs = ctx.get_or_build_crs(&cog)?;
                    select_cog_profile_ifd(&cog, &crs, d)
                }
                _ => 0,
            };
            let mat = sample_cog_points_at_ifd(
                ctx,
                &cog,
                ifd_idx,
                &sub_pts,
                (!bidx.is_empty()).then_some(bidx),
                resample,
                unscale,
                None,
                max_batch_blocks,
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
            return Err(TilerError::BadRequest(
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
            let mut fold = Fold::<f64>::new(method, raw_nb, 1, false);
            if let Some(nd) = nodata {
                fold = fold.absent_as(nd);
            }
            if let Some(qe) = quality_expr {
                fold = fold
                    .with_quality_expr(Some(qe))
                    .map_err(crate::mosaic::engine::catalog_err_to_tiler)?;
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
            let out_nb = if method == Selection::Count {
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
    if (mode == EpochFootprintMode::Intersection && any_missing) || all_missing {
        return Err(TilerError::NotFound(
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

    let (rewritten, _, _) = rewrite_temporal_window_expr(expr_raw, &window_bands, None)?;
    let mat = SampledPointMatrix {
        band_names: merged_names.clone(),
        band_descriptions: merged_names,
        rows: merged_rows,
        blocks_fetched: 0,
        in_bounds_points: n_pts,
    };
    Ok((mat, rewritten, used_assets))
}

/// Discretize a profile transect for a multi-window temporal mosaic (native grid or geodesic).
pub async fn discretize_temporal_profile_native<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    catalog: &dyn SceneCatalog,
    first_window: &TemporalWindow,
    norm_parts: &[Vec<(f64, f64)>],
    is_multi: bool,
    sampling: ProfileSampling,
) -> Result<(DiscretizedProfile, Option<f64>), TilerError> {
    match sampling {
        ProfileSampling::NativeGrid => {
            let mut mx_min = f64::INFINITY;
            let mut my_min = f64::INFINITY;
            let mut mx_max = f64::NEG_INFINITY;
            let mut my_max = f64::NEG_INFINITY;
            for part in norm_parts {
                for &(lon, lat) in part {
                    let (mx, my) = lonlat_deg_to_mercator(lon, lat);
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
                        &first_window.range,
                        None,
                    )
                    .await
                    .map_err(crate::mosaic::engine::catalog_err_to_tiler)?
            } else {
                Vec::new()
            };
            let first_url = candidates.first().ok_or_else(|| {
                TilerError::NotFound("profile transect is completely outside mosaic bounds".into())
            })?;
            let cog = ctx
                .open_cog(first_url)
                .await
                .map_err(|e| match e {
                    TilerError::Io(io_err) => asset_fetch_error(first_url, io_err),
                    other => other,
                })?;
            let crs = ctx.get_or_build_crs(&cog)?;
            let ifd0 = cog.index.full_res();
            let p = discretize_native_profile(
                norm_parts,
                is_multi,
                &crs,
                &ifd0.pixel_to_crs,
                ifd0.width,
                ifd0.height,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            Ok((p, None))
        }
        sampling => {
            let p = discretize_geodesic_profile(
                norm_parts,
                is_multi,
                &sampling,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            let step = p.avg_step_m();
            Ok((p, Some(step)))
        }
    }
}
