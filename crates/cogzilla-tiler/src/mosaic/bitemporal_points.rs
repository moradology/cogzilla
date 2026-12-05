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
use crate::mosaic::fold::SceneErrorTracker;
use crate::mosaic::bitemporal::{
    TemporalWindow, check_windows_availability, query_catalog_window_with_assets_wgs84,
    query_catalog_windows_with_assets_wgs84, validate_temporal_assets, validate_window_quality_expr,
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

/// Evaluate a single point across 2..=4 temporal windows and evaluate `expr_raw`, returning
/// `(point_json, used_assets, failed_assets)`.
#[allow(clippy::too_many_arguments)]
pub async fn query_temporal_mosaic_point_native<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    catalog: &dyn SceneCatalog,
    windows: &[TemporalWindow],
    assets: &[String],
    expr_raw: &str,
    (x, y): (f64, f64),
    (lon, lat): (f64, f64),
    (mx, my): (f64, f64),
    bidx: &[u16],
    unscale: bool,
    nodata: Option<f64>,
    quality_expr: Option<&str>,
) -> Result<(Value, Vec<String>, Vec<String>), TilerError> {
    validate_temporal_assets(assets)?;
    let (mode, referenced_epochs) = inspect_temporal_window_expr(expr_raw, windows.len())?;
    validate_window_quality_expr(windows.iter().map(|w| w.selection), quality_expr)?;
    let eps = 1e-6;
    let window_urls = query_catalog_windows_with_assets_wgs84(
        catalog,
        windows,
        [mx - eps, my - eps, mx + eps, my + eps],
        Some([lon, lat, lon, lat]),
        None,
        assets,
    )
    .await?;
    check_windows_availability(&window_urls, &referenced_epochs, mode, || TilerError::NoContent)?;

    let mut per_win_vals: Vec<Option<Vec<f64>>> = Vec::with_capacity(windows.len());
    let mut used_assets = Vec::new();
    let mut failed_assets = Vec::new();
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
        let mut tracker = SceneErrorTracker::default();

        for u in urls {
            let scene = std::slice::from_ref(u);
            let cog = match ctx
                .open_cog(u)
                .await
                .map(|c| ctx.store.with_nodata(&c, nodata))
            {
                Ok(c) => c,
                Err(e) => {
                    tracker.record_open_error(scene, e, true, false)?;
                    continue;
                }
            };
            let sampled =
                query_cog_point_json(ctx, &cog, lon, lat, unscale, None, &default_ortho).await;
            let Some(pt) = tracker.observe_render(sampled, scene, true)? else {
                continue;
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
                    let win_qe = quality_expr.filter(|_| method.accepts_quality_expr());
                    let mut nf = Fold::<f64>::try_new(method, nb, 1, win_qe)
                        .map_err(crate::mosaic::engine::catalog_err_to_tiler)?;
                    if let Some(nd) = nodata {
                        nf = nf.absent_as(nd);
                    }
                    fold.insert(nf)
                }
            };
            if raw_nb_opt == Some(nb) {
                any_hit = true;
                used_assets.push(format!("t{}:{u}", w_idx + 1));
                f.add(sel_vals.into_iter(), false);
                if f.is_done() {
                    break;
                }
            }
        }
        if !tracker.rendered_any
            && let Some(err) = tracker.last_err
        {
            return Err(err);
        }
        failed_assets.extend(tracker.failed_assets.iter().map(|u| format!("t{}:{u}", w_idx + 1)));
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
        failed_assets,
    ))
}

/// Sample a batch of WGS84 points across 2..=4 temporal windows, returning the stacked
/// [`SampledPointMatrix`], rewritten expression string, used asset labels, and labels of assets
/// skipped as unreadable.
#[allow(clippy::too_many_arguments)]
pub async fn sample_temporal_mosaic_matrix_native<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    catalog: &dyn SceneCatalog,
    windows: &[TemporalWindow],
    assets: &[String],
    expr_raw: &str,
    lonlat_pts: &[(f64, f64)],
    bidx: &[u16],
    resample: ResampleMode,
    unscale: bool,
    nodata: Option<f64>,
    quality_expr: Option<&str>,
    max_batch_blocks: usize,
    ds_m: Option<f64>,
) -> Result<(SampledPointMatrix, String, Vec<String>, Vec<String>), TilerError> {
    validate_temporal_assets(assets)?;
    let (mode, referenced_epochs) = inspect_temporal_window_expr(expr_raw, windows.len())?;
    validate_window_quality_expr(windows.iter().map(|w| w.selection), quality_expr)?;
    let n_pts = lonlat_pts.len();
    let eps = 1e-6;
    type WindowSampleMatrix = (Vec<String>, Vec<Vec<f64>>);
    let mut per_window_mats: Vec<Option<WindowSampleMatrix>> =
        Vec::with_capacity(windows.len());
    let mut used_assets = Vec::new();
    let mut failed_assets = Vec::new();
    let mut ref_nb: Option<usize> = None;

    for (w_idx, win) in windows.iter().enumerate() {
        let method = win.selection;
        let mut point_scene_order: Vec<Vec<String>> = vec![Vec::new(); n_pts];
        let mut asset_point_indices: HashMap<String, Vec<usize>> = HashMap::new();
        let mut ordered_assets: Vec<String> = Vec::new();
        let mut seen_assets: HashSet<String> = HashSet::new();

        for (pt_i, &(lon, lat)) in lonlat_pts.iter().enumerate() {
            let (mx, my) = lonlat_deg_to_mercator(lon, lat);
            let urls = query_catalog_window_with_assets_wgs84(
                catalog,
                win,
                [mx - eps, my - eps, mx + eps, my + eps],
                Some([lon, lat, lon, lat]),
                None,
                assets,
            )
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
        let mut tracker = SceneErrorTracker::default();
        for asset_url in ordered_assets {
            let pt_idxs = &asset_point_indices[&asset_url];
            let sub_pts: Vec<(f64, f64)> = pt_idxs.iter().map(|&i| lonlat_pts[i]).collect();
            let cog = match ctx
                .open_cog(&asset_url)
                .await
                .map(|c| ctx.store.with_nodata(&c, nodata))
            {
                Ok(c) => c,
                Err(e) => {
                    tracker.record_open_error(std::slice::from_ref(&asset_url), e, true, false)?;
                    continue;
                }
            };
            let ifd_idx = match ds_m {
                Some(d) if d > 0.0 => {
                    let crs = ctx.get_or_build_crs(&cog)?;
                    select_cog_profile_ifd(&cog, &crs, d)
                }
                _ => 0,
            };
            let sampled = sample_cog_points_at_ifd(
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
            .await;
            let Some(mat) =
                tracker.observe_render(sampled, std::slice::from_ref(&asset_url), true)?
            else {
                continue;
            };
            if ref_names.is_none() {
                ref_names = Some(mat.band_names.clone());
            }
            used_assets.push(format!("t{}:{asset_url}", w_idx + 1));
            asset_samples.insert(asset_url, mat);
        }
        if ref_names.is_none()
            && let Some(err) = tracker.last_err
        {
            return Err(err);
        }
        failed_assets.extend(tracker.failed_assets.iter().map(|u| format!("t{}:{u}", w_idx + 1)));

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

        let win_qe = quality_expr.filter(|_| method.accepts_quality_expr());
        let mut out_rows = Vec::with_capacity(n_pts);
        for (pt_i, scene_urls) in point_scene_order.iter().enumerate() {
            let mut fold = Fold::<f64>::try_new(method, raw_nb, 1, win_qe)
                .map_err(crate::mosaic::engine::catalog_err_to_tiler)?;
            if let Some(nd) = nodata {
                fold = fold.absent_as(nd);
            }
            for url in scene_urls {
                if let Some(mat) = asset_samples.get(url)
                    && let Some(&local_i) = scene_local_pos.get(url).and_then(|m| m.get(&pt_i))
                {
                    let row = &mat.rows[local_i];
                    if row.len() == raw_nb {
                        fold.add(row.iter().copied(), false);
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
    Ok((mat, rewritten, used_assets, failed_assets))
}

/// Discretize a profile transect for a multi-window temporal mosaic (native grid or geodesic).
pub async fn discretize_temporal_profile_native<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    catalog: &dyn SceneCatalog,
    first_window: &TemporalWindow,
    assets: &[String],
    norm_parts: &[Vec<(f64, f64)>],
    is_multi: bool,
    sampling: ProfileSampling,
) -> Result<(DiscretizedProfile, Option<f64>), TilerError> {
    validate_temporal_assets(assets)?;
    match sampling {
        ProfileSampling::NativeGrid => {
            let mut mx_min = f64::INFINITY;
            let mut my_min = f64::INFINITY;
            let mut mx_max = f64::NEG_INFINITY;
            let mut my_max = f64::NEG_INFINITY;
            let mut lon_min = f64::INFINITY;
            let mut lat_min = f64::INFINITY;
            let mut lon_max = f64::NEG_INFINITY;
            let mut lat_max = f64::NEG_INFINITY;
            for part in norm_parts {
                for &(lon, lat) in part {
                    if lon.is_finite() && lat.is_finite() {
                        lon_min = lon_min.min(lon);
                        lat_min = lat_min.min(lat);
                        lon_max = lon_max.max(lon);
                        lat_max = lat_max.max(lat);
                    }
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
                let wgs = (lon_min.is_finite() && lat_min.is_finite())
                    .then_some([lon_min, lat_min, lon_max, lat_max]);
                query_catalog_window_with_assets_wgs84(
                    catalog,
                    first_window,
                    [mx_min, my_min, mx_max, my_max],
                    wgs,
                    None,
                    assets,
                )
                .await?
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::pin::Pin;

    use cogzilla_catalog::CatalogError;
    use cogzilla_catalog::catalog::{DatetimeRange, wgs84_bbox_to_3857};
    use cogzilla_catalog::coverage::SampleGrid;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_tiff::geotiff::{
        GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, write_geotiff,
    };

    #[derive(Clone)]
    struct TimedScene {
        uri: String,
        bbox_3857: [f64; 4],
        ts_ns: i128,
    }

    struct TemporalPointCatalog {
        scenes: Vec<TimedScene>,
    }

    impl TemporalPointCatalog {
        fn new(scenes: Vec<TimedScene>) -> Self {
            Self { scenes }
        }
    }

    impl SceneCatalog for TemporalPointCatalog {
        fn len(&self) -> usize {
            self.scenes.len()
        }

        fn query_bbox_3857(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Vec<String> {
            self.scenes
                .iter()
                .filter(|s| {
                    s.bbox_3857[0] <= max_x
                        && s.bbox_3857[2] >= min_x
                        && s.bbox_3857[1] <= max_y
                        && s.bbox_3857[3] >= min_y
                })
                .map(|s| s.uri.clone())
                .collect()
        }

        fn query_bbox_3857_in_datetime_async<'a>(
            &'a self,
            min_x: f64,
            min_y: f64,
            max_x: f64,
            max_y: f64,
            range: &'a DatetimeRange,
            _grid: Option<SampleGrid>,
        ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, CatalogError>> + Send + 'a>> {
            let matched: Vec<String> = self
                .scenes
                .iter()
                .filter(|s| {
                    s.bbox_3857[0] <= max_x
                        && s.bbox_3857[2] >= min_x
                        && s.bbox_3857[1] <= max_y
                        && s.bbox_3857[3] >= min_y
                        && range.intersects((s.ts_ns, s.ts_ns))
                })
                .map(|s| s.uri.clone())
                .collect();
            Box::pin(async move { Ok(matched) })
        }
    }

    fn make_window(raw_dt: &str, selection: Selection) -> TemporalWindow {
        TemporalWindow {
            datetime: raw_dt.to_string(),
            range: DatetimeRange::parse(raw_dt).expect("valid datetime range"),
            selection,
        }
    }

    fn ts_ns(iso: &str) -> i128 {
        DatetimeRange::parse(iso)
            .expect("valid iso timestamp")
            .start_ns
            .expect("start_ns")
    }

    fn make_const_wgs84_cog(
        width: u32,
        height: u32,
        bbox: [f64; 4],
        band_vals: &[f32],
        nodata: Option<f32>,
    ) -> Vec<u8> {
        let nodata_str = nodata.map(|v| format!("{v}"));
        let spec = GeoTiffSpec {
            width,
            height,
            bands: band_vals.len() as u16,
            sample: GeoTiffSample::F32,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata: nodata_str.as_deref(),
            bbox,
            epsg: 4326,
        };
        write_geotiff(&spec, |buf| {
            for _ in 0..(width * height) {
                for &v in band_vals {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
        })
        .to_vec()
    }

    #[tokio::test]
    async fn query_temporal_mosaic_point_two_window_diff_and_multipart() {
        let bbox = [-10.0, 40.0, -9.0, 41.0];
        let bbox_3857 = wgs84_bbox_to_3857(bbox);
        let store = MemoryByteStore::new();
        let u1 = "mem://bitemp_pts/pt_t1.tif";
        let u2 = "mem://bitemp_pts/pt_t2.tif";
        store.insert(u1, make_const_wgs84_cog(8, 8, bbox, &[20.0, 40.0], None));
        store.insert(u2, make_const_wgs84_cog(8, 8, bbox, &[70.0, 100.0], None));
        let ctx = TilerContext::new(store, 16 * 1024 * 1024);

        let cat = TemporalPointCatalog::new(vec![
            TimedScene {
                uri: u1.into(),
                bbox_3857,
                ts_ns: ts_ns("2024-01-15T00:00:00Z"),
            },
            TimedScene {
                uri: u2.into(),
                bbox_3857,
                ts_ns: ts_ns("2024-07-15T00:00:00Z"),
            },
        ]);
        let windows = vec![
            make_window("2024-01", Selection::First),
            make_window("2024-07", Selection::First),
        ];

        let (lon, lat) = (-9.5, 40.5);
        let (mx, my) = lonlat_deg_to_mercator(lon, lat);
        let (val, assets, _) = query_temporal_mosaic_point_native(
            &ctx,
            &cat,
            &windows,
            &[],
            "t2_b1 - t1_b1; t2_b2 - t1_b2",
            (lon, lat),
            (lon, lat),
            (mx, my),
            &[],
            false,
            None,
            None,
        )
        .await
        .expect("point query succeeds");

        assert_eq!(val["coordinates"], json!([lon, lat]));
        assert_eq!(val["values"], json!([50.0, 60.0]));
        assert_eq!(val["band_names"], json!(["b1", "b2"]));
        assert_eq!(
            val["band_descriptions"],
            json!(["t2_b1 - t1_b1", "t2_b2 - t1_b2"])
        );
        assert_eq!(assets, vec![format!("t1:{u1}"), format!("t2:{u2}")]);

        // Subsetting with bidx = &[2] maps band 2 of each window to t1_b1 / t2_b1.
        let (val_sub, _, _) = query_temporal_mosaic_point_native(
            &ctx,
            &cat,
            &windows,
            &[],
            "t2_b1 - t1_b1",
            (lon, lat),
            (lon, lat),
            (mx, my),
            &[2],
            false,
            None,
            None,
        )
        .await
        .expect("bidx subsetting succeeds");
        assert_eq!(val_sub["values"], json!([60.0]));

        // Out-of-range bidx returns BadRequest.
        let err = query_temporal_mosaic_point_native(
            &ctx,
            &cat,
            &windows,
            &[],
            "t2_b1 - t1_b1",
            (lon, lat),
            (lon, lat),
            (mx, my),
            &[3],
            false,
            None,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));
    }

    #[tokio::test]
    async fn query_temporal_mosaic_point_selection_modes_union_and_errors() {
        let bbox = [-10.0, 40.0, -9.0, 41.0];
        let bbox_3857 = wgs84_bbox_to_3857(bbox);
        let store = MemoryByteStore::new();
        let u1a = "mem://bitemp_pts/sel_t1a.tif";
        let u1b = "mem://bitemp_pts/sel_t1b.tif";
        let u2_nd = "mem://bitemp_pts/sel_t2_nd.tif";
        store.insert(u1a, make_const_wgs84_cog(4, 4, bbox, &[10.0], None));
        store.insert(u1b, make_const_wgs84_cog(4, 4, bbox, &[30.0], None));
        store.insert(u2_nd, make_const_wgs84_cog(4, 4, bbox, &[-9999.0], Some(-9999.0)));
        let ctx = TilerContext::new(store, 16 * 1024 * 1024);

        let cat_t1_only = TemporalPointCatalog::new(vec![
            TimedScene {
                uri: u1a.into(),
                bbox_3857,
                ts_ns: ts_ns("2024-01-10T00:00:00Z"),
            },
            TimedScene {
                uri: u1b.into(),
                bbox_3857,
                ts_ns: ts_ns("2024-01-20T00:00:00Z"),
            },
        ]);
        let windows_mean = vec![
            make_window("2024-01", Selection::Mean),
            make_window("2024-07", Selection::First),
        ];

        let (lon, lat) = (-9.5, 40.5);
        let (mx, my) = lonlat_deg_to_mercator(lon, lat);

        // 1. Intersection mode with missing window 2 -> NoContent.
        let err = query_temporal_mosaic_point_native(
            &ctx,
            &cat_t1_only,
            &windows_mean,
            &[],
            "t2_b1 - t1_b1",
            (lon, lat),
            (lon, lat),
            (mx, my),
            &[],
            false,
            None,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::NoContent));

        // 2. Union mode with missing window 2 -> evaluates mean(10, 30) = 20 via fallback branch.
        let (val_union, _, _) = query_temporal_mosaic_point_native(
            &ctx,
            &cat_t1_only,
            &windows_mean,
            &[],
            "where(isfinite(t2_b1), t2_b1, t1_b1)",
            (lon, lat),
            (lon, lat),
            (mx, my),
            &[],
            false,
            None,
            None,
        )
        .await
        .expect("union mode succeeds with one empty window");
        assert_eq!(val_union["values"], json!([20.0]));

        // 3. LastBandHigh on 1-band dataset -> BadRequest.
        let windows_last = vec![
            make_window("2024-01", Selection::LastBandHigh),
            make_window("2024-07", Selection::First),
        ];
        let err = query_temporal_mosaic_point_native(
            &ctx,
            &cat_t1_only,
            &windows_last,
            &[],
            "where(isfinite(t2_b1), t2_b1, t1_b1)",
            (lon, lat),
            (lon, lat),
            (mx, my),
            &[],
            false,
            None,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));

        // 4. Intersection mode where window 2 is all nodata -> output is null -> NoContent.
        let cat_with_nd = TemporalPointCatalog::new(vec![
            TimedScene {
                uri: u1a.into(),
                bbox_3857,
                ts_ns: ts_ns("2024-01-10T00:00:00Z"),
            },
            TimedScene {
                uri: u2_nd.into(),
                bbox_3857,
                ts_ns: ts_ns("2024-07-10T00:00:00Z"),
            },
        ]);
        let windows_first = vec![
            make_window("2024-01", Selection::First),
            make_window("2024-07", Selection::First),
        ];
        let err = query_temporal_mosaic_point_native(
            &ctx,
            &cat_with_nd,
            &windows_first,
            &[],
            "t2_b1 - t1_b1",
            (lon, lat),
            (lon, lat),
            (mx, my),
            &[],
            false,
            Some(-9999.0),
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::NoContent));
    }

    #[tokio::test]
    async fn sample_temporal_mosaic_matrix_batch_mean_count_lastband_and_union() {
        let bbox = [-10.0, 40.0, -9.0, 41.0];
        let bbox_3857 = wgs84_bbox_to_3857(bbox);
        let store = MemoryByteStore::new();
        let u1a = "mem://bitemp_pts/mat_t1a.tif";
        let u1b = "mem://bitemp_pts/mat_t1b.tif";
        let u2a = "mem://bitemp_pts/mat_t2a.tif";
        let u2b = "mem://bitemp_pts/mat_t2b.tif";
        // 2-band COGs: band 1 = value, band 2 = quality/weight
        store.insert(u1a, make_const_wgs84_cog(8, 8, bbox, &[10.0, 1.0], None));
        store.insert(u1b, make_const_wgs84_cog(8, 8, bbox, &[30.0, 5.0], None));
        store.insert(u2a, make_const_wgs84_cog(8, 8, bbox, &[50.0, 2.0], None));
        store.insert(u2b, make_const_wgs84_cog(8, 8, bbox, &[90.0, 9.0], None));
        let ctx = TilerContext::new(store, 16 * 1024 * 1024);

        let cat = TemporalPointCatalog::new(vec![
            TimedScene {
                uri: u1a.into(),
                bbox_3857,
                ts_ns: ts_ns("2024-01-10T00:00:00Z"),
            },
            TimedScene {
                uri: u1b.into(),
                bbox_3857,
                ts_ns: ts_ns("2024-01-20T00:00:00Z"),
            },
            TimedScene {
                uri: u2a.into(),
                bbox_3857,
                ts_ns: ts_ns("2024-07-10T00:00:00Z"),
            },
            TimedScene {
                uri: u2b.into(),
                bbox_3857,
                ts_ns: ts_ns("2024-07-20T00:00:00Z"),
            },
        ]);

        let pts = [(-9.75, 40.25), (-9.25, 40.75)];

        // 1. Window 1: Mean (2 bands), Window 2: LastBandHigh (strips last band -> 1 band, picks 90.0)
        let windows = vec![
            make_window("2024-01", Selection::Mean),
            make_window("2024-07", Selection::LastBandHigh),
        ];
        let (mat, rewritten, assets, _) = sample_temporal_mosaic_matrix_native(
            &ctx,
            &cat,
            &windows,
            &[],
            "t2_b1 - t1_b1",
            &pts,
            &[],
            ResampleMode::Nearest,
            false,
            None,
            None,
            64,
            Some(500.0),
        )
        .await
        .expect("matrix sampling succeeds");

        assert_eq!(mat.band_names, vec!["t1_b1", "t1_b2", "t2_b1"]);
        assert_eq!(mat.rows.len(), 2);
        assert_eq!(rewritten, "b3 - b1");
        assert_eq!(assets.len(), 4);
        for row in &mat.rows {
            assert!((row[0] - 20.0).abs() < 1e-6);
            assert!((row[1] - 3.0).abs() < 1e-6);
            assert!((row[2] - 90.0).abs() < 1e-6);
        }

        // 2. Selection::Count yields 1 band per window (count = 2 scenes).
        let windows_count = vec![
            make_window("2024-01", Selection::Count),
            make_window("2024-07", Selection::Count),
        ];
        let (mat_cnt, _, _, _) = sample_temporal_mosaic_matrix_native(
            &ctx,
            &cat,
            &windows_count,
            &[],
            "t2_b1 + t1_b1",
            &pts,
            &[1],
            ResampleMode::Nearest,
            false,
            None,
            None,
            64,
            None,
        )
        .await
        .expect("count matrix sampling succeeds");
        assert_eq!(mat_cnt.band_names, vec!["t1_b1", "t2_b1"]);
        for row in &mat_cnt.rows {
            assert_eq!(row, &[2.0, 2.0]);
        }

        // 3. LastBandHigh with bidx=&[1] (only 1 band) -> BadRequest.
        let err = sample_temporal_mosaic_matrix_native(
            &ctx,
            &cat,
            &windows,
            &[],
            "t2_b1 - t1_b1",
            &pts,
            &[1],
            ResampleMode::Nearest,
            false,
            None,
            None,
            64,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));

        // 4. Intersection mode with missing window 2 -> NotFound; Union mode fills NaN.
        let cat_t1_only = TemporalPointCatalog::new(vec![TimedScene {
            uri: u1a.into(),
            bbox_3857,
            ts_ns: ts_ns("2024-01-10T00:00:00Z"),
        }]);
        let windows_first = vec![
            make_window("2024-01", Selection::First),
            make_window("2024-07", Selection::First),
        ];
        let err = sample_temporal_mosaic_matrix_native(
            &ctx,
            &cat_t1_only,
            &windows_first,
            &[],
            "t2_b1 - t1_b1",
            &pts,
            &[1],
            ResampleMode::Nearest,
            false,
            None,
            None,
            64,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::NotFound(_)));

        let (mat_union, _, _, _) = sample_temporal_mosaic_matrix_native(
            &ctx,
            &cat_t1_only,
            &windows_first,
            &[],
            "where(isfinite(t2_b1), t2_b1, t1_b1)",
            &pts,
            &[1],
            ResampleMode::Nearest,
            false,
            None,
            None,
            64,
            None,
        )
        .await
        .expect("union matrix sampling succeeds with empty window");
        assert_eq!(mat_union.band_names, vec!["t1_b1", "t2_b1"]);
        for row in &mat_union.rows {
            assert!((row[0] - 10.0).abs() < 1e-6);
            assert!(row[1].is_nan());
        }
    }

    #[tokio::test]
    async fn discretize_temporal_profile_native_grid_and_geodesic_paths() {
        let bbox = [-10.0, 40.0, -9.0, 41.0];
        let bbox_3857 = wgs84_bbox_to_3857(bbox);
        let store = MemoryByteStore::new();
        let u1 = "mem://bitemp_pts/prof_t1.tif";
        store.insert(u1, make_const_wgs84_cog(16, 16, bbox, &[12.0], None));
        let ctx = TilerContext::new(store, 16 * 1024 * 1024);

        let cat = TemporalPointCatalog::new(vec![TimedScene {
            uri: u1.into(),
            bbox_3857,
            ts_ns: ts_ns("2024-01-15T00:00:00Z"),
        }]);
        let first_win = make_window("2024-01", Selection::First);

        // 1. NativeGrid inside bounds returns (profile, None) with sampled points.
        let in_bounds = vec![vec![(-9.8, 40.2), (-9.2, 40.8)]];
        let (prof_native, step_native) = discretize_temporal_profile_native(
            &ctx,
            &cat,
            &first_win,
            &[],
            &in_bounds,
            false,
            ProfileSampling::NativeGrid,
        )
        .await
        .expect("native grid discretization succeeds");
        assert!(step_native.is_none());
        assert!(!prof_native.lonlat_pts.is_empty());

        // 2. NativeGrid outside bounds returns NotFound.
        let out_bounds = vec![vec![(20.0, 10.0), (21.0, 11.0)]];
        let err = discretize_temporal_profile_native(
            &ctx,
            &cat,
            &first_win,
            &[],
            &out_bounds,
            false,
            ProfileSampling::NativeGrid,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::NotFound(_)));

        // 3. NativeGrid when catalog points to a missing COG surfaces fetch error.
        let broken_cat = TemporalPointCatalog::new(vec![TimedScene {
            uri: "mem://bitemp_pts/prof_missing.tif".into(),
            bbox_3857,
            ts_ns: ts_ns("2024-01-15T00:00:00Z"),
        }]);
        assert!(discretize_temporal_profile_native(
            &ctx,
            &broken_cat,
            &first_win,
            &[],
            &in_bounds,
            false,
            ProfileSampling::NativeGrid,
        )
        .await
        .is_err());

        // 4. Geodesic FixedSamples does not need catalog scenes and returns Some(avg_step_m).
        let empty_cat = TemporalPointCatalog::new(vec![]);
        let (prof_geo, step_geo) = discretize_temporal_profile_native(
            &ctx,
            &empty_cat,
            &first_win,
            &[],
            &in_bounds,
            false,
            ProfileSampling::FixedSamples(10),
        )
        .await
        .expect("geodesic discretization succeeds");
        assert_eq!(prof_geo.lonlat_pts.len(), 10);
        assert!(step_geo.is_some_and(|s| s > 0.0));
    }

    #[tokio::test]
    async fn quality_high_without_quality_expr_errors_even_on_empty_windows() {
        let store = MemoryByteStore::new();
        let ctx = TilerContext::new(store, 16 * 1024 * 1024);
        let empty_cat = TemporalPointCatalog::new(vec![]);
        let windows = vec![
            TemporalWindow {
                datetime: "2024-01-01T00:00:00Z/2024-01-31T00:00:00Z".into(),
                range: cogzilla_catalog::datetime::DatetimeRange::parse(
                    "2024-01-01T00:00:00Z/2024-01-31T00:00:00Z",
                )
                .unwrap(),
                selection: Selection::QualityHigh,
            },
            TemporalWindow {
                datetime: "2024-06-01T00:00:00Z/2024-06-30T00:00:00Z".into(),
                range: cogzilla_catalog::datetime::DatetimeRange::parse(
                    "2024-06-01T00:00:00Z/2024-06-30T00:00:00Z",
                )
                .unwrap(),
                selection: Selection::First,
            },
        ];

        let err_pt = query_temporal_mosaic_point_native(
            &ctx,
            &empty_cat,
            &windows,
            &[],
            "t2_b1 - t1_b1",
            (0.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
            &[],
            false,
            None,
            None,
        )
        .await
        .expect_err("quality_high without quality_expr must return BadRequest before empty-window check");
        assert!(matches!(err_pt, TilerError::BadRequest(_)), "expected BadRequest, got {err_pt:?}");

        let err_mat = sample_temporal_mosaic_matrix_native(
            &ctx,
            &empty_cat,
            &windows,
            &[],
            "t2_b1 - t1_b1",
            &[(0.0, 0.0)],
            &[],
            ResampleMode::Nearest,
            false,
            None,
            None,
            64,
            None,
        )
        .await
        .expect_err("quality_high without quality_expr must return BadRequest before empty-window check");
        assert!(matches!(err_mat, TilerError::BadRequest(_)), "expected BadRequest, got {err_mat:?}");

        // Whitespace-only quality_expr must also be rejected for quality_high.
        let err_ws = validate_window_quality_expr(
            [Selection::QualityHigh, Selection::First],
            Some("   "),
        )
        .expect_err("whitespace-only quality_expr must fail");
        assert!(matches!(err_ws, TilerError::BadRequest(_)));
    }
}
