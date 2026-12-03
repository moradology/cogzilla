//! Multi-COG, STAC, Mosaic, and Zarr batch point/profile sampling orchestration.

#[cfg(any(feature = "stac", feature = "mosaic"))]
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[cfg(feature = "mosaic")]
use cogzilla_catalog::catalog::{CatalogQuery, SceneCatalog};
#[cfg(feature = "mosaic")]
use cogzilla_kernel::pixel_selection::{Fold, Selection};
#[cfg(any(feature = "stac", feature = "mosaic"))]
use cogzilla_kernel::point_expr::Program as PointProgram;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;
#[cfg(any(feature = "stac", feature = "mosaic", feature = "zarr"))]
use cogzilla_proj::CrsModel;
#[cfg(feature = "zarr")]
use cogzilla_zarr::{ArrayMeta, ZarrGeo, ZarrStore};
use futures_util::future::try_join_all;

use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
#[cfg(any(feature = "stac", feature = "mosaic"))]
use crate::error::asset_fetch_error;
use crate::error::TilerError;
use crate::ortho::OrthoOptions;
#[cfg(feature = "zarr")]
use crate::point_batch::{normalize_batch_coords, sample_zarr_points_bands};
use crate::point_batch::{
    CogPointSampleOptions, SampledPointMatrix, sample_cog_points_at_ifd_with_ortho,
};
#[cfg(feature = "zarr")]
use crate::profile::DiscretizedProfile;
use crate::profile::select_cog_profile_ifd;

#[cfg(feature = "stac")]
use super::parse::names_in_expression;
#[cfg(feature = "zarr")]
use super::parse::{build_points_response_json, build_profile_response_json};
#[cfg(any(feature = "stac", feature = "mosaic"))]
use super::parse::expression_parts;
use super::parse::{apply_batch_expression, select_matrix_bands};

/// Sample one or more COGs at `lonlat_pts`, applying `expr_raw` or `bidx` selection.
#[allow(clippy::too_many_arguments)]
pub async fn sample_cog_matrix<S: CogBlockStore>(
    tiler: &Arc<TilerContext<S>>,
    cogs: Vec<Arc<OpenedCog>>,
    lonlat_pts: &[(f64, f64)],
    bidx: &[u16],
    expr_raw: Option<&str>,
    resample: ResampleMode,
    unscale: bool,
    nodata: Option<f64>,
    max_batch_blocks: usize,
    ortho: &OrthoOptions,
    ds_m: Option<f64>,
) -> Result<SampledPointMatrix, TilerError> {
    if cogs.len() == 1 {
        let band_sel = (expr_raw.is_none() && !bidx.is_empty()).then_some(bidx);
        let ifd_idx = match ds_m {
            Some(d) if d > 0.0 => {
                let crs = tiler.get_or_build_crs(&cogs[0])?;
                select_cog_profile_ifd(&cogs[0], &crs, d)
            }
            _ => 0,
        };
        let mut mat = sample_cog_points_at_ifd_with_ortho(
            tiler,
            &cogs[0],
            lonlat_pts,
            &CogPointSampleOptions {
                ifd_idx,
                selected_bands_1based: band_sel,
                resample,
                unscale,
                nodata_override: nodata,
                max_blocks: max_batch_blocks,
                ortho,
            },
        )
        .await?;
        if expr_raw.is_some() {
            mat = apply_batch_expression(mat, expr_raw)?;
        }
        Ok(mat)
    } else {
        let n = cogs.len();
        let futs = cogs.into_iter().map(|cog| async move {
            let ifd_idx = match ds_m {
                Some(d) if d > 0.0 => {
                    let crs = tiler.get_or_build_crs(&cog)?;
                    select_cog_profile_ifd(&cog, &crs, d)
                }
                _ => 0,
            };
            sample_cog_points_at_ifd_with_ortho(
                tiler,
                &cog,
                lonlat_pts,
                &CogPointSampleOptions {
                    ifd_idx,
                    selected_bands_1based: None,
                    resample,
                    unscale,
                    nodata_override: nodata,
                    max_blocks: max_batch_blocks,
                    ortho,
                },
            )
            .await
        });
        let ordered = try_join_all(futs).await?;
        let mut rows: Vec<Vec<f64>> = vec![vec![f64::NAN; n]; lonlat_pts.len()];
        let mut total_blocks = 0usize;
        let mut max_in_bounds = 0usize;
        for (idx, mat) in ordered.into_iter().enumerate() {
            total_blocks += mat.blocks_fetched;
            max_in_bounds = max_in_bounds.max(mat.in_bounds_points);
            for (r_i, src_row) in mat.rows.iter().enumerate() {
                if let Some(&v) = src_row.first() {
                    rows[r_i][idx] = v;
                }
            }
        }
        let names: Vec<String> = (1..=n).map(|i| format!("b{i}")).collect();
        let mut mat = SampledPointMatrix {
            band_names: names.clone(),
            band_descriptions: names,
            rows,
            blocks_fetched: total_blocks,
            in_bounds_points: max_in_bounds,
        };
        if expr_raw.is_some() {
            mat = apply_batch_expression(mat, expr_raw)?;
        } else if !bidx.is_empty() {
            mat = select_matrix_bands(mat, bidx)?;
        }
        Ok(mat)
    }
}

/// Options for [`sample_stac_matrix`].
#[derive(Debug, Clone)]
#[cfg(feature = "stac")]
pub struct StacSampleOpts<'a> {
    pub stac_prefix: &'a str,
    pub entry_opts: Vec<(Option<String>, Option<Vec<u16>>)>,
    pub expr_raw: Option<&'a str>,
    pub bidx: &'a [u16],
    pub asset_as_band: bool,
    pub unscale: bool,
    pub nodata: Option<f64>,
    pub max_batch_blocks: usize,
    pub ortho: OrthoOptions,
}

/// Sample a single-epoch STAC item's resolved COG assets at `lonlat_pts`.
#[cfg(feature = "stac")]
#[allow(clippy::too_many_arguments)]
pub async fn sample_stac_matrix<S: CogBlockStore>(
    tiler: &Arc<TilerContext<S>>,
    opts: StacSampleOpts<'_>,
    names: Vec<String>,
    cogs: Vec<Arc<OpenedCog>>,
    rewritten_expr: Option<String>,
    lonlat_pts: &[(f64, f64)],
    resample: ResampleMode,
    ds_m: Option<f64>,
) -> Result<SampledPointMatrix, TilerError> {
    let entry_opts = opts.entry_opts;
    let named = opts.stac_prefix == "stac"
        && names.len() > 1
        && opts.expr_raw.is_some_and(|expr| names_in_expression(expr, &names));
    if named && entry_opts.iter().any(|(own, _)| own.is_some()) {
        return Err(TilerError::BadRequest(
            "an expression over the results of the assets' own band math takes b1..bn, not asset names".into(),
        ));
    }

    let single_pick: Option<Vec<u16>> = match entry_opts.as_slice() {
        [(None, Some(sel))] if rewritten_expr.is_some() => Some(sel.clone()),
        _ => None,
    };
    let single_asset_expr = names.len() == 1
        && rewritten_expr.is_some()
        && (single_pick.is_some()
            || entry_opts.iter().all(|(own, sel)| own.is_none() && sel.is_none()));

    let n_assets = names.len();
    let futs = cogs.into_iter().enumerate().map(|(idx, cog)| {
        let sel = if !single_asset_expr { entry_opts[idx].1.clone() } else { None };
        let ortho_ref = &opts.ortho;
        let unscale = opts.unscale;
        let nodata = opts.nodata;
        let max_blocks = opts.max_batch_blocks;
        async move {
            let ifd_idx = match ds_m {
                Some(d) if d > 0.0 => {
                    let crs = tiler.get_or_build_crs(&cog)?;
                    select_cog_profile_ifd(&cog, &crs, d)
                }
                _ => 0,
            };
            sample_cog_points_at_ifd_with_ortho(
                tiler,
                &cog,
                lonlat_pts,
                &CogPointSampleOptions {
                    ifd_idx,
                    selected_bands_1based: sel.as_deref(),
                    resample,
                    unscale,
                    nodata_override: nodata,
                    max_blocks,
                    ortho: ortho_ref,
                },
            )
            .await
        }
    });
    let ordered = try_join_all(futs).await?;

    let n_pts = lonlat_pts.len();
    let mut stack_rows: Vec<Vec<f64>> = vec![Vec::new(); n_pts];
    let mut stack_descs: Vec<String> = Vec::new();
    let mut stacked_bands: Vec<Vec<u16>> = Vec::with_capacity(n_assets);
    let mut total_blocks = 0usize;
    let mut max_in_bounds = 0usize;

    for ((name, mat), (own, sel)) in names.iter().zip(ordered).zip(&entry_opts) {
        total_blocks += mat.blocks_fetched;
        max_in_bounds = max_in_bounds.max(mat.in_bounds_points);
        let mut on_stack = Vec::new();
        let nb = mat.band_names.len();
        if opts.asset_as_band {
            let gives = match (own.as_deref(), sel.as_deref()) {
                (Some(own), _) => expression_parts(own).count(),
                (None, Some(sel)) => sel.len(),
                (None, None) => nb,
            };
            if gives > 1 {
                return Err(TilerError::BadRequest(format!(
                    "Can't use `asset_as_band` for multibands asset ('{name}' gives {gives} bands)"
                )));
            }
        }
        if !single_asset_expr && let Some(own_expr) = own.as_deref() {
            let prog = PointProgram::parse(own_expr, nb).map_err(TilerError::BadRequest)?;
            for (r_i, row) in mat.rows.iter().enumerate() {
                for part in 0..prog.len() {
                    stack_rows[r_i].push(prog.eval(part, row));
                }
            }
            for part_str in expression_parts(own_expr) {
                stack_descs.push(format!("{name}_{part_str}"));
                on_stack.push(0);
            }
        } else {
            let keep_cols: usize =
                if opts.asset_as_band && single_pick.is_none() { nb.min(1) } else { nb };
            for c in 0..keep_cols {
                let desc = if opts.asset_as_band {
                    name.clone()
                } else if let Some(sel) = sel.as_deref()
                    && !single_asset_expr
                {
                    format!("{name}_b{}", sel[c])
                } else {
                    format!("{name}_b{}", c + 1)
                };
                stack_descs.push(desc);
                let orig_b = if let Some(sel) = sel.as_deref()
                    && !single_asset_expr
                {
                    sel[c]
                } else {
                    (c + 1) as u16
                };
                on_stack.push(orig_b);
            }
            for (r_i, row) in mat.rows.iter().enumerate() {
                stack_rows[r_i].extend_from_slice(&row[..keep_cols]);
            }
        }
        stacked_bands.push(on_stack);
    }

    let effective_expr = match opts.expr_raw {
        Some(expr) if named => {
            let mut at = 0usize;
            let offsets: Vec<usize> = stacked_bands
                .iter()
                .map(|b| {
                    let first = at;
                    at += b.len();
                    first
                })
                .collect();
            Some(crate::stac::item::rewrite_stac_expr_to(expr, &names, |asset, name, band| {
                let place = match band {
                    None => Some(0),
                    Some(k) => {
                        stacked_bands[asset - 1].iter().position(|&b| usize::from(b) == k)
                    }
                };
                place.map(|p| offsets[asset - 1] + p + 1).ok_or_else(|| {
                    TilerError::BadRequest(format!(
                        "band {} of asset '{name}' is not read",
                        band.unwrap_or(0)
                    ))
                })
            })?)
        }
        _ => rewritten_expr,
    };

    let stack_names: Vec<String> = (1..=stack_descs.len()).map(|i| format!("b{i}")).collect();
    let mut matrix = SampledPointMatrix {
        band_names: stack_names,
        band_descriptions: stack_descs,
        rows: stack_rows,
        blocks_fetched: total_blocks,
        in_bounds_points: max_in_bounds,
    };

    if let Some(ref expr_str) = effective_expr {
        if let Some(sel) = single_pick {
            matrix = select_matrix_bands(matrix, &sel)?;
        }
        matrix = apply_batch_expression(matrix, Some(expr_str))?;
    } else if !opts.bidx.is_empty() && entry_opts.iter().all(|(o, s)| o.is_none() && s.is_none()) {
        matrix = select_matrix_bands(matrix, opts.bidx)?;
    }
    Ok(matrix)
}

/// Options for [`sample_mosaic_matrix`].
#[derive(Debug, Clone)]
#[cfg(feature = "mosaic")]
pub struct MosaicSampleOpts<'a> {
    pub assets: &'a [String],
    pub bidx: &'a [u16],
    pub expr_raw: Option<&'a str>,
    pub pixel_selection: Selection,
    pub quality_expr: Option<&'a str>,
    pub coord_crs_3857: bool,
    pub unscale: bool,
    pub nodata: Option<f64>,
    pub max_batch_blocks: usize,
    pub ortho: OrthoOptions,
}

/// Group coordinates per intersecting mosaic scene, sample each asset once in Morton block order,
/// and fold overlapping scenes with `opts.pixel_selection`.
#[cfg(feature = "mosaic")]
#[allow(clippy::too_many_arguments)]
pub async fn sample_mosaic_matrix<S: CogBlockStore>(
    tiler: &Arc<TilerContext<S>>,
    opts: MosaicSampleOpts<'_>,
    catalog: &dyn SceneCatalog,
    build_query: impl Fn([f64; 4]) -> CatalogQuery,
    with_nodata: impl Fn(&Arc<OpenedCog>, Option<f64>) -> Arc<OpenedCog>,
    lonlat_pts: &[(f64, f64)],
    raw_3857_coords: Option<&[[f64; 2]]>,
    resample: ResampleMode,
    ds_m: Option<f64>,
) -> Result<SampledPointMatrix, TilerError> {
    let n_pts = lonlat_pts.len();
    let allow_flat_fallback = !catalog.supports_named_assets();
    let mut asset_point_indices: HashMap<String, Vec<usize>> = HashMap::new();
    let mut asset_seen_pts: HashMap<String, HashSet<usize>> = HashMap::new();
    let mut point_scene_order: Vec<Vec<Vec<String>>> = vec![Vec::new(); n_pts];
    let mut ordered_assets: Vec<String> = Vec::new();
    let mut seen_assets: HashSet<String> = HashSet::new();

    for (idx, &(lon, lat)) in lonlat_pts.iter().enumerate() {
        if !lon.is_finite() || !lat.is_finite() || lat.abs() > 90.0 {
            continue;
        }
        let (mx, my) = if let Some(raw_3857) = raw_3857_coords
            && opts.coord_crs_3857
        {
            (raw_3857[idx][0], raw_3857[idx][1])
        } else {
            cogzilla_proj::mercator::lonlat_deg_to_mercator(lon, lat)
        };
        let q = build_query([mx, my, mx, my]);
        let scenes = catalog.query_scenes_3857_async(&q).await.map_err(|err| match err {
            cogzilla_catalog::CatalogError::Io(e) => TilerError::Io(e),
            cogzilla_catalog::CatalogError::NotFound(m) => TilerError::NotFound(m),
            other => TilerError::BadRequest(other.to_string()),
        })?;
        let mut kept_scenes = 0usize;
        for scene in scenes {
            let Some(hrefs) = scene.resolve_hrefs(opts.assets, allow_flat_fallback) else {
                continue;
            };
            if hrefs.is_empty() {
                continue;
            }
            for asset_url in &hrefs {
                if seen_assets.insert(asset_url.clone()) {
                    ordered_assets.push(asset_url.clone());
                }
                if asset_seen_pts.entry(asset_url.clone()).or_default().insert(idx) {
                    asset_point_indices.entry(asset_url.clone()).or_default().push(idx);
                }
            }
            point_scene_order[idx].push(hrefs);
            kept_scenes += 1;
            if kept_scenes >= 16 {
                break;
            }
        }
    }

    if ordered_assets.is_empty() {
        let mut empty = SampledPointMatrix::empty(vec!["b1".into()], vec!["b1".into()], n_pts);
        if opts.pixel_selection == Selection::Count {
            empty.rows = vec![vec![0.0]; n_pts];
        }
        return Ok(empty);
    }

    let is_multi_asset_scene = point_scene_order.iter().flatten().any(|scene| scene.len() > 1);
    let single_band_slice = [1u16];
    let band_sel = if is_multi_asset_scene {
        Some(single_band_slice.as_slice())
    } else if opts.expr_raw.is_none() && !opts.bidx.is_empty() {
        Some(opts.bidx)
    } else {
        None
    };
    let mut asset_samples: HashMap<String, SampledPointMatrix> = HashMap::new();
    let mut total_blocks = 0usize;
    let mut max_in_bounds = 0usize;
    let mut last_open_err: Option<TilerError> = None;
    let mut opened_any = false;
    let mut ref_names: Option<(Vec<String>, Vec<String>)> = None;

    let with_nodata_ref = &with_nodata;
    let ortho_ref = &opts.ortho;
    let unscale = opts.unscale;
    let nodata = opts.nodata;
    let max_blocks = opts.max_batch_blocks;

    let futs = ordered_assets.into_iter().map(|asset_url| {
        let sub_pts: Vec<(f64, f64)> = asset_point_indices[&asset_url]
            .iter()
            .map(|&i| lonlat_pts[i])
            .collect();
        async move {
            let cog = match tiler
                .open_cog(&asset_url)
                .await
                .map(|c| with_nodata_ref(&c, nodata))
            {
                Ok(c) => c,
                Err(TilerError::Io(e)) if e.is_fatal() => return Err(TilerError::Io(e)),
                Err(TilerError::Io(e)) => {
                    return Ok((asset_url.clone(), Err(asset_fetch_error(&asset_url, e))));
                }
                Err(e) => return Ok((asset_url, Err(e))),
            };
            let ifd_idx = match ds_m {
                Some(d) if d > 0.0 => {
                    let crs = tiler.get_or_build_crs(&cog)?;
                    select_cog_profile_ifd(&cog, &crs, d)
                }
                _ => 0,
            };
            let mat = sample_cog_points_at_ifd_with_ortho(
                tiler,
                &cog,
                &sub_pts,
                &CogPointSampleOptions {
                    ifd_idx,
                    selected_bands_1based: band_sel,
                    resample,
                    unscale,
                    nodata_override: None,
                    max_blocks,
                    ortho: ortho_ref,
                },
            )
            .await?;
            Ok((asset_url, Ok(mat)))
        }
    });
    let sampled_assets = try_join_all(futs).await?;

    for (asset_url, res) in sampled_assets {
        match res {
            Ok(mat) => {
                opened_any = true;
                total_blocks += mat.blocks_fetched;
                max_in_bounds = max_in_bounds.max(mat.in_bounds_points);
                if !is_multi_asset_scene && ref_names.is_none() {
                    ref_names = Some((mat.band_names.clone(), mat.band_descriptions.clone()));
                }
                asset_samples.insert(asset_url, mat);
            }
            Err(e) => {
                last_open_err = Some(e);
            }
        }
    }

    if !opened_any
        && let Some(err) = last_open_err
    {
        return Err(err);
    }

    let (mut band_names, mut band_descriptions) = if is_multi_asset_scene {
        let n_assets = opts
            .assets
            .len()
            .max(point_scene_order.iter().flatten().map(Vec::len).max().unwrap_or(1));
        let bnames: Vec<String> = (1..=n_assets).map(|i| format!("b{i}")).collect();
        let bdescs: Vec<String> = (0..n_assets)
            .map(|i| opts.assets.get(i).cloned().unwrap_or_else(|| format!("b{}", i + 1)))
            .collect();
        (bnames, bdescs)
    } else {
        ref_names.unwrap_or_else(|| (vec!["b1".into()], vec!["b1".into()]))
    };
    let raw_nb = band_names.len().max(1);

    let mut scene_local_pos: HashMap<String, HashMap<usize, usize>> = HashMap::new();
    for (url, idxs) in &asset_point_indices {
        let mut m = HashMap::with_capacity(idxs.len());
        for (slot, &pt_i) in idxs.iter().enumerate() {
            m.insert(pt_i, slot);
        }
        scene_local_pos.insert(url.clone(), m);
    }

    let expr_prog = if let Some(expr) = opts.expr_raw {
        let expanded = super::parse::expand_batch_spectral_presets(expr, raw_nb)?;
        let prog = cogzilla_kernel::point_expr::Program::parse(&expanded, raw_nb)
            .map_err(TilerError::BadRequest)?;
        let out_len = prog.len();
        band_descriptions = prog.describe(&band_descriptions);
        band_names = (1..=out_len).map(|i| format!("b{i}")).collect();
        Some(prog)
    } else {
        None
    };
    let fold_nb = expr_prog.as_ref().map_or(raw_nb, cogzilla_kernel::point_expr::Program::len);
    if opts.pixel_selection.by_last_band() && fold_nb < 2 {
        return Err(TilerError::BadRequest(
            "lastbandlow/lastbandhigh pixel_selection requires at least 2 bands".into(),
        ));
    }
    let out_nb = if opts.pixel_selection == Selection::Count {
        band_names = vec!["count".into()];
        band_descriptions = vec!["count".into()];
        1
    } else if opts.pixel_selection.by_last_band() {
        band_names.truncate(fold_nb.saturating_sub(1));
        band_descriptions.truncate(fold_nb.saturating_sub(1));
        fold_nb.saturating_sub(1)
    } else {
        fold_nb
    };

    let mut out_rows: Vec<Vec<f64>> = Vec::with_capacity(n_pts);
    let mut expr_row: Vec<f64> = Vec::with_capacity(fold_nb);
    for (pt_i, scenes) in point_scene_order.iter().enumerate() {
        let mut fold = Fold::<f64>::try_new(
            opts.pixel_selection,
            fold_nb,
            1,
            false,
            opts.quality_expr,
        )
        .map_err(|e| TilerError::BadRequest(e.to_string()))?;
        if let Some(nd) = opts.nodata {
            fold = fold.absent_as(nd);
        }
        for scene_hrefs in scenes {
            if scene_hrefs.len() == 1 {
                let url = &scene_hrefs[0];
                if let Some(mat) = asset_samples.get(url)
                    && let Some(&local_i) = scene_local_pos.get(url).and_then(|m| m.get(&pt_i))
                {
                    let row = &mat.rows[local_i];
                    if row.len() == raw_nb {
                        if let Some(prog) = &expr_prog {
                            if row.iter().all(|v| v.is_nan()) {
                                continue;
                            }
                            expr_row.clear();
                            for part in 0..prog.len() {
                                expr_row.push(prog.eval(part, row));
                            }
                            fold.add(expr_row.iter().copied());
                        } else {
                            fold.add(row.iter().copied());
                        }
                        if fold.is_done() {
                            break;
                        }
                    }
                }
            } else if scene_hrefs.len() == raw_nb {
                let mut stacked = Vec::with_capacity(raw_nb);
                let mut ok = true;
                for url in scene_hrefs {
                    if let Some(mat) = asset_samples.get(url)
                        && let Some(&local_i) =
                            scene_local_pos.get(url).and_then(|m| m.get(&pt_i))
                        && let Some(&v) = mat.rows[local_i].first()
                    {
                        stacked.push(v);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && stacked.len() == raw_nb {
                    if let Some(prog) = &expr_prog {
                        if stacked.iter().all(|v| v.is_nan()) {
                            continue;
                        }
                        expr_row.clear();
                        for part in 0..prog.len() {
                            expr_row.push(prog.eval(part, &stacked));
                        }
                        fold.add(expr_row.iter().copied());
                    } else {
                        fold.add(stacked.into_iter());
                    }
                    if fold.is_done() {
                        break;
                    }
                }
            }
        }
        let folded = match fold.finish() {
            Some(sel) => sel.values,
            None => {
                if opts.pixel_selection == Selection::Count {
                    vec![0.0]
                } else {
                    vec![f64::NAN; out_nb]
                }
            }
        };
        out_rows.push(folded);
    }

    let matrix = SampledPointMatrix {
        band_names,
        band_descriptions,
        rows: out_rows,
        blocks_fetched: total_blocks,
        in_bounds_points: max_in_bounds,
    };
    Ok(matrix)
}

/// Request parameters for [`sample_zarr_points_json`].
#[cfg(feature = "zarr")]
#[derive(Clone, Copy, Debug)]
pub struct ZarrPointsJsonRequest<'a> {
    pub array_prefix: &'a str,
    pub meta: &'a ArrayMeta,
    pub x_axis: usize,
    pub y_axis: usize,
    pub geo: &'a ZarrGeo,
    pub band_idx: Option<u64>,
    pub coord_crs: Option<&'a CrsModel>,
    pub resample: ResampleMode,
    pub unscale: bool,
    pub nodata: Option<f64>,
    pub expression: Option<&'a str>,
    pub raw_coords: &'a [[f64; 2]],
    pub max_batch_points: usize,
    pub max_batch_blocks: usize,
}

/// Sample Zarr batch points and build the JSON response object.
#[cfg(feature = "zarr")]
pub async fn sample_zarr_points_json(
    store: &dyn ZarrStore,
    req: &ZarrPointsJsonRequest<'_>,
    map_zarr_err: impl FnOnce(cogzilla_zarr::ZarrError) -> TilerError,
) -> Result<serde_json::Value, TilerError> {
    let single = [("b1".to_string(), req.band_idx)];
    sample_zarr_points_bands_json(
        store,
        req.array_prefix,
        req.meta,
        req.x_axis,
        req.y_axis,
        req.geo,
        &single,
        req.raw_coords,
        req.coord_crs,
        req.resample,
        req.unscale,
        req.nodata,
        req.expression,
        req.max_batch_points,
        req.max_batch_blocks,
        map_zarr_err,
    )
    .await
}

/// Sample Zarr batch points across one or more `(band_name, band_idx)` slices and build the JSON response object.
#[cfg(feature = "zarr")]
#[allow(clippy::too_many_arguments)]
pub async fn sample_zarr_points_bands_json(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    x_axis: usize,
    y_axis: usize,
    geo: &ZarrGeo,
    bands: &[(String, Option<u64>)],
    raw_coords: &[[f64; 2]],
    coord_crs: Option<&CrsModel>,
    resample: ResampleMode,
    unscale: bool,
    nodata: Option<f64>,
    expression: Option<&str>,
    max_batch_points: usize,
    max_batch_blocks: usize,
    map_zarr_err: impl FnOnce(cogzilla_zarr::ZarrError) -> TilerError,
) -> Result<serde_json::Value, TilerError> {
    let lonlat_pts = normalize_batch_coords(raw_coords, coord_crs, max_batch_points)?;
    let mat = sample_zarr_points_bands(
        store,
        array_prefix,
        meta,
        x_axis,
        y_axis,
        geo,
        bands,
        &lonlat_pts,
        resample,
        unscale,
        nodata,
        max_batch_blocks,
    )
    .await
    .map_err(map_zarr_err)?;
    let mat = apply_batch_expression(mat, expression)?;
    Ok(build_points_response_json(raw_coords, &mat))
}

/// Request parameters for [`finish_zarr_profile_json`].
#[cfg(feature = "zarr")]
#[derive(Clone, Copy, Debug)]
pub struct ZarrProfileJsonRequest<'a> {
    pub array_prefix: &'a str,
    pub meta: &'a ArrayMeta,
    pub x_axis: usize,
    pub y_axis: usize,
    pub geo: &'a ZarrGeo,
    pub band_idx: Option<u64>,
    pub prof: &'a DiscretizedProfile,
    pub resample: ResampleMode,
    pub unscale: bool,
    pub nodata: Option<f64>,
    pub expression: Option<&'a str>,
    pub max_batch_blocks: usize,
}

/// Complete Zarr profile sampling and build the JSON response object.
#[cfg(feature = "zarr")]
pub async fn finish_zarr_profile_json(
    store: &dyn ZarrStore,
    req: &ZarrProfileJsonRequest<'_>,
    map_zarr_err: impl FnOnce(cogzilla_zarr::ZarrError) -> TilerError,
) -> Result<serde_json::Value, TilerError> {
    let single = [("b1".to_string(), req.band_idx)];
    finish_zarr_profile_bands_json(
        store,
        req.array_prefix,
        req.meta,
        req.x_axis,
        req.y_axis,
        req.geo,
        &single,
        req.prof,
        req.resample,
        req.unscale,
        req.nodata,
        req.expression,
        req.max_batch_blocks,
        map_zarr_err,
    )
    .await
}

/// Complete Zarr profile sampling across one or more `(band_name, band_idx)` slices and build the JSON response object.
#[cfg(feature = "zarr")]
#[allow(clippy::too_many_arguments)]
pub async fn finish_zarr_profile_bands_json(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    x_axis: usize,
    y_axis: usize,
    geo: &ZarrGeo,
    bands: &[(String, Option<u64>)],
    prof: &DiscretizedProfile,
    resample: ResampleMode,
    unscale: bool,
    nodata: Option<f64>,
    expression: Option<&str>,
    max_batch_blocks: usize,
    map_zarr_err: impl FnOnce(cogzilla_zarr::ZarrError) -> TilerError,
) -> Result<serde_json::Value, TilerError> {
    let mat = sample_zarr_points_bands(
        store,
        array_prefix,
        meta,
        x_axis,
        y_axis,
        geo,
        bands,
        &prof.lonlat_pts,
        resample,
        unscale,
        nodata,
        max_batch_blocks,
    )
    .await
    .map_err(map_zarr_err)?;
    let mat = apply_batch_expression(mat, expression)?;
    build_profile_response_json(prof, &mat)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_raster::SampleType;
    use cogzilla_tiff::geotiff::{GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options};

    fn make_const_cog(vals_per_band: &[f32], w: u32, h: u32) -> Vec<u8> {
        let mut raw = Vec::with_capacity(vals_per_band.len() * (w * h) as usize * 4);
        for &v in vals_per_band {
            for _ in 0..(w * h) {
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        write_geotiff_typed_f32_chw_with_options(
            &raw,
            SampleType::Float32,
            None,
            None,
            |v| v,
            GeoTiffGridSpec {
                width: w,
                height: h,
                bbox: [-10.0, 40.0, -9.0, 41.0],
                epsg: 4326,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        )
        .to_vec()
    }

    #[tokio::test]
    async fn sample_cog_matrix_single_and_multi_cog_with_bidx_expr_and_nodata() {
        let store = MemoryByteStore::new();
        store.insert("mem://multi.tif", make_const_cog(&[10.0, 30.0, 50.0], 16, 16));
        store.insert("mem://a.tif", make_const_cog(&[0.8], 16, 16));
        store.insert("mem://b.tif", make_const_cog(&[0.2], 16, 16));
        let tiler = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
        let multi = tiler.open_cog("mem://multi.tif").await.unwrap();
        let pts = [(-9.5, 40.5), (0.0, 0.0)]; // second point is out-of-bounds

        // Single COG with bidx selection
        let mat_bidx = sample_cog_matrix(
            &tiler,
            vec![multi.clone()],
            &pts,
            &[3, 1],
            None,
            ResampleMode::Nearest,
            false,
            None,
            64,
            &OrthoOptions::default(),
            None,
        )
        .await
        .unwrap();
        assert_eq!(mat_bidx.in_bounds_points, 1);
        assert!((mat_bidx.rows[0][0] - 50.0).abs() < 1e-4);
        assert!((mat_bidx.rows[0][1] - 10.0).abs() < 1e-4);
        assert!(mat_bidx.rows[1][0].is_nan());

        // Single COG with expression + nodata override (10.0 treated as nodata -> NaN)
        let mat_nd = sample_cog_matrix(
            &tiler,
            vec![multi],
            &[(-9.5, 40.5)],
            &[],
            Some("b1+b2"),
            ResampleMode::Nearest,
            false,
            Some(10.0),
            64,
            &OrthoOptions::default(),
            None,
        )
        .await
        .unwrap();
        assert!(mat_nd.rows[0][0].is_nan());

        // Multi-COG stacking with NDVI spectral preset
        let a = tiler.open_cog("mem://a.tif").await.unwrap();
        let b = tiler.open_cog("mem://b.tif").await.unwrap();
        let mat_ndvi = sample_cog_matrix(
            &tiler,
            vec![a, b],
            &[(-9.5, 40.5)],
            &[],
            Some("ndvi"),
            ResampleMode::Nearest,
            false,
            None,
            64,
            &OrthoOptions::default(),
            None,
        )
        .await
        .unwrap();
        assert!((mat_ndvi.rows[0][0] - 0.6).abs() < 1e-4);
    }

    #[cfg(feature = "stac")]
    #[tokio::test]
    async fn sample_stac_matrix_stacks_assets_own_expr_and_validates_asset_as_band() {
        let store = MemoryByteStore::new();
        store.insert("mem://nir.tif", make_const_cog(&[0.8], 16, 16));
        store.insert("mem://red.tif", make_const_cog(&[0.2], 16, 16));
        store.insert("mem://rgb.tif", make_const_cog(&[1.0, 2.0], 16, 16));
        let tiler = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
        let nir = tiler.open_cog("mem://nir.tif").await.unwrap();
        let red = tiler.open_cog("mem://red.tif").await.unwrap();
        let rgb = tiler.open_cog("mem://rgb.tif").await.unwrap();

        // Named STAC expression across two single-band assets
        let mat = sample_stac_matrix(
            &tiler,
            StacSampleOpts {
                stac_prefix: "stac",
                entry_opts: vec![(None, None), (None, None)],
                expr_raw: Some("(nir-red)/(nir+red)"),
                bidx: &[],
                asset_as_band: true,
                unscale: false,
                nodata: None,
                max_batch_blocks: 64,
                ortho: OrthoOptions::default(),
            },
            vec!["nir".into(), "red".into()],
            vec![nir.clone(), red.clone()],
            None,
            &[(-9.5, 40.5)],
            ResampleMode::Nearest,
            None,
        )
        .await
        .unwrap();
        assert!((mat.rows[0][0] - 0.6).abs() < 1e-4);

        // asset_as_band rejects multi-band asset
        let err = sample_stac_matrix(
            &tiler,
            StacSampleOpts {
                stac_prefix: "stac",
                entry_opts: vec![(None, None)],
                expr_raw: None,
                bidx: &[],
                asset_as_band: true,
                unscale: false,
                nodata: None,
                max_batch_blocks: 64,
                ortho: OrthoOptions::default(),
            },
            vec!["rgb".into()],
            vec![rgb],
            None,
            &[(-9.5, 40.5)],
            ResampleMode::Nearest,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(msg) if msg.contains("asset_as_band")));

        // Named expression + per-asset own expr is rejected
        let err_named = sample_stac_matrix(
            &tiler,
            StacSampleOpts {
                stac_prefix: "stac",
                entry_opts: vec![(Some("b1*2".into()), None), (None, None)],
                expr_raw: Some("nir-red"),
                bidx: &[],
                asset_as_band: false,
                unscale: false,
                nodata: None,
                max_batch_blocks: 64,
                ortho: OrthoOptions::default(),
            },
            vec!["nir".into(), "red".into()],
            vec![nir, red],
            None,
            &[(-9.5, 40.5)],
            ResampleMode::Nearest,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err_named, TilerError::BadRequest(_)));
    }

    #[cfg(feature = "mosaic")]
    #[tokio::test]
    async fn sample_mosaic_matrix_handles_empty_catalog_and_multi_scene_folding() {
        struct VecCatalog(Vec<String>);
        impl SceneCatalog for VecCatalog {
            fn query_bbox_3857(&self, _min_x: f64, _min_y: f64, _max_x: f64, _max_y: f64) -> Vec<String> {
                self.0.clone()
            }
            fn len(&self) -> usize {
                self.0.len()
            }
        }

        let make_query = |bbox_3857: [f64; 4]| CatalogQuery {
            bbox_3857,
            grid: None,
            assets: Vec::new(),
            datetime: None,
            collections: Vec::new(),
            filter: None,
            filter_lang: None,
            scan_limit: Some(16),
            sort_by_datetime: None,
            allow_coverage_pruning: false,
        };

        let store = MemoryByteStore::new();
        store.insert("mem://s1.tif", make_const_cog(&[10.0], 16, 16));
        store.insert("mem://s2.tif", make_const_cog(&[30.0], 16, 16));
        let tiler = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));

        // Empty catalog: Count returns 0.0
        let empty_cat = VecCatalog(vec![]);
        let count_empty = sample_mosaic_matrix(
            &tiler,
            MosaicSampleOpts {
                assets: &[],
                bidx: &[],
                expr_raw: None,
                pixel_selection: Selection::Count,
                quality_expr: None,
                coord_crs_3857: false,
                unscale: false,
                nodata: None,
                max_batch_blocks: 64,
                ortho: OrthoOptions::default(),
            },
            &empty_cat,
            make_query,
            |c, _| c.clone(),
            &[(-9.5, 40.5)],
            None,
            ResampleMode::Nearest,
            None,
        )
        .await
        .unwrap();
        assert_eq!(count_empty.rows, vec![vec![0.0]]);

        // Two overlapping scenes with Mean selection -> (10 + 30) / 2 = 20
        let cat = VecCatalog(vec!["mem://s1.tif".into(), "mem://s2.tif".into()]);
        let mean = sample_mosaic_matrix(
            &tiler,
            MosaicSampleOpts {
                assets: &[],
                bidx: &[],
                expr_raw: None,
                pixel_selection: Selection::Mean,
                quality_expr: None,
                coord_crs_3857: false,
                unscale: false,
                nodata: None,
                max_batch_blocks: 64,
                ortho: OrthoOptions::default(),
            },
            &cat,
            make_query,
            |c, _| c.clone(),
            &[(-9.5, 40.5)],
            None,
            ResampleMode::Nearest,
            None,
        )
        .await
        .unwrap();
        assert!((mean.rows[0][0] - 20.0).abs() < 1e-4);

        // LastBandLow requires >= 2 bands
        let err = sample_mosaic_matrix(
            &tiler,
            MosaicSampleOpts {
                assets: &[],
                bidx: &[],
                expr_raw: None,
                pixel_selection: Selection::LastBandLow,
                quality_expr: None,
                coord_crs_3857: false,
                unscale: false,
                nodata: None,
                max_batch_blocks: 64,
                ortho: OrthoOptions::default(),
            },
            &cat,
            make_query,
            |c, _| c.clone(),
            &[(-9.5, 40.5)],
            None,
            ResampleMode::Nearest,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(msg) if msg.contains("at least 2 bands")));
    }
}
