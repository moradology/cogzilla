//! Multi-COG, STAC, Mosaic, and Zarr batch point/profile sampling orchestration.

#[cfg(feature = "mosaic")]
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[cfg(feature = "mosaic")]
use cogzilla_catalog::catalog::{CatalogQuery, SceneCatalog};
use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;
#[cfg(feature = "mosaic")]
use cogzilla_kernel::pixel_selection::{Fold, Selection};
#[cfg(feature = "zarr")]
use cogzilla_proj::CrsModel;
#[cfg(feature = "zarr")]
use cogzilla_zarr::{ArrayMeta, ZarrGeo, ZarrStore};
use futures_util::future::try_join_all;

use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;
#[cfg(feature = "mosaic")]
use crate::error::asset_fetch_error;
use crate::ortho::OrthoOptions;
use crate::output::select::DefaultBands;
#[cfg(feature = "stac")]
use crate::point_batch::sample_cog_points_at_ifd_with_ortho;
use crate::point_batch::{CogPointSampleOptions, SampledPointMatrix, stacked_band_descriptions};
#[cfg(feature = "zarr")]
use crate::point_batch::{normalize_batch_coords, sample_zarr_points_bands_with_complex_mode};
#[cfg(feature = "zarr")]
use crate::profile::DiscretizedProfile;
use crate::profile::profile_ifd;
#[cfg(feature = "stac")]
use crate::stac::server_helpers::PointStackMode;

#[cfg(feature = "stac")]
use super::parse::expression_parts;
use super::parse::{PointExpr, place_sampled_bands, select_matrix_bands};
#[cfg(feature = "zarr")]
use super::parse::{
    apply_batch_expression, build_points_response_json, build_profile_response_json,
};

/// Every source band, alpha included.
fn all_bands(bands: DefaultBands) -> Vec<u16> {
    (1..=bands.source_count()).collect()
}

/// The bands `expr` names, or the data bands when it names none.
fn named_or_data(expr: &PointExpr, data_bands: DefaultBands) -> Vec<u16> {
    match expr.named() {
        [] => data_bands.iter().collect(),
        named => named.to_vec(),
    }
}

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
        let data_bands = DefaultBands::of(cogs[0].index.full_res());
        let expr = expr_raw
            .map(|raw| PointExpr::compile(raw, bidx, data_bands))
            .transpose()?;
        let expr_bands = expr.as_ref().map(|expr| named_or_data(expr, data_bands));
        let band_sel = expr_bands
            .as_deref()
            .or_else(|| (!bidx.is_empty()).then_some(bidx));
        let ifd_idx = profile_ifd(tiler, &cogs[0], ds_m)?;
        let mat = crate::point_batch::sample_cog_inner(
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
            expr_raw.is_none(),
        )
        .await?;
        Ok(match (expr, &expr_bands) {
            (Some(expr), Some(sampled)) => {
                let mut placed = place_sampled_bands(mat, sampled, &all_bands(data_bands));
                placed.band_descriptions.clone_from(&placed.band_names);
                expr.apply(placed)
            }
            _ => mat,
        })
    } else {
        let n = cogs.len();
        let expr = expr_raw
            .map(|raw| PointExpr::compile(raw, bidx, (n as u16).into()))
            .transpose()?;
        let descriptions = stacked_band_descriptions(&cogs);
        let futs = cogs.into_iter().map(|cog| async move {
            let ifd_idx = profile_ifd(tiler, &cog, ds_m)?;
            crate::point_batch::sample_cog_inner(
                tiler,
                &cog,
                lonlat_pts,
                &CogPointSampleOptions {
                    ifd_idx,
                    // Only the first band of each goes on the stack.
                    selected_bands_1based: Some(&[1]),
                    resample,
                    unscale,
                    nodata_override: nodata,
                    max_blocks: max_batch_blocks,
                    ortho,
                },
                expr_raw.is_none(),
            )
            .await
        });
        let ordered = try_join_all(futs).await?;
        let mut rows: Vec<Vec<f64>> = vec![vec![f64::NAN; n]; lonlat_pts.len()];
        let mut exact_values = Vec::new();
        let mut total_blocks = 0usize;
        let mut max_in_bounds = 0usize;
        for (idx, mat) in ordered.into_iter().enumerate() {
            if !mat.exact_values.is_empty() {
                exact_values.resize(rows.len() * n, None);
                for (r, value) in mat.exact_values.chunks(mat.band_names.len()).enumerate() {
                    exact_values[r * n + idx] = value[0].clone();
                }
            }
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
            exact_values,
            band_descriptions: if expr.is_some() {
                names.clone()
            } else {
                descriptions
            },
            band_names: names,
            rows,
            blocks_fetched: total_blocks,
            in_bounds_points: max_in_bounds,
        };
        if let Some(expr) = expr {
            mat = expr.apply(mat);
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
    let route_mode = crate::stac::server_helpers::StacRouteMode::from_prefix(opts.stac_prefix);
    let mode = PointStackMode::prepare(
        &names,
        &entry_opts,
        route_mode,
        opts.expr_raw,
        rewritten_expr.is_some(),
    )?;

    let point_bands = crate::stac::server_helpers::stac_point_bands(
        &names,
        &entry_opts,
        opts.stac_prefix,
        opts.expr_raw,
        rewritten_expr.is_some(),
        opts.asset_as_band,
        opts.bidx,
    )?;

    // Lay the stack out, and find which of its bands are wanted, before reading anything.
    let mut assets = Vec::with_capacity(names.len());
    for (idx, (name, cog)) in names.iter().zip(&cogs).enumerate() {
        let data_bands = DefaultBands::of(cog.index.full_res());
        let (own, sel) = &entry_opts[idx];
        let own_expr = own
            .as_deref()
            .filter(|_| !mode.is_single_asset())
            .map(|own| PointExpr::compile_band_math(own, data_bands.source_count()))
            .transpose()?;
        let columns = match (&own_expr, sel) {
            (Some(own), _) => named_or_data(own, data_bands),
            (None, Some(sel)) => {
                let nb = data_bands.source_count();
                if let Some(&b) = sel.iter().find(|&&b| b == 0 || b > nb) {
                    return Err(TilerError::band_out_of_range(usize::from(b), nb.into()));
                }
                if mode.is_single_asset() {
                    // The expression is rewritten to the file's own bands.
                    all_bands(data_bands)
                } else {
                    sel.clone()
                }
            }
            (None, None) => point_bands[idx]
                .selection(cog)
                .unwrap_or_else(|| data_bands.iter().collect()),
        };
        if opts.asset_as_band {
            crate::stac::server_helpers::validate_asset_as_band_single(
                name,
                own.as_deref(),
                sel.as_deref(),
                columns.len(),
            )?;
        }
        let stacked = match own_expr {
            Some(ref own) => vec![0; own.output_count()],
            None => columns.clone(),
        };
        assets.push((own_expr, columns, stacked));
    }
    let effective_expr = match (opts.expr_raw, &mode) {
        (Some(expr), PointStackMode::Named) => {
            let stacked: Vec<_> = assets.iter().map(|(_, _, s)| s.clone()).collect();
            Some(crate::stac::server_helpers::rewrite_named_stac_point_expr(
                expr, &names, &stacked,
            )?)
        }
        (Some(expr), PointStackMode::SingleAsset { pick: Some(sel) }) => Some(
            crate::stac::server_helpers::rewrite_picked_point_expr(expr, &names, sel, route_mode)?,
        ),
        _ => rewritten_expr,
    };
    let stack_len: usize = assets.iter().map(|(_, _, stacked)| stacked.len()).sum();
    let expr = effective_expr
        .map(|raw| {
            let whole = mode.is_single_asset() && (mode.pick().is_some() || !opts.asset_as_band);
            let data_bands = match cogs.as_slice() {
                [only] if whole => DefaultBands::of(only.index.full_res()),
                _ => (stack_len as u16).into(),
            };
            PointExpr::compile(&raw, mode.preset_bidx(route_mode, opts.bidx), data_bands)
        })
        .transpose()?;
    let pick = (expr.is_none()
        && !opts.bidx.is_empty()
        && entry_opts.iter().all(|(o, s)| o.is_none() && s.is_none()))
    .then_some(opts.bidx);
    if let Some(&b) = pick
        .iter()
        .copied()
        .flatten()
        .find(|&&b| b == 0 || usize::from(b) > stack_len)
    {
        return Err(TilerError::band_out_of_range(usize::from(b), stack_len));
    }
    // 1-based places on the stack that are wanted; every one when empty.
    let wanted = expr.as_ref().map(PointExpr::named).or(pick).unwrap_or(&[]);

    let mut offset = 0;
    let futs = cogs.into_iter().zip(&assets).map(|(cog, asset)| {
        let (own_expr, columns, stacked) = asset;
        let mut sampled: Vec<u16> = columns
            .iter()
            .enumerate()
            .filter(|&(i, _)| {
                own_expr.is_some()
                    || wanted.is_empty()
                    || wanted.iter().any(|&w| usize::from(w) == offset + i + 1)
            })
            .map(|(_, &b)| b)
            .collect();
        if sampled.is_empty() {
            // Still says which points the asset covers.
            sampled.extend(columns.first());
        }
        offset += stacked.len();
        let ortho_ref = &opts.ortho;
        let unscale = opts.unscale;
        let nodata = opts.nodata;
        let max_blocks = opts.max_batch_blocks;
        async move {
            let ifd_idx = profile_ifd(tiler, &cog, ds_m)?;
            let mat = sample_cog_points_at_ifd_with_ortho(
                tiler,
                &cog,
                lonlat_pts,
                &CogPointSampleOptions {
                    ifd_idx,
                    selected_bands_1based: Some(&sampled),
                    resample,
                    unscale,
                    nodata_override: nodata,
                    max_blocks,
                    ortho: ortho_ref,
                },
            )
            .await?;
            Ok::<_, TilerError>(match own_expr {
                Some(own) => {
                    let source = all_bands(DefaultBands::of(cog.index.full_res()));
                    own.apply(place_sampled_bands(mat, &sampled, &source))
                }
                None => place_sampled_bands(mat, &sampled, columns),
            })
        }
    });
    let ordered = try_join_all(futs).await?;

    let mut stack_rows: Vec<Vec<f64>> = vec![Vec::with_capacity(stack_len); lonlat_pts.len()];
    let mut stack_descs: Vec<String> = Vec::with_capacity(stack_len);
    let mut total_blocks = 0usize;
    let mut max_in_bounds = 0usize;
    for (((name, mat), (own, _)), (own_expr, columns, _)) in
        names.iter().zip(ordered).zip(&entry_opts).zip(&assets)
    {
        total_blocks += mat.blocks_fetched;
        max_in_bounds = max_in_bounds.max(mat.in_bounds_points);
        match own.as_deref().filter(|_| own_expr.is_some()) {
            Some(own) => {
                stack_descs.extend(expression_parts(own).map(|part| format!("{name}_{part}")));
            }
            None if opts.asset_as_band => stack_descs.extend(columns.iter().map(|_| name.clone())),
            // An expression is described by band number, a plain stack by GDAL description.
            None if expr.is_some() => {
                stack_descs.extend(columns.iter().map(|b| format!("{name}_b{b}")));
            }
            None => {
                stack_descs.extend(mat.band_descriptions.iter().map(|d| format!("{name}_{d}")));
            }
        }
        for (stack_row, row) in stack_rows.iter_mut().zip(&mat.rows) {
            stack_row.extend_from_slice(row);
        }
    }
    let matrix = SampledPointMatrix {
        exact_values: Vec::new(),
        band_names: (1..=stack_len).map(|i| format!("b{i}")).collect(),
        band_descriptions: stack_descs,
        rows: stack_rows,
        blocks_fetched: total_blocks,
        in_bounds_points: max_in_bounds,
    };
    match (expr, pick) {
        (Some(expr), _) => Ok(expr.apply(matrix)),
        (None, Some(bidx)) => select_matrix_bands(matrix, bidx),
        (None, None) => Ok(matrix),
    }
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
            cogzilla_proj::lonlat_deg_to_mercator(lon, lat)
        };
        let mut q = build_query([mx, my, mx, my]);
        q.wgs84_bbox = Some([lon, lat, lon, lat]);
        let scenes = catalog.lookup_scenes_3857(&q).await?;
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
                if asset_seen_pts
                    .entry(asset_url.clone())
                    .or_default()
                    .insert(idx)
                {
                    asset_point_indices
                        .entry(asset_url.clone())
                        .or_default()
                        .push(idx);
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
        let names = if opts.pixel_selection == Selection::Count {
            vec!["count".into()]
        } else if opts.expr_raw.is_none() && !opts.bidx.is_empty() {
            let mut names: Vec<_> = opts.bidx.iter().map(|b| format!("b{b}")).collect();
            if opts.pixel_selection.by_last_band() && names.len() > 1 {
                names.pop();
            }
            names
        } else {
            vec!["b1".into()]
        };
        let mut empty = SampledPointMatrix::empty(names.clone(), names, n_pts);
        if opts.pixel_selection == Selection::Count {
            empty.rows = vec![vec![0.0]; n_pts];
        }
        return Ok(empty);
    }

    let is_multi_asset_scene = point_scene_order
        .iter()
        .flatten()
        .any(|scene| scene.len() > 1);
    let single_band_slice = [1u16];
    let band_sel = if is_multi_asset_scene {
        Some(single_band_slice.as_slice())
    } else if opts.expr_raw.is_none() && !opts.bidx.is_empty() {
        Some(opts.bidx)
    } else {
        None
    };
    // Scenes of several assets share one stack; each other scene resolves presets on its own bands.
    let stack_len = opts.assets.len().max(
        point_scene_order
            .iter()
            .flatten()
            .map(Vec::len)
            .max()
            .unwrap_or(1),
    );
    let stack_expr = match opts.expr_raw {
        Some(raw) if is_multi_asset_scene => Some(PointExpr::compile(
            raw,
            opts.bidx,
            (stack_len as u16).into(),
        )?),
        _ => None,
    };
    let bidx = opts.bidx;
    let scene_expr_raw = opts.expr_raw.filter(|_| !is_multi_asset_scene);
    let mut asset_samples: HashMap<String, (SampledPointMatrix, Option<PointExpr>)> =
        HashMap::new();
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
                Err(e) if e.is_fatal() => return Err(e),
                Err(TilerError::Io(e)) => {
                    return Ok((asset_url.clone(), Err(asset_fetch_error(&asset_url, e))));
                }
                Err(e) => return Ok((asset_url, Err(e))),
            };
            let data_bands = DefaultBands::of(cog.index.full_res());
            let expr = match scene_expr_raw
                .map(|raw| PointExpr::compile(raw, bidx, data_bands))
                .transpose()
            {
                Ok(expr) => expr,
                Err(e) => return Ok((asset_url, Err(e))),
            };
            let expr_bands = expr.as_ref().map(|expr| {
                let mut bands = expr.named().to_vec();
                if expr.fills_missing() {
                    // Its value alone does not tell whether the scene has a pixel here.
                    bands.extend(data_bands.iter());
                    bands.sort_unstable();
                    bands.dedup();
                }
                bands
            });
            let ifd_idx = profile_ifd(tiler, &cog, ds_m)?;
            let mat = sample_cog_points_at_ifd_with_ortho(
                tiler,
                &cog,
                &sub_pts,
                &CogPointSampleOptions {
                    ifd_idx,
                    selected_bands_1based: expr_bands.as_deref().or(band_sel),
                    resample,
                    unscale,
                    nodata_override: None,
                    max_blocks,
                    ortho: ortho_ref,
                },
            )
            .await?;
            let mut mat = match &expr_bands {
                Some(sampled) => place_sampled_bands(mat, sampled, &all_bands(data_bands)),
                None => mat,
            };
            mat.band_descriptions.clone_from(&mat.band_names);
            Ok((asset_url, Ok((mat, expr))))
        }
    });
    let sampled_assets = try_join_all(futs).await?;

    for (asset_url, res) in sampled_assets {
        match res {
            Ok((mat, expr)) => {
                opened_any = true;
                total_blocks += mat.blocks_fetched;
                max_in_bounds = max_in_bounds.max(mat.in_bounds_points);
                if !is_multi_asset_scene && ref_names.is_none() {
                    ref_names = Some(match &expr {
                        Some(expr) => (
                            (1..=expr.output_count()).map(|i| format!("b{i}")).collect(),
                            expr.describe(&mat.band_descriptions),
                        ),
                        None => (mat.band_names.clone(), mat.band_descriptions.clone()),
                    });
                }
                asset_samples.insert(asset_url, (mat, expr));
            }
            Err(e) => {
                last_open_err = Some(e);
            }
        }
    }

    if !opened_any && let Some(err) = last_open_err {
        return Err(err);
    }

    let (mut band_names, mut band_descriptions) = if is_multi_asset_scene {
        let bnames: Vec<String> = (1..=stack_len).map(|i| format!("b{i}")).collect();
        let bdescs: Vec<String> = (0..stack_len)
            .map(|i| {
                opts.assets
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| format!("b{}", i + 1))
            })
            .collect();
        match &stack_expr {
            Some(expr) => (
                (1..=expr.output_count()).map(|i| format!("b{i}")).collect(),
                expr.describe(&bdescs),
            ),
            None => (bnames, bdescs),
        }
    } else {
        ref_names.unwrap_or_else(|| (vec!["b1".into()], vec!["b1".into()]))
    };
    let fold_nb = band_names.len().max(1);

    let mut scene_local_pos: HashMap<String, HashMap<usize, usize>> = HashMap::new();
    for (url, idxs) in &asset_point_indices {
        let mut m = HashMap::with_capacity(idxs.len());
        for (slot, &pt_i) in idxs.iter().enumerate() {
            m.insert(pt_i, slot);
        }
        scene_local_pos.insert(url.clone(), m);
    }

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
        let mut fold = Fold::<f64>::try_new(opts.pixel_selection, fold_nb, 1, opts.quality_expr)
            .map_err(|e| TilerError::BadRequest(e.to_string()))?;
        if let Some(nd) = opts.nodata {
            fold = fold.absent_as(nd);
        }
        let mut stacked = Vec::with_capacity(stack_len);
        for scene_hrefs in scenes {
            let (row, expr): (&[f64], _) = if scene_hrefs.len() == 1 {
                let url = &scene_hrefs[0];
                let Some((mat, expr)) = asset_samples.get(url) else {
                    continue;
                };
                let Some(&local_i) = scene_local_pos.get(url).and_then(|m| m.get(&pt_i)) else {
                    continue;
                };
                let r = &mat.rows[local_i];
                let expr = expr.as_ref().or(stack_expr.as_ref());
                let fits = match expr {
                    Some(expr) => expr.named().iter().all(|&b| usize::from(b) <= r.len()),
                    None => r.len() == fold_nb,
                };
                if !fits {
                    continue;
                }
                (r, expr)
            } else if scene_hrefs.len() == stack_len {
                stacked.clear();
                for url in scene_hrefs {
                    if let Some((mat, _)) = asset_samples.get(url)
                        && let Some(&local_i) = scene_local_pos.get(url).and_then(|m| m.get(&pt_i))
                        && let Some(&v) = mat.rows[local_i].first()
                    {
                        stacked.push(v);
                    } else {
                        break;
                    }
                }
                if stacked.len() != stack_len {
                    continue;
                }
                (&stacked, stack_expr.as_ref())
            } else {
                continue;
            };
            if let Some(expr) = expr {
                let hidden = row.iter().all(|v| v.is_nan());
                let Some(values) = expr.eval(row).filter(|_| !hidden) else {
                    continue;
                };
                expr_row.clear();
                expr_row.extend(values);
                fold.add(expr_row.iter().copied(), false);
            } else {
                fold.add(row.iter().copied(), false);
            }
            if fold.is_done() {
                break;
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
        exact_values: Vec::new(),
        band_names,
        band_descriptions,
        rows: out_rows,
        blocks_fetched: total_blocks,
        in_bounds_points: max_in_bounds,
    };
    Ok(matrix)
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
    sample_zarr_points_bands_json_with_complex_mode(
        store,
        array_prefix,
        meta,
        x_axis,
        y_axis,
        geo,
        bands,
        raw_coords,
        coord_crs,
        resample,
        unscale,
        nodata,
        expression,
        max_batch_points,
        max_batch_blocks,
        map_zarr_err,
        None,
    )
    .await
}

/// [`sample_zarr_points_bands_json`] with a projection for complex arrays.
#[cfg(feature = "zarr")]
#[allow(clippy::too_many_arguments)]
pub async fn sample_zarr_points_bands_json_with_complex_mode(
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
    complex_mode: Option<cogzilla_raster::ComplexMode>,
) -> Result<serde_json::Value, TilerError> {
    let lonlat_pts = normalize_batch_coords(raw_coords, coord_crs, max_batch_points)?;
    let mat = sample_zarr_points_bands_with_complex_mode(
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
        complex_mode,
    )
    .await
    .map_err(map_zarr_err)?;
    let mat = apply_batch_expression(mat, expression)?;
    Ok(build_points_response_json(raw_coords, &mat))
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
    finish_zarr_profile_bands_json_with_complex_mode(
        store,
        array_prefix,
        meta,
        x_axis,
        y_axis,
        geo,
        bands,
        prof,
        resample,
        unscale,
        nodata,
        expression,
        max_batch_blocks,
        map_zarr_err,
        None,
    )
    .await
}

/// [`finish_zarr_profile_bands_json`] with a projection for complex arrays.
#[cfg(feature = "zarr")]
#[allow(clippy::too_many_arguments)]
pub async fn finish_zarr_profile_bands_json_with_complex_mode(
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
    complex_mode: Option<cogzilla_raster::ComplexMode>,
) -> Result<serde_json::Value, TilerError> {
    let mat = sample_zarr_points_bands_with_complex_mode(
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
        complex_mode,
    )
    .await
    .map_err(map_zarr_err)?;
    let mat = apply_batch_expression(mat, expression)?;
    build_profile_response_json(prof, &mat)
}

#[cfg(test)]
mod tests;
