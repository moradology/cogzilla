//! Native-grid exact zonal statistics for multi-COG expressions and mosaic folds,
//! plus `GeoBox`-aligned zone label burning.
//!
//! Polygon statistics use [`crate::CoverageModel::ExactAreaFraction`].

use std::sync::Arc;

use cogzilla_io::OpenedCog;
#[cfg(feature = "mosaic")]
use cogzilla_kernel::pixel_selection::{Fold, Selected, Selection};
use cogzilla_proj::CrsModel;
use cogzilla_rt::WorkingMemorySite;
use cogzilla_tiff::PlanarConfig;
use cogzilla_tms::GeoBox;
use cogzilla_zonal::{BurnMode, BurnedLabels, ZoneFeature};
use cogzilla_zonal::{HistDtype, PolygonMask, StatsOptions, geom_kind_for_mask};
use futures_util::future::try_join_all;

#[cfg(feature = "mosaic")]
use crate::array_type::DtypeRule;
use crate::bbox::grid::validate_multi_cog_grid;
use crate::block_store::CogBlockStore;
use crate::cog::block_in_place_if_multithread;
use crate::context::TilerContext;
use crate::error::TilerError;
#[cfg(feature = "mosaic")]
use crate::mosaic::fold::{FoldStep, OpenFold};
#[cfg(feature = "mosaic")]
use crate::output::select::DefaultBands;
#[cfg(feature = "mosaic")]
use crate::work::resize_lease_checked;
use crate::work::{
    Admitted, acquire_lease_checked, exact_zonal_eval_bytes, ifd_decoded_blocks_bytes,
};
use crate::zonal_native::{
    ExactGeomContext, ExactWindowAdmission, ExactWindowCaps, TileWindow, admit_exact_window,
    empty_zonal_stats_json, needed_expr_bands, scale_offset_f64, stitch_parallel,
};
#[cfg(feature = "mosaic")]
use crate::zonal_native::{MAX_EXACT_BLOCKS, band_description, select_default_bands};

pub use crate::zonal_native::compute_native_exact_polygon_stats;

/// Burn vector zone features onto a [`GeoBox`] grid, delegating to [`cogzilla_zonal::burn_zones_to_grid`].
pub fn burn_zones_to_geobox(
    geobox: &GeoBox,
    features: &[ZoneFeature],
    source_crs: &CrsModel,
    mode: BurnMode<'_>,
) -> Result<BurnedLabels, TilerError> {
    cogzilla_zonal::burn_zones_to_grid(
        &geobox.crs,
        geobox.affine,
        geobox.width,
        geobox.height,
        features,
        source_crs,
        mode,
    )
    .map_err(Into::into)
}

/// Estimate peak transient working memory (bytes) for [`compute_native_exact_multi_cog_expr_stats`]:
/// `max(pinned_tiles + stitched_planes, stitched_planes + eval_planes + exact_zonal_eval_bytes)`.
fn estimate_multi_cog_expr_working_bytes(
    cogs: &[Arc<OpenedCog>],
    ifd_idx: usize,
    ref_slots: &[u16],
    expr_count: usize,
    win: &TileWindow,
    area_weighted: bool,
) -> Option<u64> {
    let n_blocks = win.blocks_x.checked_mul(win.blocks_y)?;
    let mut pinned_tiles_bytes: u64 = 0;
    for &b1 in ref_slots {
        let asset_ifd = &cogs[(b1 - 1) as usize].index.ifds[ifd_idx];
        pinned_tiles_bytes =
            pinned_tiles_bytes.checked_add(ifd_decoded_blocks_bytes(asset_ifd, n_blocks)?)?;
    }
    let stitched_bytes =
        cogzilla_rt::checked_working_bytes(&[win.n_px, ref_slots.len().max(1), 4])?;
    let eval_planes_bytes = cogzilla_rt::checked_working_bytes(&[win.n_px, expr_count.max(1), 4])?;
    let eval_bytes =
        exact_zonal_eval_bytes(win.win_w, win.r1.saturating_sub(win.r0), area_weighted)?;
    let fetch_peak = pinned_tiles_bytes.checked_add(stitched_bytes)?;
    let stats_peak = stitched_bytes
        .checked_add(eval_planes_bytes)?
        .checked_add(eval_bytes)?;
    Some(fetch_peak.max(stats_peak))
}

#[cfg(feature = "mosaic")]
fn max_mosaic_asset_tile_bytes(
    cogs: &[Arc<OpenedCog>],
    ifd_idx: usize,
    nb: usize,
    win: &TileWindow,
) -> Option<u64> {
    let grid_blocks = win.blocks_x.checked_mul(win.blocks_y)?;
    let mut max_bytes: u64 = 0;
    for cog in cogs {
        let asset_ifd = &cog.index.ifds[ifd_idx];
        let asset_blocks = if matches!(asset_ifd.planar_config, PlanarConfig::Planar) {
            nb.checked_mul(grid_blocks)?
        } else {
            grid_blocks
        };
        max_bytes = max_bytes.max(ifd_decoded_blocks_bytes(asset_ifd, asset_blocks)?);
    }
    Some(max_bytes)
}

#[cfg(feature = "mosaic")]
fn estimate_mosaic_fold_working_bytes(
    method: Selection,
    scenes: usize,
    nb: usize,
    scene_bytes: usize,
    win: &TileWindow,
    max_asset_tile_bytes: u64,
    area_weighted: bool,
) -> Option<u64> {
    let scene_bytes = scene_bytes as u64;
    let fold_working = Fold::<f32>::working_bytes(method, nb, win.n_px) as u64;
    let fold_held = Fold::<f32>::held_bytes(method, scenes, nb, win.n_px) as u64;
    let fold_peak = scene_bytes
        .checked_add(fold_working)?
        .checked_add(fold_held)?
        .checked_add(max_asset_tile_bytes)?;
    let eval_peak = scene_bytes.checked_add(exact_zonal_eval_bytes(
        win.win_w,
        win.r1.saturating_sub(win.r0),
        area_weighted,
    )?)?;
    Some(fold_peak.max(eval_peak))
}

/// Parameters for [`compute_native_exact_multi_cog_expr_stats`].
#[derive(Debug, Clone, Copy)]
pub struct MultiCogExprStatsParams<'a> {
    /// Optional 1-based band index per COG slot (defaults to band 1 when `None`).
    pub slot_bands: Option<&'a [u16]>,
    /// Target polygon/line/point geometry mask.
    pub pm: &'a PolygonMask,
    /// Maximum window dimension when downsampling via overviews.
    pub max_size: u32,
    /// Whether to apply band scale/offset unscaling.
    pub unscale: bool,
    /// Optional nodata override.
    pub nodata_override: Option<f64>,
    /// Compiled expressions `(description, program)` to evaluate.
    pub exprs: &'a [(String, crate::ExprProgram)],
    /// Statistics computation options.
    pub opts: &'a StatsOptions,
}

/// Compute exact analytical coverage-weighted & ellipsoidal area-weighted expression statistics
/// across 1 or more same-grid STAC assets (`cogs[0]` = `b1`, `cogs[1]` = `b2`, ...) on their
/// native pixel grid. Returns `Ok(None)` if `cogs` have heterogeneous grids (so the caller can
/// fall back to reprojected bbox rendering).
pub async fn compute_native_exact_multi_cog_expr_stats<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    params: &MultiCogExprStatsParams<'_>,
) -> Result<Option<serde_json::Value>, TilerError> {
    let MultiCogExprStatsParams {
        slot_bands,
        pm,
        max_size,
        unscale,
        nodata_override,
        exprs,
        opts,
    } = *params;
    if cogs.is_empty() {
        return Err(TilerError::BadRequest("no assets provided".into()));
    }
    let primary = &cogs[0];
    let crs = ctx.get_or_build_crs(primary)?;
    if cogs.len() == 1 && slot_bands.is_none() {
        let mut opts_e = opts.clone();
        opts_e.expressions = Some(crate::ExprProgram::unwrap_all(exprs.to_vec()));
        return compute_native_exact_polygon_stats(
            ctx,
            primary,
            &crs,
            pm,
            max_size,
            unscale,
            nodata_override,
            &opts_e,
        )
        .await;
    }

    let slot_band = |slot: usize| {
        slot_bands
            .and_then(|s| s.get(slot))
            .map_or(0, |&b| usize::from(b.saturating_sub(1)))
    };
    let geom_kind = geom_kind_for_mask(pm);
    let ref_slots = needed_expr_bands(exprs);

    let (ifd_idx, proj) = match admit_exact_window(
        &primary.index.ifds,
        pm,
        &crs,
        max_size,
        opts,
        ExactWindowCaps {
            block_multiplier: Some(ref_slots.len().max(1)),
            retained_bands: Some(ref_slots.len()),
        },
        |i| validate_multi_cog_grid(cogs, i).is_ok(),
    )? {
        ExactWindowAdmission::Empty => {
            let entries = exprs
                .iter()
                .enumerate()
                .map(|(ei, (desc, _))| (format!("b{}", ei + 1), desc.clone()));
            return Ok(Some(empty_zonal_stats_json(entries, geom_kind, opts)));
        }
        ExactWindowAdmission::FallbackToResampled => return Ok(None),
        ExactWindowAdmission::Admitted(idx, proj) => (idx, *proj),
    };

    let ifd = &primary.index.ifds[ifd_idx];
    let win = TileWindow::from_proj(ifd, &proj);
    let base_indices = win.plane_indices(ifd, 0);

    for &b1 in &ref_slots {
        if (b1 as usize) == 0 || (b1 as usize) > cogs.len() {
            return Err(TilerError::BadRequest(format!(
                "expression band b{b1} out of range for {} asset(s)",
                cogs.len()
            )));
        }
    }

    // Reserve peak working memory BEFORE issuing concurrent COG tile fetches (#1904).
    let mut work_lease = acquire_lease_checked(
        &ctx.working_mem,
        WorkingMemorySite::NativeZonal,
        estimate_multi_cog_expr_working_bytes(
            cogs,
            ifd_idx,
            &ref_slots,
            exprs.len(),
            &win,
            opts.area_weighted,
        ),
    )?;

    let fetch_futs = ref_slots.iter().map(|&b1| {
        let slot = (b1 - 1) as usize;
        let asset_cog = &cogs[slot];
        let plane = slot_band(slot);
        let asset_ifd = &asset_cog.index.ifds[ifd_idx];
        let idx_vec = if slot_bands.is_some()
            && plane > 0
            && matches!(asset_ifd.planar_config, PlanarConfig::Planar)
        {
            win.plane_indices(asset_ifd, plane as u16)
        } else {
            base_indices.clone()
        };
        async move {
            let tiles = ctx.get_blocks(asset_cog, ifd_idx, &idx_vec).await?;
            Ok::<_, TilerError>((b1, slot, tiles))
        }
    });
    let fetched = try_join_all(fetch_futs).await?;

    let probe = crate::work::current_cancel_probe();
    let band_bufs: Vec<(u16, Vec<f32>)> =
        stitch_parallel(&fetched, win.n_px, &|_, (b1, slot, tiles)| {
            let asset_cog = &cogs[*slot];
            let asset_ifd = &asset_cog.index.ifds[ifd_idx];
            let b0 = slot_band(*slot);
            let in_block = if slot_bands.is_none()
                || matches!(asset_ifd.planar_config, PlanarConfig::Planar)
            {
                0
            } else {
                b0
            };
            let px = win.stitch_tiles(
                &probe,
                tiles,
                crate::zonal_native::StitchTileSpec {
                    band_in_tile: in_block,
                    tile_w: asset_ifd.tile_width as usize,
                    tile_h: asset_ifd.tile_height as usize,
                    eff_nodata: nodata_override.or_else(|| {
                        asset_cog
                            .index
                            .nodata_f64
                            .or_else(|| asset_cog.index.nodata.map(f64::from))
                    }),
                    scale_off: scale_offset_f64(asset_cog, b0, unscale),
                },
            )?;
            Ok::<_, cogzilla_rt::WorkError>((*b1, px))
        })
        .into_iter()
        .collect::<Result<_, _>>()?;
    drop(fetched);
    // Shrink lease now that decoded source tiles are dropped; keep planes + eval + reducer
    // bound to the CPU worker job via `Admitted<J>` until evaluation completes (#1904).
    let post_stitch_bytes = cogzilla_rt::checked_working_bytes(&[
        win.n_px,
        band_bufs.len().saturating_add(exprs.len().max(1)),
        4,
    ])
    .and_then(|b| {
        b.checked_add(exact_zonal_eval_bytes(
            win.win_w,
            win.r1.saturating_sub(win.r0),
            opts.area_weighted,
        )?)
    })
    .unwrap_or(u64::MAX);
    work_lease.shrink_to(post_stitch_bytes);
    let admitted_bufs = Admitted::with_lease(band_bufs, work_lease);

    let crs_owned = crs.clone();
    let p2c = ifd.pixel_to_crs;
    let opts_owned = opts.clone();
    let exprs_owned = exprs.to_vec();
    let band_dtype = if cogs.iter().all(|c| {
        cogzilla_zonal::hist_dtype_for(c.index.ifds[ifd_idx].sample_type, unscale)
            == HistDtype::Float32
    }) {
        HistDtype::Float32
    } else {
        HistDtype::Float64
    };
    let gpu_opt = ctx.gpu.cloned();
    let gpu_stats_counter = Arc::clone(&ctx.stats);
    let gcp_poly = ifd.gcp_poly.clone();
    let compute_cpu = move || -> Result<serde_json::Value, cogzilla_zonal::ZonalError> {
        let (band_bufs, _work_lease) = admitted_bufs.into_parts();
        let geom = ExactGeomContext::build(&proj, &crs_owned, &p2c, gcp_poly.as_deref())?;
        geom.eval_expr_stats(
            &band_bufs,
            &exprs_owned,
            &opts_owned,
            band_dtype,
            gpu_opt.as_deref(),
            &gpu_stats_counter,
        )
    };

    let val = block_in_place_if_multithread(win.n_px >= 65_536, compute_cpu)
        .map_err(|e| TilerError::BadRequest(e.to_string()))?;
    Ok(Some(val))
}

/// Parameters for [`compute_native_exact_mosaic_fold_stats`].
#[cfg(feature = "mosaic")]
#[derive(Debug, Clone, Copy)]
pub struct MosaicFoldStatsParams<'a> {
    /// Target polygon/line/point geometry mask.
    pub pm: &'a PolygonMask,
    /// Maximum window dimension when downsampling via overviews.
    pub max_size: u32,
    /// Whether to apply band scale/offset unscaling.
    pub unscale: bool,
    /// Optional nodata override.
    pub nodata_override: Option<f64>,
    /// Pixel-selection / compositing method.
    pub method: Selection,
    /// Optional quality expression for `QualityHigh` / `QualityLow` selection.
    pub quality_expr: Option<&'a str>,
    /// Maximum working buffer size in bytes.
    pub max_fold_bytes: usize,
    /// Statistics computation options.
    pub opts: &'a StatsOptions,
}

/// Exact analytical zonal statistics for a mosaic polygon/line/point query when all
/// contributing assets share one native pixel grid (always true for a single-asset mosaic).
#[cfg(feature = "mosaic")]
pub async fn compute_native_exact_mosaic_fold_stats<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    assets: &[(String, Arc<OpenedCog>)],
    params: &MosaicFoldStatsParams<'_>,
) -> Result<Option<(serde_json::Value, Vec<String>)>, TilerError> {
    compute_native_exact_mosaic_fold_stats_with_style(ctx, assets, params, None).await
}

#[cfg(feature = "mosaic")]
pub(crate) async fn compute_native_exact_mosaic_fold_stats_with_style<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    assets: &[(String, Arc<OpenedCog>)],
    params: &MosaicFoldStatsParams<'_>,
    direct_style: Option<&crate::plan::RenderStyle>,
) -> Result<Option<(serde_json::Value, Vec<String>)>, TilerError> {
    let MosaicFoldStatsParams {
        pm,
        max_size,
        unscale,
        nodata_override,
        method,
        quality_expr,
        max_fold_bytes,
        opts,
    } = *params;
    if assets.is_empty() {
        return Ok(None);
    }
    let primary = &assets[0].1;
    let crs = ctx.get_or_build_crs(primary)?;

    if assets.len() == 1
        && !matches!(
            method,
            Selection::Count
                | Selection::Stdev
                | Selection::Iqr
                | Selection::LastBandHigh
                | Selection::LastBandLow
                | Selection::QualityHigh
                | Selection::QualityLow
        )
    {
        let Some(stats) = compute_native_exact_polygon_stats(
            ctx,
            primary,
            &crs,
            pm,
            max_size,
            unscale,
            nodata_override,
            opts,
        )
        .await?
        else {
            return Ok(None);
        };
        return Ok(Some((stats, vec![assets[0].0.clone()])));
    }

    let cogs: Vec<Arc<OpenedCog>> = assets.iter().map(|(_, c)| c.clone()).collect();
    if cogs.iter().any(|c| c.index.full_res().gcp_poly.is_some())
        || (!unscale
            && cogs
                .iter()
                .any(|c| c.index.full_res().sample_type.needs_f64()))
        || validate_multi_cog_grid(&cogs, 0).is_err()
    {
        return Ok(None);
    }

    let full = primary.index.full_res();
    let expressions = opts
        .expressions
        .as_deref()
        .map(crate::ExprProgram::wrap_all);
    let operands = expressions.as_deref().map(needed_expr_bands);
    // `quality_expr` numbers the data bands, which need not be the bands the output names.
    let score_planes = if operands.is_some() && method.accepts_quality_expr() {
        usize::from(DefaultBands::of(full).count())
    } else {
        0
    };
    // Bands to read of a scene: those scored, then those of the output not among them.
    let scene_bands = |ifd: &cogzilla_tiff::IfdMeta| match &operands {
        Some(operands) => {
            let mut bands: Vec<u16> = DefaultBands::of(ifd).iter().take(score_planes).collect();
            for &b in operands {
                if !bands.contains(&b) {
                    bands.push(b);
                }
            }
            bands
        }
        None => select_default_bands(ifd, opts.bidx.as_deref()),
    };
    let mut sel_bands = scene_bands(full);
    for &b1 in &sel_bands {
        if b1 == 0 || b1 > full.samples_per_pixel {
            return Err(TilerError::band_out_of_range(
                usize::from(b1),
                usize::from(full.samples_per_pixel),
            ));
        }
    }
    if method == Selection::Count && expressions.is_none() {
        sel_bands.truncate(1);
    }
    let nb = expressions.as_ref().map_or(sel_bands.len(), Vec::len);
    // Scenes with alpha in different places may share fewer bands between score and output.
    let inputs = if score_planes > 0 {
        cogs.iter()
            .map(|c| scene_bands(c.index.full_res()).len())
            .max()
            .unwrap_or(0)
    } else {
        sel_bands.len()
    };
    if nb == 0 {
        return Ok(None);
    }
    if method.by_last_band() && nb < 2 {
        return Err(TilerError::BadRequest(
            "pixel_selection by the last band needs at least two bands".into(),
        ));
    }

    let band_descs: Vec<String> = sel_bands
        .iter()
        .map(|&b| band_description(primary, b))
        .collect();
    let geom_kind = geom_kind_for_mask(pm);
    let out_key_desc = |bi: usize| {
        if method == Selection::Count {
            ("b1".to_string(), "count".to_string())
        } else if let Some(exprs) = &expressions {
            (format!("b{}", bi + 1), exprs[bi].0.clone())
        } else {
            (format!("b{}", sel_bands[bi]), band_descs[bi].clone())
        }
    };
    let empty_result = || {
        let out_nb = if method == Selection::Count {
            1
        } else if method.by_last_band() {
            nb.saturating_sub(1).max(1)
        } else {
            nb
        };
        empty_zonal_stats_json((0..out_nb).map(out_key_desc), geom_kind, opts)
    };

    let (ifd_idx, proj) = match admit_exact_window(
        &primary.index.ifds,
        pm,
        &crs,
        max_size,
        opts,
        ExactWindowCaps {
            block_multiplier: None,
            retained_bands: None,
        },
        |i| validate_multi_cog_grid(&cogs, i).is_ok(),
    )? {
        ExactWindowAdmission::Empty => return Ok(Some((empty_result(), Vec::new()))),
        ExactWindowAdmission::FallbackToResampled => return Ok(None),
        ExactWindowAdmission::Admitted(idx, proj) => (idx, *proj),
    };
    if method == Selection::Count && proj.clipped_outside() {
        return Ok(None);
    }

    let ifd = &primary.index.ifds[ifd_idx];
    let win = TileWindow::from_proj(ifd, &proj);
    // Keep the source planes alive alongside the expression outputs until the
    // fold consumes this scene (quality selection scores the source planes).
    let output_planes = if expressions.is_some() { nb } else { 0 };
    let scene_samples = inputs
        .saturating_add(output_planes)
        .checked_mul(win.n_px)
        .ok_or_else(|| TilerError::BadRequest("pixel_selection buffer size overflow".into()))?;
    let scene_bytes = scene_samples
        .checked_mul(4)
        .ok_or_else(|| TilerError::BadRequest("pixel_selection buffer size overflow".into()))?;
    if scene_bytes > max_fold_bytes {
        return Err(TilerError::BadRequest(format!(
            "pixel_selection working buffer exceeds memory budget ({} MiB limit); reduce max_size or band count",
            max_fold_bytes / (1024 * 1024)
        )));
    }
    Fold::<f32>::check_working_limit(
        method,
        nb,
        win.n_px,
        max_fold_bytes,
        "max_size or band count",
    )?;
    Fold::<f32>::check_held_limit(
        method,
        1,
        nb,
        win.n_px,
        max_fold_bytes,
        "max_size or band count",
    )?;

    let grid_blocks = win.blocks_x.saturating_mul(win.blocks_y);
    let any_planar = cogs
        .iter()
        .any(|c| matches!(c.index.ifds[ifd_idx].planar_config, PlanarConfig::Planar));
    let max_per_asset_blocks = if any_planar {
        inputs.saturating_mul(grid_blocks)
    } else {
        grid_blocks
    };
    if grid_blocks > MAX_EXACT_BLOCKS || max_per_asset_blocks > MAX_EXACT_BLOCKS {
        return Ok(None);
    }

    // Reserve working memory BEFORE allocating `Fold` / `scene_buf` or fetching tiles (#1904).
    let max_asset_tile_bytes = max_mosaic_asset_tile_bytes(&cogs, ifd_idx, inputs, &win);
    let init_est = max_asset_tile_bytes.and_then(|t| {
        estimate_mosaic_fold_working_bytes(method, 1, nb, scene_bytes, &win, t, opts.area_weighted)
    });
    let mut work_lease =
        acquire_lease_checked(&ctx.working_mem, WorkingMemorySite::NativeZonal, init_est)?;
    let max_asset_tile_bytes = max_asset_tile_bytes.unwrap_or(0);

    let absent = nodata_override
        .or(primary.index.nodata_f64)
        .or_else(|| primary.index.nodata.map(f64::from))
        .unwrap_or(0.0) as f32;
    let mut fold_step = FoldStep::Continue(OpenFold::new(
        Fold::<f32>::try_new_with_score_bands(
            method,
            nb,
            if expressions.is_some() {
                score_planes
            } else {
                nb
            },
            win.n_px,
            quality_expr,
        )?
        .absent_as(absent),
        ifd.sample_type,
        DtypeRule::of(ifd.sample_type),
    ));
    let mut used_assets: Vec<String> = Vec::new();
    let mut scene_buf = vec![f32::NAN; scene_samples];

    for (scene_i, (url, asset_cog)) in assets.iter().enumerate() {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        if scene_i > 0 {
            tokio::task::consume_budget().await;
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        let _ = scene_i;
        let asset_ifd = &asset_cog.index.ifds[ifd_idx];
        let mut planes = scene_bands(asset_ifd);
        if operands.is_none() {
            planes.truncate(inputs);
        }
        if (operands.is_none() && planes.len() < inputs)
            || usize::from(DefaultBands::of(asset_ifd).count()) < score_planes
            || planes.iter().any(|&b1| b1 > asset_ifd.samples_per_pixel)
        {
            continue;
        }
        let scene_rule = DtypeRule::of(asset_ifd.sample_type);
        let scene_integer = scene_rule.is_all_integer()
            && match direct_style {
                Some(style) => {
                    crate::plan::dims::reads_whole_numbers(unscale, style, asset_ifd.sample_type)
                }
                None => expressions.is_none() && !unscale,
            };
        let scene_count = used_assets.len() + 1;
        Fold::<f32>::check_held_limit(
            method,
            scene_count,
            nb,
            win.n_px,
            max_fold_bytes,
            "max_size or band count",
        )?;
        if scene_count > 1 {
            resize_lease_checked(
                &ctx.working_mem,
                &mut work_lease,
                WorkingMemorySite::NativeZonal,
                estimate_mosaic_fold_working_bytes(
                    method,
                    scene_count,
                    nb,
                    scene_bytes,
                    &win,
                    max_asset_tile_bytes,
                    opts.area_weighted,
                ),
            )?;
        }
        scene_buf.fill(f32::NAN);
        let eff_nodata = nodata_override.or_else(|| {
            asset_cog
                .index
                .nodata_f64
                .or_else(|| asset_cog.index.nodata.map(f64::from))
        });
        let (all_tiles, is_planar) = win
            .fetch_cog_tiles(ctx, asset_cog, ifd_idx, &planes)
            .await?;
        let per_plane = win.blocks_x * win.blocks_y;
        for (plane_i, &b1) in planes.iter().enumerate() {
            let b0 = (b1 - 1) as usize;
            let (slice, band_in_tile) = if is_planar {
                (
                    &all_tiles[plane_i * per_plane..(plane_i + 1) * per_plane],
                    0,
                )
            } else {
                (&all_tiles[..], b0)
            };
            let dst_plane = &mut scene_buf[plane_i * win.n_px..(plane_i + 1) * win.n_px];
            win.stitch_tiles_into(
                &crate::work::current_cancel_probe(),
                slice,
                crate::zonal_native::StitchTileSpec {
                    band_in_tile,
                    tile_w: win.tw,
                    tile_h: win.th,
                    eff_nodata,
                    scale_off: scale_offset_f64(asset_cog, b0, unscale),
                },
                dst_plane,
            )?;
        }
        let FoldStep::Continue(open) = fold_step else {
            break;
        };
        fold_step = if let Some(exprs) = &expressions {
            let (source, output) = scene_buf.split_at_mut(inputs * win.n_px);
            for ((_, prog), plane) in exprs.iter().zip(output.chunks_exact_mut(win.n_px)) {
                crate::zonal_native::eval_zonal_expr_into(
                    prog,
                    |b| {
                        let offset = planes.iter().position(|&id| id == b)? * win.n_px;
                        Some(&source[offset..offset + win.n_px])
                    },
                    None,
                    plane,
                );
            }
            if direct_style.is_some_and(|style| style.requires_all_rgb_valid()) {
                crate::bbox::mask_expression_outputs(output, win.n_px);
            }
            if method.accepts_quality_expr() {
                open.push_scene_with_score_planes(
                    output.iter().copied(),
                    &source[..score_planes * win.n_px],
                    scene_rule,
                    scene_integer,
                )
            } else {
                open.push_scene(output.iter().copied(), scene_rule, scene_integer)
            }
        } else {
            open.push_scene(scene_buf.iter().copied(), scene_rule, scene_integer)
        };
        used_assets.push(url.clone());
        if fold_step.is_done() {
            break;
        }
    }

    drop(scene_buf);
    let (out_nb, combined): (usize, Vec<f32>) = match fold_step.into_closed().finish_cpu() {
        Some((Selected { bands, values }, _, _)) => (bands, values),
        None => return Ok(Some((empty_result(), used_assets))),
    };
    let post_fold_bytes = cogzilla_rt::checked_working_bytes(&[out_nb, win.n_px, 4])
        .and_then(|b| {
            b.checked_add(exact_zonal_eval_bytes(
                win.win_w,
                win.r1.saturating_sub(win.r0),
                opts.area_weighted,
            )?)
        })
        .unwrap_or(u64::MAX);
    work_lease.shrink_to(post_fold_bytes);
    let admitted_combined = Admitted::with_lease(combined, work_lease);

    let crs_owned = crs.clone();
    let p2c = ifd.pixel_to_crs;
    let gcp_poly = ifd.gcp_poly.clone();
    let opts_owned = opts.clone();
    let compute_cpu = move || -> Result<serde_json::Value, cogzilla_zonal::ZonalError> {
        let (combined, _work_lease) = admitted_combined.into_parts();
        let geom = ExactGeomContext::build(&proj, &crs_owned, &p2c, gcp_poly.as_deref())?;
        let mut out = serde_json::Map::new();
        for bi in 0..out_nb {
            let plane = &combined[bi * win.n_px..(bi + 1) * win.n_px];
            let (key, desc) = out_key_desc(bi);
            out.insert(key, geom.stats_for_plane(plane, &desc, &opts_owned)?);
        }
        Ok(serde_json::Value::Object(out))
    };

    let val = block_in_place_if_multithread(win.n_px >= 65_536, compute_cpu)
        .map_err(|e| TilerError::BadRequest(e.to_string()))?;
    Ok(Some((val, used_assets)))
}

#[cfg(test)]
mod tests;
