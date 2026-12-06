//! Multi-window temporal mosaic composite differencing (`datetime_a`..`datetime_d`)
//! raster compositing and statistics over [`TilerContext`] and [`SceneCatalog`].

use std::sync::Arc;

use cogzilla_catalog::catalog::{SceneCatalog, wgs84_bbox_to_3857};
use cogzilla_kernel::pixel_selection::{Fold, Selected, Selection};
use cogzilla_io::OpenedCog;
use cogzilla_kernel::expr_vm::ExprProgram;
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_catalog::coverage::SampleGrid;
use cogzilla_zonal::{PolygonMask, StatsOptions};
use serde_json::{Map, Value};

use crate::band_stats::compute_f32_band_stats_with_context;
use crate::bbox::render_crs_bbox_style_with_ortho;
use crate::block_store::CogBlockStore;
use crate::ortho::OrthoOptions;
use crate::cog::TilerContext;
use crate::plan::RenderStyle;
use crate::error::TilerError;
use crate::mosaic::fold::SceneErrorTracker;
use crate::stac::item::{
    EpochFootprintMode, inspect_temporal_window_expr, rewrite_temporal_window_expr,
};
use crate::stac::server_helpers::{aspect_preserving_dims, expression_parts, resolve_query_dims};

pub use crate::plan::TemporalWindow;

/// Result of compositing 2..=4 temporal windows and evaluating a cross-window expression.
#[derive(Debug)]
pub struct TemporalComposite {
    pub selected: Selected,
    pub used_assets: Vec<String>,
    /// `t{k}:{url}` labels of scenes skipped as unreadable (non-fatal I/O) while compositing.
    pub failed_assets: Vec<String>,
    pub expr_descs: Vec<String>,
}

/// Request options for temporal window raster compositing.
#[derive(Debug, Clone)]
pub struct TemporalRasterOpts<'a> {
    pub expr_raw: &'a str,
    pub bidx: &'a [u16],
    pub assets: &'a [String],
    pub unscale: bool,
    pub nodata: Option<f64>,
    pub quality_expr: Option<&'a str>,
    pub max_median_buffer_bytes: usize,
}

pub fn cache_key_for_windows(
    base_key: &str,
    windows: &[TemporalWindow],
    window_urls: &[Vec<String>],
) -> String {
    let win_part: Vec<String> = windows
        .iter()
        .zip(window_urls)
        .enumerate()
        .map(|(i, (w, urls))| {
            let cap = urls.len().min(64);
            format!(
                "t{}:dt={}:ps={}:u=[{}]",
                i + 1,
                w.range.normalized_key(),
                w.selection.name(),
                urls[..cap].join(",")
            )
        })
        .collect();
    format!("{base_key}|twin=[{}]", win_part.join(";"))
}

pub(crate) fn validate_temporal_assets(assets: &[String]) -> Result<(), TilerError> {
    if assets.len() > 1 {
        return Err(TilerError::BadRequest(
            "multi-asset selection is not supported on temporal catalog mosaics; specify a single asset".into(),
        ));
    }
    Ok(())
}

pub(crate) async fn query_catalog_window_with_assets_wgs84(
    catalog: &dyn SceneCatalog,
    window: &TemporalWindow,
    bbox_3857: [f64; 4],
    wgs84_bbox: Option<[f64; 4]>,
    grid: Option<SampleGrid>,
    assets: &[String],
) -> Result<Vec<String>, TilerError> {
    validate_temporal_assets(assets)?;
    let win_grid = (window.selection == Selection::First).then_some(grid).flatten();
    if assets.is_empty() && wgs84_bbox.is_none() {
        catalog
            .query_bbox_3857_in_datetime_async(
                bbox_3857[0],
                bbox_3857[1],
                bbox_3857[2],
                bbox_3857[3],
                &window.range,
                win_grid,
            )
            .await
            .map_err(crate::mosaic::engine::catalog_err_to_tiler)
    } else {
        let q = cogzilla_catalog::CatalogQuery {
            bbox_3857,
            wgs84_bbox,
            grid: win_grid,
            datetime: Some(window.datetime.clone()),
            assets: assets.to_vec(),
            allow_coverage_pruning: win_grid.is_some(),
            ..Default::default()
        };
        let scenes = catalog
            .query_scenes_3857_async(&q)
            .await
            .map_err(crate::mosaic::engine::catalog_err_to_tiler)?;
        Ok(scenes
            .into_iter()
            .filter_map(|s| s.resolve_hrefs(assets, true)?.into_iter().next())
            .collect())
    }
}

pub async fn query_catalog_windows(
    catalog: &dyn SceneCatalog,
    windows: &[TemporalWindow],
    bbox_3857: [f64; 4],
    grid: Option<SampleGrid>,
) -> Result<Vec<Vec<String>>, TilerError> {
    query_catalog_windows_with_assets(catalog, windows, bbox_3857, grid, &[]).await
}

pub(crate) async fn query_catalog_windows_with_assets_wgs84(
    catalog: &dyn SceneCatalog,
    windows: &[TemporalWindow],
    bbox_3857: [f64; 4],
    wgs84_bbox: Option<[f64; 4]>,
    grid: Option<SampleGrid>,
    assets: &[String],
) -> Result<Vec<Vec<String>>, TilerError> {
    validate_temporal_assets(assets)?;
    let mut out = Vec::with_capacity(windows.len());
    for w in windows {
        let urls = query_catalog_window_with_assets_wgs84(
            catalog, w, bbox_3857, wgs84_bbox, grid, assets,
        )
        .await?;
        out.push(urls);
    }
    Ok(out)
}

pub async fn query_catalog_windows_with_assets(
    catalog: &dyn SceneCatalog,
    windows: &[TemporalWindow],
    bbox_3857: [f64; 4],
    grid: Option<SampleGrid>,
    assets: &[String],
) -> Result<Vec<Vec<String>>, TilerError> {
    query_catalog_windows_with_assets_wgs84(catalog, windows, bbox_3857, None, grid, assets).await
}

pub fn check_windows_availability(
    window_urls: &[Vec<String>],
    referenced_epochs: &[usize],
    mode: EpochFootprintMode,
    empty_err: fn() -> TilerError,
) -> Result<(), TilerError> {
    let empty = match mode {
        EpochFootprintMode::Intersection => referenced_epochs
            .iter()
            .any(|&ep| window_urls.get(ep - 1).is_none_or(Vec::is_empty)),
        EpochFootprintMode::Union => referenced_epochs
            .iter()
            .all(|&ep| window_urls.get(ep - 1).is_none_or(Vec::is_empty)),
    };
    if empty {
        return Err(empty_err());
    }
    Ok(())
}

/// Validate `pixel_selection` and `quality_expr` pairing across temporal windows before any
/// scene lookup or empty-window/empty-mask short-circuit.
pub(crate) fn validate_window_quality_expr(
    selections: impl IntoIterator<Item = Selection>,
    quality_expr: Option<&str>,
) -> Result<(), TilerError> {
    let eff_qe = quality_expr.map(str::trim).filter(|s| !s.is_empty());
    let mut requires = None;
    let mut any_accepts = false;
    for sel in selections {
        if sel.requires_quality_expr() && requires.is_none() {
            requires = Some(sel);
        }
        if sel.accepts_quality_expr() {
            any_accepts = true;
        }
    }
    if let Some(sel) = requires
        && eff_qe.is_none()
    {
        return Err(TilerError::BadRequest(format!(
            "pixel_selection={} requires quality_expr",
            sel.name()
        )));
    }
    if quality_expr.is_some() && !any_accepts {
        return Err(TilerError::BadRequest(
            "quality_expr is only valid with pixel_selection=quality_high or quality_low".into(),
        ));
    }
    Ok(())
}

pub(crate) type TemporalPointEval = (Vec<Value>, Vec<String>, Vec<String>);

#[derive(Clone, Copy)]
pub(crate) struct WindowByteLimits {
    pub(crate) working: usize,
    pub(crate) held: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SceneStep {
    Skipped,
    Added,
    Done,
}

impl SceneStep {
    pub(crate) fn record(self, used: &mut Vec<String>, window_idx: usize, label: &str) -> bool {
        if self != Self::Skipped {
            used.push(format!("t{}:{label}", window_idx + 1));
        }
        self == Self::Done
    }
}

/// Compare missing scores using each scene's own sentinel, including when its
/// score becomes the incumbent for a later scene with a different nodata tag.
fn add_temporal_scene(fold: &mut Fold<f64>, samples: impl Iterator<Item = f64>, integer: bool, absent: f64) {
    if fold.method().by_last_band() {
        let pixels = fold.pixels();
        let data_bands = fold.bands() - 1;
        let mut buf: Vec<f64> = samples.collect();
        let score_start = data_bands * pixels;
        let split = score_start.min(buf.len());
        let (data, scores) = buf.split_at_mut(split);
        for (px, score) in scores.iter_mut().take(pixels).enumerate() {
            if score.is_nan() && (0..data_bands).any(|b| !data[b * pixels + px].is_nan()) {
                *score = absent;
            }
        }
        fold.add(buf.into_iter(), integer);
    } else {
        fold.add(samples, integer);
    }
}

pub(crate) struct RasterWindowAcc<'a> {
    method: Selection,
    quality_expr: Option<&'a str>,
    pixels: usize,
    limits: WindowByteLimits,
    fold: Option<Fold<f64>>,
    taken: usize,
}

impl<'a> RasterWindowAcc<'a> {
    pub(crate) fn new(
        method: Selection,
        quality_expr: Option<&'a str>,
        pixels: usize,
        limits: WindowByteLimits,
    ) -> Self {
        Self { method, quality_expr, pixels, limits, fold: None, taken: 0 }
    }

    pub(crate) fn check_planned_bands(&self, nb: usize) -> Result<(), TilerError> {
        if nb > 0
            && self.fold.is_none()
            && Fold::<f64>::working_bytes(self.method, nb, self.pixels) > self.limits.working
        {
            return Err(TilerError::BadRequest(
                "temporal window image exceeds pixel_selection working memory limit".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn push(
        &mut self,
        raw: &[u8],
        absent: f64,
        integer: bool,
    ) -> Result<SceneStep, TilerError> {
        if self.pixels == 0 || raw.is_empty() || !raw.len().is_multiple_of(self.pixels * 8) {
            return Ok(SceneStep::Skipped);
        }
        let nb = raw.len() / (self.pixels * 8);
        let fold_ref = match &mut self.fold {
            Some(f) => f,
            None => {
                if self.method.by_last_band() && nb < 2 {
                    return Err(TilerError::BadRequest(
                        "pixel_selection by the last band needs at least two bands".into(),
                    ));
                }
                Fold::<f64>::check_working_limit(
                    self.method,
                    nb,
                    self.pixels,
                    self.limits.working,
                    "temporal window tile_size, width, height, or band count",
                )
                .map_err(crate::mosaic::engine::catalog_err_to_tiler)?;
                let qe = self.method.accepts_quality_expr().then_some(self.quality_expr).flatten();
                self.fold.insert(
                    Fold::try_new(self.method, nb, self.pixels, qe)
                        .map_err(crate::mosaic::engine::catalog_err_to_tiler)?
                        .absent_as(f64::NAN),
                )
            }
        };
        if fold_ref.bands() != nb {
            return Ok(SceneStep::Skipped);
        }
        self.taken += 1;
        Fold::<f64>::check_held_limit(
            self.method,
            self.taken,
            nb,
            self.pixels,
            self.limits.held,
            "temporal window scene count, tile_size, or band count",
        )
        .map_err(crate::mosaic::engine::catalog_err_to_tiler)?;
        let samples = raw.as_chunks::<8>().0.iter().map(|&v| f64::from_le_bytes(v));
        add_temporal_scene(fold_ref, samples, integer, absent);
        Ok(if fold_ref.is_done() { SceneStep::Done } else { SceneStep::Added })
    }

    pub(crate) fn finish(self) -> Option<Selected<f64>> {
        self.fold.and_then(Fold::finish)
    }
}

pub(crate) fn eval_temporal_window_planes(
    per_window: Vec<Option<Selected<f64>>>,
    total_px: usize,
    expr_raw: &str,
    asset_names: Option<&[String]>,
    empty_err: fn() -> TilerError,
) -> Result<(Selected, Vec<String>), TilerError> {
    let Some(first_bands) = per_window.iter().flatten().next().map(|sel| sel.bands) else {
        return Err(empty_err());
    };
    let fallback_nb = first_bands.max(1);
    let mut window_bands = Vec::with_capacity(per_window.len());
    let mut planes = Vec::new();
    for window in &per_window {
        let bands = window.as_ref().map_or(fallback_nb, |s| s.bands);
        window_bands.push(bands);
        for b in 0..bands {
            planes.push(window.as_ref().map(|s| &s.values[b * total_px..(b + 1) * total_px]));
        }
    }
    let (rewritten, _, _) = rewrite_temporal_window_expr(expr_raw, &window_bands, asset_names)?;
    let orig_parts: Vec<String> = expression_parts(expr_raw).map(str::to_string).collect();
    let rw_parts: Vec<&str> = expression_parts(&rewritten).collect();
    let mut out_vals = Vec::with_capacity(rw_parts.len().max(1) * total_px);
    for part in &rw_parts {
        let prog = ExprProgram::compile_with_limit(part, 1024).map_err(|e| {
            TilerError::BadRequest(format!("invalid temporal window expression '{part}': {e}"))
        })?;
        let inputs = prog.used_bands.iter().map(|&b| {
            planes.get(usize::from(b) - 1).copied().ok_or_else(|| {
                TilerError::BadRequest(format!("temporal expression band b{b} out of range"))
            })
        }).collect::<Result<Vec<_>, _>>()?;
        let mut values = vec![0.0; inputs.len()];
        let allow_nan = prog.contains_where();
        for i in 0..total_px {
            for (value, plane) in values.iter_mut().zip(&inputs) {
                *value = plane.map(|p| p[i]).filter(|v| v.is_finite()).unwrap_or(f64::NAN);
            }
            let result = if allow_nan || values.iter().all(|v| v.is_finite()) {
                prog.eval_f64(&values) as f32
            } else {
                f32::NAN
            };
            out_vals.push(if result.is_finite() { result } else { f32::NAN });
        }
    }
    Ok((Selected { bands: rw_parts.len().max(1), values: out_vals }, orig_parts))
}

pub(crate) struct PointWindowAcc<'a> {
    method: Selection,
    quality_expr: Option<&'a str>,
    fold: Option<Fold<f64>>,
}

impl<'a> PointWindowAcc<'a> {
    pub(crate) fn new(
        method: Selection,
        quality_expr: Option<&'a str>,
    ) -> Self {
        Self { method, quality_expr, fold: None }
    }

    pub(crate) fn push(&mut self, values: &[f64], integer: bool, absent: f64) -> Result<SceneStep, TilerError> {
        let nb = values.len();
        if nb == 0 {
            return Ok(SceneStep::Skipped);
        }
        let f = match &mut self.fold {
            Some(f) => f,
            None => {
                if self.method.by_last_band() && nb < 2 {
                    return Err(TilerError::BadRequest(
                        "lastbandlow/lastbandhigh pixel_selection requires at least 2 bands".into(),
                    ));
                }
                let win_qe = self.quality_expr.filter(|_| self.method.accepts_quality_expr());
                self.fold.insert(Fold::try_new(self.method, nb, 1, win_qe)
                    .map_err(crate::mosaic::engine::catalog_err_to_tiler)?
                    .absent_as(f64::NAN))
            }
        };
        if f.bands() != nb {
            return Ok(SceneStep::Skipped);
        }
        add_temporal_scene(f, values.iter().copied(), integer, absent);
        Ok(if f.is_done() { SceneStep::Done } else { SceneStep::Added })
    }

    pub(crate) fn finish(self) -> Option<Vec<f64>> {
        self.fold.and_then(Fold::finish).map(|sel| sel.values)
    }
}

pub(crate) fn eval_temporal_window_point(
    per_win_vals: Vec<Option<Vec<f64>>>,
    expr_raw: &str,
    asset_names: Option<&[String]>,
    mode: EpochFootprintMode,
) -> Result<TemporalPointEval, TilerError> {
    let Some(first_bands) = per_win_vals.iter().flatten().next().map(Vec::len) else {
        return Err(TilerError::NoContent);
    };
    let fallback_nb = first_bands.max(1);
    let mut window_bands = Vec::with_capacity(per_win_vals.len());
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
    let (rewritten, _, _) = rewrite_temporal_window_expr(expr_raw, &window_bands, asset_names)?;
    let prog = cogzilla_kernel::point_expr::Program::parse(&rewritten, stacked_row.len())
        .map_err(TilerError::BadRequest)?;
    let orig_parts: Vec<String> = expression_parts(expr_raw).map(str::to_string).collect();
    let mut out_vals = Vec::with_capacity(prog.len());
    let mut band_names = Vec::with_capacity(prog.len());
    for p in 0..prog.len() {
        let val = prog.eval(p, &stacked_row);
        out_vals.push(if val.is_finite() { Value::from(val) } else { Value::Null });
        band_names.push(format!("b{}", p + 1));
    }
    if out_vals.iter().all(Value::is_null) && mode == EpochFootprintMode::Intersection {
        return Err(TilerError::NoContent);
    }
    Ok((out_vals, band_names, orig_parts))
}

#[allow(clippy::too_many_arguments)]
pub async fn composite_temporal_windows_raster<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    opts: &TemporalRasterOpts<'_>,
    windows: &[TemporalWindow],
    window_urls: &[Vec<String>],
    bbox: [f64; 4],
    dst_crs: &CrsModel,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&PolygonMask>,
    empty_err: fn() -> TilerError,
    resolve_resample_for_cog: impl Fn(&OpenedCog) -> ResampleMode,
    apply_unscale_for_cog: impl Fn(&mut RenderStyle, &[Arc<OpenedCog>]),
) -> Result<TemporalComposite, TilerError> {
    let (mode, referenced_epochs) = inspect_temporal_window_expr(opts.expr_raw, windows.len())?;
    validate_window_quality_expr(windows.iter().map(|w| w.selection), opts.quality_expr)?;
    check_windows_availability(window_urls, &referenced_epochs, mode, empty_err)?;

    let out_w = out_w.clamp(1, 4096);
    let out_h = out_h.clamp(1, 4096);
    let total_px = (out_w as usize).saturating_mul(out_h as usize);
    let n_epochs = windows.len().max(1);
    let per_window_budget = opts.max_median_buffer_bytes / n_epochs;
    let limits = WindowByteLimits { working: per_window_budget, held: per_window_budget };

    let mut per_window: Vec<Option<Selected<f64>>> = Vec::with_capacity(n_epochs);
    let mut used_assets = Vec::new();
    let mut failed_assets = Vec::new();

    for (w_idx, win) in windows.iter().enumerate() {
        let urls = &window_urls[w_idx][..window_urls[w_idx].len().min(64)];
        let mut acc = RasterWindowAcc::new(win.selection, opts.quality_expr, total_px, limits);
        let mut tracker = SceneErrorTracker::default();

        for (scene_i, u) in urls.iter().enumerate() {
            if scene_i > 0 {
                tokio::task::consume_budget().await;
            }
            let scene = std::slice::from_ref(u);
            let cog = match ctx
                .open_cog(u)
                .await
                .map(|c| ctx.store.with_nodata(&c, opts.nodata))
            {
                Ok(c) => c,
                Err(e) => {
                    tracker.record_open_error(scene, e, true, false)?;
                    continue;
                }
            };
            let cogs = [cog];
            let full = cogs[0].index.full_res();
            let mut scene_bands = if opts.bidx.is_empty() {
                RenderStyle::MultiBand {
                    bands_1based: crate::zonal_native::select_default_bands(full, None),
                }
            } else {
                for &b in opts.bidx {
                    if b == 0 || b > full.samples_per_pixel {
                        return Err(TilerError::band_out_of_range(
                            usize::from(b),
                            usize::from(full.samples_per_pixel),
                        ));
                    }
                }
                RenderStyle::MultiBand {
                    bands_1based: opts.bidx.to_vec(),
                }
            };
            if opts.unscale {
                apply_unscale_for_cog(&mut scene_bands, &cogs);
            }
            let resample = resolve_resample_for_cog(&cogs[0]);
            let rendered = render_crs_bbox_style_with_ortho(
                ctx,
                &cogs,
                bbox,
                dst_crs,
                out_w,
                out_h,
                poly_mask,
                &scene_bands,
                resample,
                OutputFormat::RawF64,
                opts.nodata,
                None,
                None,
                true,
                opts.unscale,
                &OrthoOptions::default(),
            )
            .await;
            let Some(raw) = tracker.observe_render(rendered, scene, true)? else {
                continue;
            };
            let integer =
                crate::plan::dims::reads_whole_numbers(opts.unscale, &scene_bands, full.sample_type);
            let absent = crate::mosaic::fold::scene_absent_f64(opts.nodata, &cogs[0]);
            if acc.push(&raw, absent, integer)?.record(&mut used_assets, w_idx, u) {
                break;
            }
        }

        tracker.finish_temporal_window(w_idx, &mut failed_assets)?;
        per_window.push(acc.finish());
    }

    let (selected, expr_descs) =
        eval_temporal_window_planes(per_window, total_px, opts.expr_raw, None, empty_err)?;

    Ok(TemporalComposite {
        selected,
        used_assets,
        failed_assets,
        expr_descs,
    })
}

/// Compute polygon zonal statistics for a multi-window temporal mosaic, returning
/// `(stats_json, used_assets, failed_assets)`.
#[allow(clippy::too_many_arguments)]
pub async fn compute_temporal_mask_stats_native<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    catalog: &dyn SceneCatalog,
    windows: &[TemporalWindow],
    opts: &TemporalRasterOpts<'_>,
    mask: &PolygonMask,
    mut bbox: [f64; 4],
    max_size: u32,
    width: Option<u32>,
    height: Option<u32>,
    stats_opts: &StatsOptions,
    resolve_resample_for_cog: impl Fn(&OpenedCog) -> ResampleMode,
    apply_unscale_for_cog: impl Fn(&mut RenderStyle, &[Arc<OpenedCog>]),
) -> Result<(Value, Vec<String>, Vec<String>), TilerError> {
    validate_temporal_assets(opts.assets)?;
    validate_window_quality_expr(windows.iter().map(|w| w.selection), opts.quality_expr)?;
    if mask.is_empty() {
        return Ok((
            crate::zonal_native::empty_single_band_stats_json("b1", stats_opts),
            Vec::new(),
            Vec::new(),
        ));
    }
    crate::geo::pad_degenerate_wgs84_bbox(&mut bbox);
    let bbox_3857 = wgs84_bbox_to_3857(bbox);
    let window_urls = query_catalog_windows_with_assets_wgs84(
        catalog,
        windows,
        bbox_3857,
        Some(bbox),
        None,
        opts.assets,
    )
    .await?;
    let (def_w, def_h) = aspect_preserving_dims(bbox, max_size);
    let (out_w, out_h) = resolve_query_dims(def_w, def_h, width, height);
    let comp = composite_temporal_windows_raster(
        ctx,
        opts,
        windows,
        &window_urls,
        bbox,
        &CrsModel::Geographic,
        out_w,
        out_h,
        None,
        || TilerError::NotFound("no matching scenes in temporal windows".into()),
        resolve_resample_for_cog,
        apply_unscale_for_cog,
    )
    .await?;
    let stats = compute_temporal_feature_stats(
        &comp.selected,
        &comp.expr_descs,
        out_w,
        out_h,
        bbox,
        mask,
        stats_opts,
    )?;
    Ok((stats, comp.used_assets, comp.failed_assets))
}

/// Compute global statistics for a multi-window temporal mosaic over `wgs_bbox`, returning
/// `(stats_json, used_assets, failed_assets)`.
#[allow(clippy::too_many_arguments)]
pub async fn compute_temporal_global_stats_native<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    catalog: &dyn SceneCatalog,
    windows: &[TemporalWindow],
    opts: &TemporalRasterOpts<'_>,
    wgs_bbox: [f64; 4],
    max_size: u32,
    width: Option<u32>,
    height: Option<u32>,
    stats_opts: &StatsOptions,
    resolve_resample_for_cog: impl Fn(&OpenedCog) -> ResampleMode,
    apply_unscale_for_cog: impl Fn(&mut RenderStyle, &[Arc<OpenedCog>]),
) -> Result<(Value, Vec<String>, Vec<String>), TilerError> {
    validate_window_quality_expr(windows.iter().map(|w| w.selection), opts.quality_expr)?;
    let bbox_3857 = wgs84_bbox_to_3857(wgs_bbox);
    let window_urls = query_catalog_windows_with_assets_wgs84(
        catalog,
        windows,
        bbox_3857,
        Some(wgs_bbox),
        None,
        opts.assets,
    )
    .await?;
    let (def_w, def_h) = aspect_preserving_dims(wgs_bbox, max_size);
    let (out_w, out_h) = resolve_query_dims(def_w, def_h, width, height);
    let comp = composite_temporal_windows_raster(
        ctx,
        opts,
        windows,
        &window_urls,
        wgs_bbox,
        &CrsModel::Geographic,
        out_w,
        out_h,
        None,
        || TilerError::NotFound("no matching scenes in temporal windows".into()),
        resolve_resample_for_cog,
        apply_unscale_for_cog,
    )
    .await?;
    let n_px = (out_w as usize).saturating_mul(out_h as usize);
    let mut map = Map::new();
    for b in 0..comp.selected.bands {
        let desc = comp
            .expr_descs
            .get(b)
            .cloned()
            .unwrap_or_else(|| format!("b{}", b + 1));
        map.insert(
            format!("b{}", b + 1),
            compute_f32_band_stats_with_context(
                ctx,
                &comp.selected.values[b * n_px..(b + 1) * n_px],
                &desc,
                stats_opts,
            ),
        );
    }
    Ok((Value::Object(map), comp.used_assets, comp.failed_assets))
}

/// Compute exact zonal polygon statistics over a temporal composite [`Selected`] buffer.
pub fn compute_temporal_feature_stats(
    selected: &Selected,
    expr_descs: &[String],
    out_w: u32,
    out_h: u32,
    wgs_b: [f64; 4],
    mask: &PolygonMask,
    stats_opts: &StatsOptions,
) -> Result<Value, TilerError> {
    let n_px = (out_w as usize).saturating_mul(out_h as usize);
    let keys: Vec<String> = (0..selected.bands).map(|b| format!("b{}", b + 1)).collect();
    let plane_refs: Vec<(&str, &str, &[f32])> = (0..selected.bands)
        .map(|b| {
            let desc = expr_descs
                .get(b)
                .map(String::as_str)
                .unwrap_or(keys[b].as_str());
            (keys[b].as_str(), desc, &selected.values[b * n_px..(b + 1) * n_px])
        })
        .collect();
    Ok(cogzilla_zonal::compute_exact_grid_polygon_stats_in_crs(
        &plane_refs,
        wgs_b,
        &CrsModel::Geographic,
        out_w as usize,
        out_h as usize,
        mask,
        stats_opts,
    )?)
}

/// Encode raw f32 / NPY output bytes from a temporal [`Selected`] composite.
pub fn encode_temporal_raw_f32_or_npy(
    selected: &Selected,
    out_w: u32,
    out_h: u32,
    is_npy: bool,
    return_mask: bool,
) -> bytes::Bytes {
    crate::encode::encode_raw_f32_or_npy(
        &selected.values,
        selected.bands,
        out_w,
        out_h,
        is_npy,
        return_mask,
    )
}

/// Resolved TMS geometry and per-window scene URLs for a temporal mosaic tile request.
#[derive(Debug)]
pub struct TemporalTilePlan {
    pub buf_bbox: [f64; 4],
    pub dst_crs: CrsModel,
    pub dst_epsg: u16,
    pub out_dim: u32,
    pub window_urls: Vec<Vec<String>>,
    pub all_urls: Vec<String>,
}

/// Resolve TMS bounds, CRS, output size, and intersecting per-window URLs for a temporal tile.
#[allow(clippy::too_many_arguments)]
pub async fn prepare_temporal_tile_plan(
    catalog: &dyn SceneCatalog,
    windows: &[TemporalWindow],
    assets: &[String],
    tms: &str,
    z: u8,
    x: u32,
    y: u32,
    sc: Option<u32>,
    tile_size: u32,
    buffer: f32,
) -> Result<TemporalTilePlan, TilerError> {
    validate_temporal_assets(assets)?;
    if z > 30 {
        return Err(TilerError::BadRequest(format!(
            "invalid zoom level z={z} (expected 0..=30)"
        )));
    }
    let tms_def = cogzilla_tms::lookup_tms(tms)
        .ok_or_else(|| TilerError::unknown_tms(tms))?;
    let query_ts = match sc {
        Some(s) if (1..=4).contains(&s) => s * 256,
        _ => tile_size,
    };
    let buf_bbox = tms_def
        .tile_bounds(z, x, y, buffer, query_ts)
        .ok_or_else(|| {
            TilerError::NotFound(format!("tile coordinate ({tms}/{z}/{x}/{y}) out of range"))
        })?;
    let dst_crs = tms_def.crs_model()?;
    let out_dim = (query_ts as f32 + 2.0 * buffer).round() as u32;
    let (bbox_3857, wgs84_bbox) = if tms_def.epsg == 3857 {
        (buf_bbox, None)
    } else {
        let wgs = crate::geo::bbox_to_wgs84(buf_bbox, Some(&dst_crs))?;
        (wgs84_bbox_to_3857(wgs), Some(wgs))
    };
    let grid = if matches!(dst_crs, CrsModel::Epsg3857 | CrsModel::Geographic) {
        SampleGrid::for_image(out_dim, out_dim, tms_def.epsg == 3857)
    } else {
        None
    };
    let window_urls = query_catalog_windows_with_assets_wgs84(
        catalog, windows, bbox_3857, wgs84_bbox, grid, assets,
    )
    .await?;
    let all_urls = window_urls.iter().flatten().cloned().collect();
    Ok(TemporalTilePlan {
        buf_bbox,
        dst_crs,
        dst_epsg: tms_def.epsg,
        out_dim,
        window_urls,
        all_urls,
    })
}

/// Build fallback `t{k}:{url}` asset labels when a cached temporal tile hit did not populate
/// per-render `used_assets`.
pub fn format_window_asset_labels(window_urls: &[Vec<String>]) -> Vec<String> {
    let mut out = Vec::new();
    for (i, ulist) in window_urls.iter().enumerate() {
        for u in ulist {
            out.push(format!("t{}:{u}", i + 1));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::Mutex;

    use cogzilla_catalog::CatalogError;
    use cogzilla_catalog::catalog::DatetimeRange;
    use cogzilla_io::MemoryByteStore;
    
    use serde_json::json;

    #[derive(Clone)]
    struct TimedScene {
        uri: String,
        bbox_3857: [f64; 4],
        ts_ns: i128,
    }

    struct TemporalTestCatalog {
        scenes: Vec<TimedScene>,
        recorded_grids: Mutex<Vec<Option<SampleGrid>>>,
    }

    impl TemporalTestCatalog {
        fn new(scenes: Vec<TimedScene>) -> Self {
            Self {
                scenes,
                recorded_grids: Mutex::new(Vec::new()),
            }
        }

        fn recorded_grids(&self) -> Vec<Option<SampleGrid>> {
            self.recorded_grids.lock().unwrap().clone()
        }
    }

    impl SceneCatalog for TemporalTestCatalog {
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
            grid: Option<SampleGrid>,
        ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, CatalogError>> + Send + 'a>> {
            self.recorded_grids.lock().unwrap().push(grid);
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

    /// Minimal catalog that relies on the default `query_bbox_3857_in_datetime_async`
    /// implementation (which returns `CatalogError::BadRequest`).
    struct UnsupportedDatetimeCatalog;

    impl SceneCatalog for UnsupportedDatetimeCatalog {
        fn len(&self) -> usize {
            0
        }

        fn query_bbox_3857(&self, _min_x: f64, _min_y: f64, _max_x: f64, _max_y: f64) -> Vec<String> {
            Vec::new()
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
        cogzilla_tiff::fixture::GeoTiffBuilder::new(width, height)
            .bounds(bbox)
            .nodata(nodata.map(f64::from))
            .build_f32_const(band_vals)
    }

    fn make_default_opts<'a>(expr_raw: &'a str) -> TemporalRasterOpts<'a> {
        TemporalRasterOpts {
            expr_raw,
            bidx: &[],
            assets: &[],
            unscale: false,
            nodata: None,
            quality_expr: None,
            max_median_buffer_bytes: 16 * 1024 * 1024,
        }
    }

    fn square_mask(west: f64, south: f64, east: f64, north: f64) -> PolygonMask {
        let gj = json!({
            "type": "Polygon",
            "coordinates": [[
                [west, south],
                [east, south],
                [east, north],
                [west, north],
                [west, south]
            ]]
        });
        PolygonMask::from_geojson(&gj).expect("valid polygon mask").0
    }

    #[test]
    fn cache_key_for_windows_formats_and_caps_at_64_urls() {
        let w1 = make_window("2024-01", Selection::First);
        let w2 = make_window("2024-07", Selection::Mean);
        let urls_1: Vec<String> = (0..70).map(|i| format!("mem://bitemp/u{i}.tif")).collect();
        let urls_2 = vec!["mem://bitemp/v0.tif".to_string()];

        let key = cache_key_for_windows("tile:z0", &[w1.clone(), w2.clone()], &[urls_1, urls_2]);
        assert!(key.starts_with("tile:z0|twin=[t1:dt="));
        assert!(key.contains(":ps=first:u=[mem://bitemp/u0.tif,"));
        assert!(key.contains("mem://bitemp/u63.tif]"));
        assert!(!key.contains("mem://bitemp/u64.tif"));
        assert!(key.contains(";t2:dt="));
        assert!(key.contains(":ps=mean:u=[mem://bitemp/v0.tif]]"));

        // Different selection produces a distinct cache key.
        let w2_alt = make_window("2024-07", Selection::Highest);
        let key_alt = cache_key_for_windows(
            "tile:z0",
            &[w1, w2_alt],
            &[vec!["mem://bitemp/u0.tif".into()], vec!["mem://bitemp/v0.tif".into()]],
        );
        assert_ne!(key, key_alt);
    }

    #[test]
    fn check_windows_availability_intersection_and_union() {
        let empty_err = || TilerError::NotFound("empty".into());
        let both_present = vec![vec!["a".into()], vec!["b".into()]];
        let second_empty = vec![vec!["a".into()], vec![]];
        let all_empty: Vec<Vec<String>> = vec![vec![], vec![]];

        // Intersection requires every referenced epoch to have scenes.
        assert!(check_windows_availability(
            &both_present,
            &[1, 2],
            EpochFootprintMode::Intersection,
            empty_err,
        )
        .is_ok());
        assert!(matches!(
            check_windows_availability(
                &second_empty,
                &[1, 2],
                EpochFootprintMode::Intersection,
                empty_err,
            ),
            Err(TilerError::NotFound(_))
        ));
        // Unreferenced empty epoch does not fail Intersection.
        assert!(check_windows_availability(
            &second_empty,
            &[1],
            EpochFootprintMode::Intersection,
            empty_err,
        )
        .is_ok());
        // Out-of-bounds epoch index fails Intersection.
        assert!(matches!(
            check_windows_availability(
                &both_present,
                &[1, 3],
                EpochFootprintMode::Intersection,
                empty_err,
            ),
            Err(TilerError::NotFound(_))
        ));

        // Union succeeds as long as at least one referenced epoch has scenes.
        assert!(check_windows_availability(
            &second_empty,
            &[1, 2],
            EpochFootprintMode::Union,
            empty_err,
        )
        .is_ok());
        assert!(matches!(
            check_windows_availability(&all_empty, &[1, 2], EpochFootprintMode::Union, empty_err),
            Err(TilerError::NotFound(_))
        ));
    }

    #[test]
    fn format_window_asset_labels_preserves_epoch_indices() {
        let labels = format_window_asset_labels(&[
            vec!["mem://a.tif".into(), "mem://b.tif".into()],
            vec![],
            vec!["mem://c.tif".into()],
        ]);
        assert_eq!(
            labels,
            vec!["t1:mem://a.tif", "t1:mem://b.tif", "t3:mem://c.tif"]
        );
    }

    #[test]
    fn encode_temporal_raw_f32_and_npy_outputs() {
        let sel = Selected {
            bands: 2,
            values: vec![1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0],
        };
        let raw = encode_temporal_raw_f32_or_npy(&sel, 2, 2, false, false);
        assert_eq!(raw.len(), 2 * 4 * 4);
        let decoded: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(decoded, sel.values);

        let npy = encode_temporal_raw_f32_or_npy(&sel, 2, 2, true, false);
        assert!(npy.starts_with(b"\x93NUMPY"));
        assert!(npy.len() > raw.len());
    }

    #[test]
    fn compute_temporal_feature_stats_computes_exact_zonal_values() {
        // Symmetric across the equator so both rows have equal geodesic cell area.
        let bbox = [-1.0, -1.0, 1.0, 1.0];
        let mask = square_mask(-1.0, -1.0, 1.0, 1.0);
        // 2x2 grid, 2 bands: band1 = [10, 20, 30, 40], band2 = [5, 5, 5, 5]
        let sel = Selected {
            bands: 2,
            values: vec![10.0, 20.0, 30.0, 40.0, 5.0, 5.0, 5.0, 5.0],
        };
        // Only supply one description so band 2 exercises the fallback `b2` description.
        let descs = vec!["t2_b1 - t1_b1".to_string()];
        let stats = compute_temporal_feature_stats(
            &sel,
            &descs,
            2,
            2,
            bbox,
            &mask,
            &StatsOptions::default(),
        )
        .unwrap();
        assert_eq!(stats["b1"]["min"].as_f64().unwrap(), 10.0);
        assert_eq!(stats["b1"]["max"].as_f64().unwrap(), 40.0);
        assert!((stats["b1"]["mean"].as_f64().unwrap() - 25.0).abs() < 1e-6);
        assert_eq!(stats["b2"]["min"].as_f64().unwrap(), 5.0);
        assert_eq!(stats["b2"]["max"].as_f64().unwrap(), 5.0);
    }

    #[tokio::test]
    async fn query_catalog_windows_forwards_grid_only_for_first_and_propagates_errors() {
        let bbox = [-10.0, 40.0, -9.0, 41.0];
        let bbox_3857 = wgs84_bbox_to_3857(bbox);
        let cat = TemporalTestCatalog::new(vec![
            TimedScene {
                uri: "mem://bitemp/q_jan.tif".into(),
                bbox_3857,
                ts_ns: ts_ns("2024-01-15T00:00:00Z"),
            },
            TimedScene {
                uri: "mem://bitemp/q_jul.tif".into(),
                bbox_3857,
                ts_ns: ts_ns("2024-07-15T00:00:00Z"),
            },
        ]);
        let windows = vec![
            make_window("2024-01", Selection::First),
            make_window("2024-07", Selection::Mean),
        ];
        let grid = SampleGrid::for_image(256, 256, true);
        let res = query_catalog_windows(&cat, &windows, bbox_3857, grid)
            .await
            .expect("catalog query succeeds");
        assert_eq!(res.len(), 2);
        assert_eq!(res[0], vec!["mem://bitemp/q_jan.tif"]);
        assert_eq!(res[1], vec!["mem://bitemp/q_jul.tif"]);

        let recorded = cat.recorded_grids();
        assert_eq!(recorded.len(), 2);
        assert!(recorded[0].is_some(), "Selection::First should receive SampleGrid");
        assert!(recorded[1].is_none(), "Selection::Mean should not receive SampleGrid");

        // Catalog without datetime support maps CatalogError::BadRequest -> TilerError::BadRequest.
        let err = query_catalog_windows(&UnsupportedDatetimeCatalog, &windows, bbox_3857, grid)
            .await
            .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));
    }

    #[tokio::test]
    async fn prepare_temporal_tile_plan_validates_inputs_and_resolves_3857_and_4326() {
        let world_3857 = wgs84_bbox_to_3857([-179.0, -80.0, 179.0, 80.0]);
        let cat = TemporalTestCatalog::new(vec![
            TimedScene {
                uri: "mem://bitemp/plan_t1.tif".into(),
                bbox_3857: world_3857,
                ts_ns: ts_ns("2024-01-10T00:00:00Z"),
            },
            TimedScene {
                uri: "mem://bitemp/plan_t2.tif".into(),
                bbox_3857: world_3857,
                ts_ns: ts_ns("2024-07-10T00:00:00Z"),
            },
        ]);
        let windows = vec![
            make_window("2024-01", Selection::First),
            make_window("2024-07", Selection::Mean),
        ];

        // z > 30 -> BadRequest
        let err = prepare_temporal_tile_plan(
            &cat,
            &windows,
            &[],
            "WebMercatorQuad",
            31,
            0,
            0,
            None,
            256,
            0.0,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));

        // Unknown TMS -> NotFound
        let err = prepare_temporal_tile_plan(
            &cat,
            &windows,
            &[],
            "NoSuchTms",
            0,
            0,
            0,
            None,
            256,
            0.0,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::NotFound(_)));

        // Out-of-range tile coordinate -> NotFound
        let err = prepare_temporal_tile_plan(
            &cat,
            &windows,
            &[],
            "WebMercatorQuad",
            0,
            5,
            0,
            None,
            256,
            0.0,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::NotFound(_)));

        // Valid WebMercatorQuad with scale=2 (512px) and buffer=4 -> out_dim = 520.
        let plan = prepare_temporal_tile_plan(
            &cat,
            &windows,
            &[],
            "WebMercatorQuad",
            0,
            0,
            0,
            Some(2),
            256,
            4.0,
        )
        .await
        .expect("valid 3857 plan");
        assert_eq!(plan.dst_epsg, 3857);
        assert_eq!(plan.out_dim, 520);
        assert_eq!(plan.window_urls.len(), 2);
        assert_eq!(plan.all_urls, vec!["mem://bitemp/plan_t1.tif", "mem://bitemp/plan_t2.tif"]);

        // Scale outside 1..=4 falls back to tile_size.
        let plan_fallback = prepare_temporal_tile_plan(
            &cat,
            &windows,
            &[],
            "WebMercatorQuad",
            0,
            0,
            0,
            Some(5),
            128,
            0.0,
        )
        .await
        .expect("valid fallback plan");
        assert_eq!(plan_fallback.out_dim, 128);

        // Non-3857 TMS (WorldCRS84Quad, EPSG:4326) transforms bounds to 3857 for catalog query.
        let plan_4326 = prepare_temporal_tile_plan(
            &cat,
            &windows,
            &[],
            "WorldCRS84Quad",
            0,
            0,
            0,
            None,
            256,
            0.0,
        )
        .await
        .expect("valid 4326 plan");
        assert_eq!(plan_4326.dst_epsg, 4326);
        assert_eq!(plan_4326.out_dim, 256);
        assert_eq!(plan_4326.all_urls.len(), 2);
    }

    #[tokio::test]
    async fn temporal_change_retains_uint32_low_bit_and_ignores_physical_alpha() {
        use cogzilla_tiff::fixture::GeoTiffBuilder;
        use cogzilla_tiff::geotiff::{GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample};
        let bbox = [0.0, 0.0, 1.0, 1.0];
        let store = MemoryByteStore::new();
        let builder = || GeoTiffBuilder::new(1, 1).bounds(bbox);
        for (uri, value) in [("mem://t1", 16_777_216.0), ("mem://t2", 16_777_217.0)] {
            store.insert(uri, builder().build_typed_f64(cogzilla_raster::SampleType::Uint32, 1, &[value]));
        }
        for (uri, pixel) in [("mem://gray1", [10, 255, 1]), ("mem://gray2", [20, 255, 9])] {
            store.insert(uri, builder().photometric(GeoTiffPhotometric::MinIsBlack).extra_samples(&[2, 0])
                .build_raw(3, GeoTiffSample::U8, GeoTiffLayout::Chunky, |buf| buf.extend_from_slice(&pixel)));
        }
        let ctx = TilerContext::new(store, 1 << 20);
        let windows = [make_window("2024-01", Selection::First), make_window("2024-02", Selection::First),
            make_window("2024-03", Selection::LastBandHigh)];
        let urls = [vec!["mem://t1".into()], vec!["mem://t2".into()], vec!["mem://gray1".into(), "mem://gray2".into()]];
        let comp = composite_temporal_windows_raster(&ctx, &make_default_opts("t2_b1-t1_b1;t3_b1"), &windows,
            &urls, bbox, &CrsModel::Geographic, 1, 1, None, || TilerError::NoContent,
            |_| ResampleMode::Nearest, |_, _| {}).await.unwrap();
        assert_eq!(comp.selected.values, [1.0, 20.0]);

        let cog = ctx.open_cog("mem://gray1").await.unwrap();
        let mut style = RenderStyle::Rgb { bands_1based: [1, 2, 3], rescale_min: [0.0; 3], rescale_max: [255.0; 3] };
        super::super::fold::promote_by_last_band_style(&mut style, Selection::LastBandHigh, true, false, false, &[cog]);
        assert_eq!(style.direct_band_indices(), Some([1, 3].as_slice()));
    }

    #[tokio::test]
    async fn composite_temporal_windows_raster_two_window_diff_and_multipart_expr() {
        let bbox = [-10.0, 40.0, -9.0, 41.0];
        let store = MemoryByteStore::new();
        let u1 = "mem://bitemp/diff_t1.tif";
        let u2 = "mem://bitemp/diff_t2.tif";
        store.insert(u1, make_const_wgs84_cog(8, 8, bbox, &[30.0], None));
        store.insert(u2, make_const_wgs84_cog(8, 8, bbox, &[105.0], None));
        let ctx = TilerContext::new(store, 16 * 1024 * 1024);

        let windows = vec![
            make_window("2024-01", Selection::First),
            make_window("2024-07", Selection::First),
        ];
        let window_urls = vec![vec![u1.to_string()], vec![u2.to_string()]];
        let opts = make_default_opts("t2_b1 - t1_b1; t2_b1 + t1_b1");

        let comp = composite_temporal_windows_raster(
            &ctx,
            &opts,
            &windows,
            &window_urls,
            bbox,
            &CrsModel::Geographic,
            4,
            4,
            None,
            || TilerError::NotFound("empty".into()),
            |_| ResampleMode::Nearest,
            |_, _| {},
        )
        .await
        .expect("composite succeeds");

        assert_eq!(comp.selected.bands, 2);
        assert_eq!(comp.selected.values.len(), 2 * 16);
        assert_eq!(comp.expr_descs, vec!["t2_b1 - t1_b1", "t2_b1 + t1_b1"]);
        assert_eq!(comp.used_assets, vec![format!("t1:{u1}"), format!("t2:{u2}")]);

        for &v in &comp.selected.values[..16] {
            assert!((v - 75.0).abs() < 1e-4, "expected 75.0, got {v}");
        }
        for &v in &comp.selected.values[16..] {
            assert!((v - 135.0).abs() < 1e-4, "expected 135.0, got {v}");
        }
    }

    #[tokio::test]
    async fn composite_temporal_windows_raster_mean_and_quality_high_selection() {
        let bbox = [-10.0, 40.0, -9.0, 41.0];
        let store = MemoryByteStore::new();
        let u1a = "mem://bitemp/mean_t1a.tif";
        let u1b = "mem://bitemp/mean_t1b.tif";
        let u2_low = "mem://bitemp/qual_t2_low.tif";
        let u2_high = "mem://bitemp/qual_t2_high.tif";
        // Window 1 (Mean): 2-band scenes -> mean band1 = 20, mean band2 = 40
        store.insert(u1a, make_const_wgs84_cog(4, 4, bbox, &[10.0, 20.0], None));
        store.insert(u1b, make_const_wgs84_cog(4, 4, bbox, &[30.0, 60.0], None));
        // Window 2 (QualityHigh with `b2 - b1`):
        // u2_low: score = 50 - 40 = 10; u2_high: score = 200 - 50 = 150 -> picks u2_high (b1=50)
        store.insert(u2_low, make_const_wgs84_cog(4, 4, bbox, &[40.0, 50.0], None));
        store.insert(u2_high, make_const_wgs84_cog(4, 4, bbox, &[50.0, 200.0], None));
        let ctx = TilerContext::new(store, 16 * 1024 * 1024);

        let windows = vec![
            make_window("2024-01", Selection::Mean),
            make_window("2024-07", Selection::QualityHigh),
        ];
        let window_urls = vec![
            vec![u1a.to_string(), u1b.to_string()],
            vec![u2_low.to_string(), u2_high.to_string()],
        ];
        let mut opts = make_default_opts("t2_b1 - t1_b1");
        opts.quality_expr = Some("b2 - b1");

        let comp = composite_temporal_windows_raster(
            &ctx,
            &opts,
            &windows,
            &window_urls,
            bbox,
            &CrsModel::Geographic,
            4,
            4,
            None,
            || TilerError::NotFound("empty".into()),
            |_| ResampleMode::Nearest,
            |_, _| {},
        )
        .await
        .expect("mean + quality_high composite succeeds");

        assert_eq!(comp.selected.bands, 1);
        for &v in &comp.selected.values {
            // 50.0 - 20.0 = 30.0
            assert!((v - 30.0).abs() < 1e-4, "expected 30.0, got {v}");
        }
    }

    #[tokio::test]
    async fn composite_temporal_windows_raster_union_mode_fills_empty_window_with_nan() {
        let bbox = [-10.0, 40.0, -9.0, 41.0];
        let store = MemoryByteStore::new();
        let u1 = "mem://bitemp/union_t1.tif";
        store.insert(u1, make_const_wgs84_cog(4, 4, bbox, &[42.0], None));
        let ctx = TilerContext::new(store, 16 * 1024 * 1024);

        let windows = vec![
            make_window("2024-01", Selection::First),
            make_window("2024-07", Selection::First),
        ];
        let window_urls = vec![vec![u1.to_string()], vec![]];
        let opts = make_default_opts("where(isfinite(t2_b1), t2_b1, t1_b1)");

        let comp = composite_temporal_windows_raster(
            &ctx,
            &opts,
            &windows,
            &window_urls,
            bbox,
            &CrsModel::Geographic,
            4,
            4,
            None,
            || TilerError::NotFound("empty".into()),
            |_| ResampleMode::Nearest,
            |_, _| {},
        )
        .await
        .expect("union mode composite succeeds when one window is empty");

        for &v in &comp.selected.values {
            assert!((v - 42.0).abs() < 1e-4, "expected fallback 42.0, got {v}");
        }
    }

    #[tokio::test]
    async fn composite_temporal_windows_raster_validation_and_error_handling() {
        let bbox = [-10.0, 40.0, -9.0, 41.0];
        let store = MemoryByteStore::new();
        let u1 = "mem://bitemp/err_1b_t1.tif";
        let u2 = "mem://bitemp/err_1b_t2.tif";
        store.insert(u1, make_const_wgs84_cog(4, 4, bbox, &[10.0], None));
        store.insert(u2, make_const_wgs84_cog(4, 4, bbox, &[20.0], None));
        let ctx = TilerContext::new(store, 16 * 1024 * 1024);

        let windows_first = vec![
            make_window("2024-01", Selection::First),
            make_window("2024-07", Selection::First),
        ];
        let urls = vec![vec![u1.to_string()], vec![u2.to_string()]];

        // 1. quality_expr without QualityHigh/QualityLow -> BadRequest
        let mut opts_q = make_default_opts("t2_b1 - t1_b1");
        opts_q.quality_expr = Some("b1");
        let err = composite_temporal_windows_raster(
            &ctx,
            &opts_q,
            &windows_first,
            &urls,
            bbox,
            &CrsModel::Geographic,
            4,
            4,
            None,
            || TilerError::NotFound("empty".into()),
            |_| ResampleMode::Nearest,
            |_, _| {},
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));

        // 2. bidx out of range -> BadRequest
        let mut opts_bidx = make_default_opts("t2_b1 - t1_b1");
        opts_bidx.bidx = &[3];
        let err = composite_temporal_windows_raster(
            &ctx,
            &opts_bidx,
            &windows_first,
            &urls,
            bbox,
            &CrsModel::Geographic,
            4,
            4,
            None,
            || TilerError::NotFound("empty".into()),
            |_| ResampleMode::Nearest,
            |_, _| {},
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));

        // 3. LastBandHigh on 1-band dataset -> BadRequest
        let windows_last = vec![
            make_window("2024-01", Selection::LastBandHigh),
            make_window("2024-07", Selection::First),
        ];
        let opts_plain = make_default_opts("t2_b1 - t1_b1");
        let err = composite_temporal_windows_raster(
            &ctx,
            &opts_plain,
            &windows_last,
            &urls,
            bbox,
            &CrsModel::Geographic,
            4,
            4,
            None,
            || TilerError::NotFound("empty".into()),
            |_| ResampleMode::Nearest,
            |_, _| {},
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));

        // 4. Tiny median buffer budget -> BadRequest
        let windows_med = vec![
            make_window("2024-01", Selection::Median),
            make_window("2024-07", Selection::Median),
        ];
        let mut opts_tiny = make_default_opts("t2_b1 - t1_b1");
        opts_tiny.max_median_buffer_bytes = 8;
        let err = composite_temporal_windows_raster(
            &ctx,
            &opts_tiny,
            &windows_med,
            &urls,
            bbox,
            &CrsModel::Geographic,
            4,
            4,
            None,
            || TilerError::NotFound("empty".into()),
            |_| ResampleMode::Nearest,
            |_, _| {},
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));

        // 5. Missing scene skipped if another scene in the same window succeeds.
        let urls_with_missing = vec![
            vec!["mem://bitemp/does_not_exist.tif".into(), u1.to_string()],
            vec![u2.to_string()],
        ];
        let comp = composite_temporal_windows_raster(
            &ctx,
            &opts_plain,
            &windows_first,
            &urls_with_missing,
            bbox,
            &CrsModel::Geographic,
            4,
            4,
            None,
            || TilerError::NotFound("empty".into()),
            |_| ResampleMode::Nearest,
            |_, _| {},
        )
        .await
        .expect("missing scene should be skipped when fallback succeeds");
        assert!((comp.selected.values[0] - 10.0).abs() < 1e-4);
        assert_eq!(comp.failed_assets, vec!["t1:mem://bitemp/does_not_exist.tif"]);

        // 6. All scenes in a window fail to open -> surfaces error.
        let urls_all_missing = vec![
            vec!["mem://bitemp/does_not_exist.tif".into()],
            vec![u2.to_string()],
        ];
        assert!(composite_temporal_windows_raster(
            &ctx,
            &opts_plain,
            &windows_first,
            &urls_all_missing,
            bbox,
            &CrsModel::Geographic,
            4,
            4,
            None,
            || TilerError::NotFound("empty".into()),
            |_| ResampleMode::Nearest,
            |_, _| {},
        )
        .await
        .is_err());
    }

    #[tokio::test]
    async fn compute_temporal_mask_and_global_stats_native_end_to_end() {
        let bbox = [-10.0, 40.0, -9.0, 41.0];
        let bbox_3857 = wgs84_bbox_to_3857(bbox);
        let store = MemoryByteStore::new();
        let u1 = "mem://bitemp/stats_t1.tif";
        let u2 = "mem://bitemp/stats_t2.tif";
        store.insert(u1, make_const_wgs84_cog(8, 8, bbox, &[25.0], None));
        store.insert(u2, make_const_wgs84_cog(8, 8, bbox, &[75.0], None));
        let ctx = TilerContext::new(store, 16 * 1024 * 1024);

        let cat = TemporalTestCatalog::new(vec![
            TimedScene {
                uri: u1.into(),
                bbox_3857,
                ts_ns: ts_ns("2024-02-01T00:00:00Z"),
            },
            TimedScene {
                uri: u2.into(),
                bbox_3857,
                ts_ns: ts_ns("2024-08-01T00:00:00Z"),
            },
        ]);
        let windows = vec![
            make_window("2024-02", Selection::First),
            make_window("2024-08", Selection::First),
        ];
        let opts = make_default_opts("t2_b1 - t1_b1");
        let stats_opts = StatsOptions::default();

        // Empty polygon mask returns empty stats without querying catalog.
        let (empty_stats, empty_assets, _) = compute_temporal_mask_stats_native(
            &ctx,
            &UnsupportedDatetimeCatalog,
            &windows,
            &opts,
            &PolygonMask::empty(),
            bbox,
            8,
            Some(4),
            Some(4),
            &stats_opts,
            |_| ResampleMode::Nearest,
            |_, _| {},
        )
        .await
        .expect("empty mask returns empty stats");
        assert!(empty_assets.is_empty());
        assert_eq!(empty_stats["b1"]["count"].as_u64().unwrap(), 0);

        // Non-empty polygon mask computes zonal difference stats.
        let mask = square_mask(-10.0, 40.0, -9.0, 41.0);
        let (mask_stats, mask_assets, _) = compute_temporal_mask_stats_native(
            &ctx,
            &cat,
            &windows,
            &opts,
            &mask,
            bbox,
            8,
            Some(4),
            Some(4),
            &stats_opts,
            |_| ResampleMode::Nearest,
            |_, _| {},
        )
        .await
        .expect("mask stats succeed");
        assert_eq!(mask_assets, vec![format!("t1:{u1}"), format!("t2:{u2}")]);
        assert!((mask_stats["b1"]["mean"].as_f64().unwrap() - 50.0).abs() < 1e-4);
        assert_eq!(mask_stats["b1"]["min"].as_f64().unwrap(), 50.0);
        assert_eq!(mask_stats["b1"]["max"].as_f64().unwrap(), 50.0);

        // Global stats over multi-part expression.
        let opts_multi = make_default_opts("t2_b1 - t1_b1; t2_b1 + t1_b1");
        let (global_stats, global_assets, _) = compute_temporal_global_stats_native(
            &ctx,
            &cat,
            &windows,
            &opts_multi,
            bbox,
            8,
            Some(4),
            Some(4),
            &stats_opts,
            |_| ResampleMode::Nearest,
            |_, _| {},
        )
        .await
        .expect("global stats succeed");
        assert_eq!(global_assets, vec![format!("t1:{u1}"), format!("t2:{u2}")]);
        assert!((global_stats["b1"]["mean"].as_f64().unwrap() - 50.0).abs() < 1e-4);
        assert!((global_stats["b2"]["mean"].as_f64().unwrap() - 100.0).abs() < 1e-4);
    }

    fn f64_le_bytes(vals: &[f64]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn raster_window_acc_admission_and_independent_limits() {
        let pixels = 2;
        let two_scene_held = Fold::<f64>::held_bytes(Selection::Median, 2, 2, pixels);
        let limits = WindowByteLimits { working: 1024 * 1024, held: two_scene_held };
        let mut acc = RasterWindowAcc::new(Selection::Median, None, pixels, limits);
        let mut used = Vec::new();

        let s1 = f64_le_bytes(&[1.0, 2.0, 3.0, 4.0]); // 2 bands x 2 px
        let wrong_w = f64_le_bytes(&[9.0, 9.0]); // 1 band x 2 px
        assert!(!acc.push(&s1, 0.0, false).unwrap().record(&mut used, 0, "s1"));
        assert!(!acc.push(&wrong_w, 0.0, false).unwrap().record(&mut used, 0, "s_bad"));
        assert!(!acc.push(&s1, 0.0, false).unwrap().record(&mut used, 0, "s2"));
        assert!(matches!(acc.push(&s1, 0.0, false), Err(TilerError::BadRequest(_))));
        assert_eq!(used, vec!["t1:s1", "t1:s2"]);

        let tight_work = WindowByteLimits { working: 0, held: 1024 * 1024 };
        let acc_pre = RasterWindowAcc::new(Selection::Mean, None, pixels, tight_work);
        assert!(matches!(acc_pre.check_planned_bands(2), Err(TilerError::BadRequest(_))));
    }

    #[test]
    fn temporal_window_missing_leading_epoch_infers_output_width() {
        // Raster: t1 empty, t2 LastBandHigh on 3 raw bands -> 2 output bands.
        let limits = WindowByteLimits { working: 1024 * 1024, held: 1024 * 1024 };
        let mut r_acc = RasterWindowAcc::new(Selection::LastBandHigh, None, 1, limits);
        r_acc.push(&f64_le_bytes(&[10.0, 20.0, 5.0]), 0.0, false).unwrap();
        r_acc.push(&f64_le_bytes(&[30.0, 40.0, 9.0]), 0.0, false).unwrap();
        let t2_sel = r_acc.finish().expect("t2 finished");
        assert_eq!(t2_sel.bands, 2);

        let (sel, _) = eval_temporal_window_planes(
            vec![None, Some(Selected { bands: t2_sel.bands, values: t2_sel.values.clone() })],
            1,
            "where(isfinite(t1_b2), t1_b2, t2_b2); t2_b1",
            None,
            || TilerError::NoContent,
        )
        .unwrap();
        assert_eq!(sel.values, vec![40.0, 30.0]);
        assert!(matches!(
            eval_temporal_window_planes(
                vec![None, Some(t2_sel)],
                1,
                "where(isfinite(t1_b3), t1_b3, t2_b1)",
                None,
                || TilerError::NoContent,
            ),
            Err(TilerError::BadRequest(_))
        ));

        // Point: same width-changing selection + Intersection all-null -> NoContent.
        let mut p_acc = PointWindowAcc::new(Selection::LastBandHigh, None);
        p_acc.push(&[10.0, 20.0, 5.0], false, 0.0).unwrap();
        p_acc.push(&[30.0, 40.0, 9.0], false, 0.0).unwrap();
        let t2_pt = p_acc.finish().expect("t2 point finished");
        assert_eq!(t2_pt, vec![30.0, 40.0]);

        let (vals, _, _) = eval_temporal_window_point(
            vec![None, Some(t2_pt.clone())],
            "where(isfinite(t1_b2), t1_b2, t2_b2); t2_b1",
            None,
            EpochFootprintMode::Union,
        )
        .unwrap();
        assert_eq!(vals, vec![Value::from(40.0), Value::from(30.0)]);
        assert!(matches!(
            eval_temporal_window_point(
                vec![None, Some(t2_pt.clone())],
                "where(isfinite(t1_b3), t1_b3, t2_b1)",
                None,
                EpochFootprintMode::Union,
            ),
            Err(TilerError::BadRequest(_))
        ));
        assert!(matches!(
            eval_temporal_window_point(
                vec![None, Some(t2_pt)],
                "t2_b1 - t1_b1",
                None,
                EpochFootprintMode::Intersection,
            ),
            Err(TilerError::NoContent)
        ));
    }

    #[test]
    fn scene_error_tracker_temporal_window_precedence() {
        let bad = vec!["bad.tif".to_string()];
        let oob = vec!["oob.tif".to_string()];
        let ok = vec!["ok.tif".to_string()];

        // Unreadable scene + OOB observation still returns recorded error (!rendered_any).
        let mut t1 = SceneErrorTracker::default();
        t1.record_open_error(&bad, TilerError::NotFound("404".into()), true, false).unwrap();
        assert!(t1.observe_render::<()>(Err(TilerError::NotFound("oob".into())), &oob, true).unwrap().is_none());
        let mut failed = Vec::new();
        assert!(matches!(t1.finish_temporal_window(1, &mut failed), Err(TilerError::NotFound(_))));
        assert!(failed.is_empty());

        // Unreadable scene + successful render commits window and prefixes failed label.
        let mut t2 = SceneErrorTracker::default();
        t2.record_open_error(&bad, TilerError::NotFound("404".into()), true, false).unwrap();
        assert!(t2.observe_render(Ok(()), &ok, true).unwrap().is_some());
        t2.finish_temporal_window(1, &mut failed).unwrap();
        assert_eq!(failed, vec!["t2:bad.tif"]);
    }

    #[test]
    fn all_nodata_scene_does_not_poison_last_band_score_incumbent() {
        for (method, worse, better) in [
            (Selection::LastBandLow, 5.0, 2.0),
            (Selection::LastBandHigh, -5.0, -2.0),
        ] {
            let mut acc = PointWindowAcc::new(method, None);
            acc.push(&[f64::NAN, f64::NAN], false, 0.0).unwrap();
            acc.push(&[10.0, worse], false, 0.0).unwrap();
            acc.push(&[20.0, better], false, 0.0).unwrap();
            assert_eq!(acc.finish(), Some(vec![20.0]), "method={method:?}");
        }
    }
}
