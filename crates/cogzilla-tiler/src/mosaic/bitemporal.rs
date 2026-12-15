//! Multi-window temporal mosaic composite differencing (`datetime_a`..`datetime_d`)
//! raster compositing and statistics over [`TilerContext`] and [`SceneCatalog`].

use std::sync::Arc;

use crate::ExprProgram;
use cogzilla_catalog::catalog::{SceneCatalog, wgs84_bbox_to_3857};
use cogzilla_catalog::coverage::SampleGrid;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::pixel_selection::{Fold, Selected, Selection};
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_zonal::{PolygonMask, StatsOptions};
use serde_json::{Map, Value};

use crate::band_stats::compute_f32_band_stats_with_context;
use crate::bbox::{BboxRenderRequest, render_bbox_with_request};
use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::mosaic::fold::SceneErrorTracker;
use crate::ortho::OrthoOptions;
use crate::plan::RenderStyle;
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
    /// Skip recoverable scene failures during reference selection and compositing.
    pub tolerate_asset_failure: bool,
    pub expr_raw: &'a str,
    pub bidx: &'a [u16],
    pub assets: &'a [String],
    pub unscale: bool,
    pub nodata: Option<f64>,
    pub quality_expr: Option<&'a str>,
    pub max_median_buffer_bytes: usize,
}

/// Maximum number of candidate URLs per temporal window included in [`TemporalWindowKey`]
/// and composited by [`composite_temporal_windows_raster`].
const MAX_TEMPORAL_WINDOW_URLS: usize = 64;

/// Structural cache key for one temporal mosaic window (`t1`..`t4`).
///
/// Preserves exact URL list boundaries without delimiter joining so URLs containing `,`, `&`,
/// `=`, `;`, `|`, empty strings, or Unicode can never collide.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TemporalWindowKey {
    pub datetime_key: String,
    pub selection: String,
    pub urls: Box<[String]>,
}

/// Structural cache key for a multi-window temporal mosaic tile request.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TemporalKey {
    pub base_key: String,
    pub windows: Box<[TemporalWindowKey]>,
}

impl TemporalKey {
    /// Construct a structural key from a request base key, temporal windows, and per-window URLs
    /// (capped at 64 URLs per window to match compositing).
    pub fn from_windows(
        base_key: &str,
        windows: &[TemporalWindow],
        window_urls: &[Vec<String>],
    ) -> Self {
        let windows = windows
            .iter()
            .zip(window_urls)
            .map(|(w, urls)| {
                let cap = urls.len().min(MAX_TEMPORAL_WINDOW_URLS);
                TemporalWindowKey {
                    datetime_key: w.range.normalized_key(),
                    selection: w.selection.name().into_owned(),
                    urls: urls[..cap].to_vec().into_boxed_slice(),
                }
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            base_key: base_key.to_string(),
            windows,
        }
    }

    /// Encode this structural key into an injective, length-prefixed string for string-keyed
    /// tile caches. Every variable-length field is `{len}:{value}` and every list carries its
    /// exact element count, so no two distinct [`TemporalKey`] values can produce the same string.
    pub fn encode_canonical(&self) -> String {
        use std::fmt::Write as _;
        fn field(out: &mut String, s: &str) {
            let _ = write!(out, "{}:{s}", s.len());
        }
        let mut out = String::new();
        field(&mut out, &self.base_key);
        let _ = write!(out, "|twin={}[", self.windows.len());
        for (i, w) in self.windows.iter().enumerate() {
            let _ = write!(out, "t{}(dt=", i + 1);
            field(&mut out, &w.datetime_key);
            out.push_str(",ps=");
            field(&mut out, &w.selection);
            let _ = write!(out, ",u={}[", w.urls.len());
            for u in &w.urls {
                field(&mut out, u);
            }
            out.push_str("]);");
        }
        out.push(']');
        out
    }
}

pub fn cache_key_for_windows(
    base_key: &str,
    windows: &[TemporalWindow],
    window_urls: &[Vec<String>],
) -> String {
    TemporalKey::from_windows(base_key, windows, window_urls).encode_canonical()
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
    let win_grid = (window.selection == Selection::First)
        .then_some(grid)
        .flatten();
    if assets.is_empty() && wgs84_bbox.is_none() {
        let uris = catalog
            .lookup_bbox_3857_in_datetime(
                bbox_3857[0],
                bbox_3857[1],
                bbox_3857[2],
                bbox_3857[3],
                &window.range,
                win_grid,
            )
            .await
            .map_err(TilerError::from)?;
        Ok(uris.into_iter().map(|u| u.as_ref().to_owned()).collect())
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
        let scenes = catalog.lookup_scene_uris_3857(&q).await?;
        Ok(scenes
            .into_iter()
            .filter_map(|s| s.first_str().map(str::to_owned))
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
        let urls =
            query_catalog_window_with_assets_wgs84(catalog, w, bbox_3857, wgs84_bbox, grid, assets)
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
    let missing = |&ep: &usize| {
        ep.checked_sub(1)
            .and_then(|i| window_urls.get(i))
            .is_none_or(Vec::is_empty)
    };
    let empty = match mode {
        EpochFootprintMode::Intersection => referenced_epochs.iter().any(missing),
        EpochFootprintMode::Union => referenced_epochs.iter().all(missing),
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
fn add_temporal_scene(
    fold: &mut Fold<f64>,
    samples: impl Iterator<Item = f64>,
    integer: bool,
    absent: f64,
) {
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
        Self {
            method,
            quality_expr,
            pixels,
            limits,
            fold: None,
            taken: 0,
        }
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
                )?;
                let qe = self
                    .method
                    .accepts_quality_expr()
                    .then_some(self.quality_expr)
                    .flatten();
                self.fold
                    .insert(Fold::try_new(self.method, nb, self.pixels, qe)?.absent_as(f64::NAN))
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
        )?;
        let samples = raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&v| f64::from_le_bytes(v));
        add_temporal_scene(fold_ref, samples, integer, absent);
        Ok(if fold_ref.is_done() {
            SceneStep::Done
        } else {
            SceneStep::Added
        })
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
            planes.push(
                window
                    .as_ref()
                    .map(|s| &s.values[b * total_px..(b + 1) * total_px]),
            );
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
        let inputs = prog
            .used_bands
            .iter()
            .map(|&b| {
                planes.get(usize::from(b) - 1).copied().ok_or_else(|| {
                    TilerError::BadRequest(format!("temporal expression band b{b} out of range"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut values = vec![0.0; inputs.len()];
        let allow_nan = prog.contains_where();
        for i in 0..total_px {
            for (value, plane) in values.iter_mut().zip(&inputs) {
                *value = plane
                    .map(|p| p[i])
                    .filter(|v| v.is_finite())
                    .unwrap_or(f64::NAN);
            }
            let result = if allow_nan || values.iter().all(|v| v.is_finite()) {
                prog.eval_f64(&values) as f32
            } else {
                f32::NAN
            };
            out_vals.push(if result.is_finite() { result } else { f32::NAN });
        }
    }
    Ok((
        Selected {
            bands: rw_parts.len().max(1),
            values: out_vals,
        },
        orig_parts,
    ))
}

pub(crate) struct PointWindowAcc<'a> {
    method: Selection,
    quality_expr: Option<&'a str>,
    fold: Option<Fold<f64>>,
}

impl<'a> PointWindowAcc<'a> {
    pub(crate) fn new(method: Selection, quality_expr: Option<&'a str>) -> Self {
        Self {
            method,
            quality_expr,
            fold: None,
        }
    }

    pub(crate) fn push(
        &mut self,
        values: &[f64],
        integer: bool,
        absent: f64,
    ) -> Result<SceneStep, TilerError> {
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
                let win_qe = self
                    .quality_expr
                    .filter(|_| self.method.accepts_quality_expr());
                self.fold
                    .insert(Fold::try_new(self.method, nb, 1, win_qe)?.absent_as(f64::NAN))
            }
        };
        if f.bands() != nb {
            return Ok(SceneStep::Skipped);
        }
        add_temporal_scene(f, values.iter().copied(), integer, absent);
        Ok(if f.is_done() {
            SceneStep::Done
        } else {
            SceneStep::Added
        })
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
        return Err(TilerError::Empty);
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
    let prog = cogzilla_kernel::point_expr::NumexprProgram::parse(&rewritten, stacked_row.len())
        .map_err(|e| TilerError::BadRequest(e.to_string()))?;
    let orig_parts: Vec<String> = expression_parts(expr_raw).map(str::to_string).collect();
    let mut out_vals = Vec::with_capacity(prog.outputs().len());
    let mut band_names = Vec::with_capacity(prog.outputs().len());
    for p in 0..prog.outputs().len() {
        let val = crate::shims::point_eval(&prog, p, &stacked_row);
        out_vals.push(if val.is_finite() {
            Value::from(val)
        } else {
            Value::Null
        });
        band_names.push(format!("b{}", p + 1));
    }
    if out_vals.iter().all(Value::is_null) && mode == EpochFootprintMode::Intersection {
        return Err(TilerError::Empty);
    }
    Ok((out_vals, band_names, orig_parts))
}

pub(crate) struct TemporalRasterWindow<'a> {
    pub(crate) selection: Selection,
    /// `(label, hrefs)` pairs for each candidate scene in this window.
    pub(crate) scenes: Vec<(&'a str, &'a [String])>,
}

pub(crate) struct TemporalRasterSpec<'a> {
    pub(crate) tolerate_asset_failure: bool,
    pub(crate) expr_raw: &'a str,
    pub(crate) quality_expr: Option<&'a str>,
    pub(crate) bidx: &'a [u16],
    /// Multi-asset specs (pgSTAC); `None` means single-asset catalog scenes.
    pub(crate) assets: Option<&'a [crate::pgstac_ops::AssetSpec]>,
    pub(crate) asset_names: Option<&'a [String]>,
    pub(crate) nodata: Option<f64>,
    pub(crate) unscale: bool,
    pub(crate) bbox: [f64; 4],
    pub(crate) dst_crs: &'a CrsModel,
    pub(crate) out_w: u32,
    pub(crate) out_h: u32,
    pub(crate) poly_mask: Option<&'a PolygonMask>,
    pub(crate) limits: WindowByteLimits,
    pub(crate) empty_err: fn() -> TilerError,
}

pub(crate) async fn composite_temporal_raster_core<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    windows: &[TemporalRasterWindow<'_>],
    spec: &TemporalRasterSpec<'_>,
    resolve_resample: impl Fn(&OpenedCog) -> ResampleMode,
    apply_unscale: impl Fn(&mut RenderStyle, &[Arc<OpenedCog>]),
    reads_whole: impl Fn(&RenderStyle, cogzilla_raster::SampleType) -> bool,
) -> Result<TemporalComposite, TilerError> {
    validate_window_quality_expr(windows.iter().map(|w| w.selection), spec.quality_expr)?;

    let out_w = spec.out_w.clamp(1, 4096);
    let out_h = spec.out_h.clamp(1, 4096);
    let total_px = (out_w as usize).saturating_mul(out_h as usize);
    let n_epochs = windows.len().max(1);

    let mut per_window: Vec<Option<Selected<f64>>> = Vec::with_capacity(n_epochs);
    let mut used_assets = Vec::new();
    let mut failed_assets = Vec::new();

    let mut lease = ctx.working_mem.try_acquire(0)?;
    let mut retained = 0u64;
    let default_ortho = OrthoOptions::default();

    let probe = crate::work::current_cancel_probe();
    for (w_idx, win) in windows.iter().enumerate() {
        let mut acc = RasterWindowAcc::new(win.selection, spec.quality_expr, total_px, spec.limits);
        let mut tracker = SceneErrorTracker::default();

        'scene: for (scene_i, &(label, hrefs)) in win.scenes.iter().enumerate() {
            probe.check()?;
            if scene_i > 0 {
                tokio::task::consume_budget().await;
            }
            if let Some(assets) = spec.assets
                && (assets.is_empty() || hrefs.len() != assets.len())
            {
                continue;
            }
            let mut cogs = Vec::with_capacity(hrefs.len());
            for h in hrefs {
                match ctx
                    .open_cog(h)
                    .await
                    .map(|c| ctx.with_nodata(&c, spec.nodata))
                {
                    Ok(c) => cogs.push(c),
                    Err(e) => {
                        tracker.record_open_error(
                            std::slice::from_ref(h),
                            e,
                            spec.tolerate_asset_failure,
                            false,
                        )?;
                        continue 'scene;
                    }
                }
            }
            let resample = resolve_resample(&cogs[0]);

            // Resolve and validate per-asset bands before allocating working memory (#1689).
            let mut band_lists: Vec<Vec<u16>> = Vec::with_capacity(cogs.len());
            let mut planned_scene_nb = 0usize;
            for (idx, cog) in cogs.iter().enumerate() {
                let full = cog.index.full_res();
                let asset_idx = spec.assets.and_then(|a| a[idx].indexes.as_deref());
                let bands_sel: Vec<u16> = if let Some(bi) = asset_idx {
                    bi.to_vec()
                } else if !spec.bidx.is_empty() {
                    spec.bidx.to_vec()
                } else if spec.assets.is_some() {
                    (1..=full.samples_per_pixel.max(1)).collect()
                } else {
                    crate::zonal_native::select_default_bands(full, None)
                };
                for &b in &bands_sel {
                    if b == 0 || b > full.samples_per_pixel {
                        return Err(TilerError::band_out_of_range(
                            usize::from(b),
                            usize::from(full.samples_per_pixel),
                        ));
                    }
                }
                planned_scene_nb += bands_sel.len();
                band_lists.push(bands_sel);
            }

            acc.check_planned_bands(planned_scene_nb)?;
            let fold = Fold::<f64>::working_bytes(win.selection, planned_scene_nb, total_px);
            let held =
                Fold::<f64>::held_bytes(win.selection, scene_i + 1, planned_scene_nb, total_px);
            let scene_buf = planned_scene_nb.saturating_mul(total_px).saturating_mul(8);
            lease.try_grow_to(
                retained.saturating_add(fold.saturating_add(held).saturating_add(scene_buf) as u64),
            )?;

            let mut single_bytes: Option<bytes::Bytes> = None;
            let mut scene_bytes: Vec<u8> = Vec::new();
            let mut scene_integer = true;
            let prev_rendered = tracker.rendered_any;
            for ((cog, bands_sel), href) in cogs.iter().zip(band_lists).zip(hrefs) {
                let full = cog.index.full_res();
                let nb_expected = bands_sel.len();
                let mut band_req = RenderStyle::MultiBand {
                    bands_1based: bands_sel,
                };
                let single = [Arc::clone(cog)];
                if spec.unscale {
                    apply_unscale(&mut band_req, &single);
                }
                scene_integer &= reads_whole(&band_req, full.sample_type);
                let rendered = render_bbox_with_request(
                    ctx,
                    &single,
                    &BboxRenderRequest {
                        bbox: spec.bbox,
                        dst_crs: spec.dst_crs,
                        native_preview: false,
                        width: out_w,
                        height: out_h,
                        poly_mask: spec.poly_mask,
                        style: &band_req,
                        resample,
                        format: OutputFormat::RawF64,
                        nodata_override: spec.nodata,
                        custom_lut: None,
                        color_formula: None,
                        return_mask: true,
                        unscale: spec.unscale,
                        ortho: &default_ortho,
                    },
                )
                .await;
                let Some(raw) = tracker.observe_render(
                    rendered,
                    std::slice::from_ref(href),
                    spec.tolerate_asset_failure,
                )?
                else {
                    tracker.rendered_any = prev_rendered;
                    continue 'scene;
                };
                if raw.len() != nb_expected * total_px * 8 {
                    tracker.rendered_any = prev_rendered;
                    continue 'scene;
                }
                if cogs.len() == 1 {
                    single_bytes = Some(raw);
                } else {
                    scene_bytes.extend_from_slice(&raw);
                }
            }
            let absent = crate::mosaic::fold::scene_absent_f64(spec.nodata, &cogs[cogs.len() - 1]);
            let payload = single_bytes.as_deref().unwrap_or(&scene_bytes);
            probe.check()?;
            if acc
                .push(payload, absent, scene_integer)?
                .record(&mut used_assets, w_idx, label)
            {
                break;
            }
        }

        tracker.finish_temporal_window(w_idx, &mut failed_assets)?;
        let selected = acc.finish();
        retained += selected.as_ref().map_or(0, |s| s.values.len() as u64 * 8);
        lease.shrink_to(retained);
        per_window.push(selected);
    }

    if per_window.iter().any(Option::is_some) {
        let outputs = expression_parts(spec.expr_raw).count().max(1);
        let output_bytes = cogzilla_rt::checked_working_bytes(&[outputs, total_px, 4])
            .and_then(|bytes| retained.checked_add(bytes))
            .ok_or_else(|| ctx.working_mem.reject_too_large(u64::MAX))?;
        lease.try_grow_to(output_bytes)?;
    }

    let (selected, expr_descs) = eval_temporal_window_planes(
        per_window,
        total_px,
        spec.expr_raw,
        spec.asset_names,
        spec.empty_err,
    )?;

    Ok(TemporalComposite {
        selected,
        used_assets,
        failed_assets,
        expr_descs,
    })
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

    let per_window_budget = opts.max_median_buffer_bytes / windows.len().max(1);
    let limits = WindowByteLimits {
        working: if !ctx.working_mem_configured {
            per_window_budget
        } else {
            usize::MAX
        },
        held: per_window_budget,
    };
    let core_windows: Vec<TemporalRasterWindow<'_>> = windows
        .iter()
        .zip(window_urls)
        .map(|(win, urls)| TemporalRasterWindow {
            selection: win.selection,
            scenes: urls
                .iter()
                .take(64)
                .map(|u| (u.as_str(), std::slice::from_ref(u)))
                .collect(),
        })
        .collect();
    let spec = TemporalRasterSpec {
        tolerate_asset_failure: opts.tolerate_asset_failure,
        expr_raw: opts.expr_raw,
        quality_expr: opts.quality_expr,
        bidx: opts.bidx,
        assets: None,
        asset_names: None,
        nodata: opts.nodata,
        unscale: opts.unscale,
        bbox,
        dst_crs,
        out_w,
        out_h,
        poly_mask,
        limits,
        empty_err,
    };
    composite_temporal_raster_core(
        ctx,
        &core_windows,
        &spec,
        resolve_resample_for_cog,
        apply_unscale_for_cog,
        |style, st| crate::plan::dims::reads_whole_numbers(opts.unscale, style, st),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn composite_temporal_for_bbox<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    catalog: &dyn SceneCatalog,
    windows: &[TemporalWindow],
    opts: &TemporalRasterOpts<'_>,
    bbox: [f64; 4],
    max_size: u32,
    width: Option<u32>,
    height: Option<u32>,
    resolve_resample_for_cog: impl Fn(&OpenedCog) -> ResampleMode,
    apply_unscale_for_cog: impl Fn(&mut RenderStyle, &[Arc<OpenedCog>]),
) -> Result<(TemporalComposite, u32, u32), TilerError> {
    validate_window_quality_expr(windows.iter().map(|w| w.selection), opts.quality_expr)?;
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
    let empty_err = || TilerError::NotFound("no matching scenes in temporal windows".into());
    let (out_w, out_h) = if crate::MaxSize::from_raw(max_size) == crate::MaxSize::Native {
        let (mode, epochs) = inspect_temporal_window_expr(opts.expr_raw, windows.len())?;
        check_windows_availability(&window_urls, &epochs, mode, empty_err)?;
        let cog = crate::mosaic::engine::stats_reference_cog(
            ctx,
            window_urls
                .iter()
                .flat_map(|urls| urls.iter().take(64).map(String::as_str)),
            opts.tolerate_asset_failure,
        )
        .await?;
        crate::plan::dims::resolve_bbox_query_dims_with_ortho(
            ctx,
            &cog,
            &CrsModel::WGS84,
            bbox,
            bbox,
            0,
            width,
            height,
            &OrthoOptions::default(),
        )
    } else {
        let (def_w, def_h) = aspect_preserving_dims(bbox, max_size);
        resolve_query_dims(def_w, def_h, width, height)
    };
    let comp = composite_temporal_windows_raster(
        ctx,
        opts,
        windows,
        &window_urls,
        bbox,
        &CrsModel::WGS84,
        out_w,
        out_h,
        None,
        empty_err,
        resolve_resample_for_cog,
        apply_unscale_for_cog,
    )
    .await?;
    Ok((comp, out_w, out_h))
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
    if mask.is_empty() {
        validate_window_quality_expr(windows.iter().map(|w| w.selection), opts.quality_expr)?;
        return Ok((
            crate::zonal_native::empty_single_band_stats_json("b1", stats_opts),
            Vec::new(),
            Vec::new(),
        ));
    }
    crate::geo::pad_degenerate_wgs84_bbox(&mut bbox);
    let (comp, out_w, out_h) = composite_temporal_for_bbox(
        ctx,
        catalog,
        windows,
        opts,
        bbox,
        max_size,
        width,
        height,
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
    // Global statistics use the caller's exact extent, including degenerate bboxes.
    let (comp, out_w, out_h) = composite_temporal_for_bbox(
        ctx,
        catalog,
        windows,
        opts,
        wgs_bbox,
        max_size,
        width,
        height,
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
            (
                keys[b].as_str(),
                desc,
                &selected.values[b * n_px..(b + 1) * n_px],
            )
        })
        .collect();
    Ok(cogzilla_zonal::compute_exact_grid_polygon_stats_in_crs(
        &plane_refs,
        wgs_b,
        &CrsModel::WGS84,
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
    let tms_def = cogzilla_tms::lookup_tms(tms).ok_or_else(|| TilerError::unknown_tms(tms))?;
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
    let grid = if matches!(dst_crs, CrsModel::WEB_MERCATOR | CrsModel::WGS84) {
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
        dst_epsg: u16::try_from(tms_def.epsg).unwrap_or(0),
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
mod tests;
