//! Mosaic bbox compositing and folded zonal/global statistics helpers.

use std::sync::Arc;

use bytes::{Bytes, BytesMut};
use cogzilla_kernel::pixel_selection::{Fold, Selected, Selection};
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColorFormula, ColormapName, CustomColormap, OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_zonal::histogram::HistDtype;
use cogzilla_zonal::{
    PolygonMask, StatsOptions, compute_exact_grid_polygon_stats,
    compute_exact_grid_polygon_stats_f64, compute_f32_band_stats, compute_f64_band_stats,
};
use serde_json::{Map, Value};

use crate::array_type::{DtypeRule, SceneRounding, wider_type};
use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::plan::RenderStyle;
use crate::encode::{GEOTIFF_CONTENT_TYPE, encode_rgba_output};
use crate::error::TilerError;
use crate::mosaic::fold::{FirstAccumulator, SceneErrorTracker};
use crate::mosaic::gpu::FoldGpuExt;
use crate::mosaic::render_ops::{
    MAX_MEDIAN_BUFFER_BYTES, RawSceneFoldParams, SceneCrsBboxParams,
    default_raw_band_count,
    push_raw_f32_scene_to_fold, push_raw_f64_scene_to_fold, reads_whole_numbers,
    render_scene_crs_bbox, scene_data_bands_and_dtype, try_open_scene_cogs,
};
use crate::zonal_ext::compute_native_exact_mosaic_fold_stats;

/// Request options for [`render_mosaic_scenes_bbox_composite`].
#[derive(Debug, Clone)]
pub struct MosaicBboxCompositeOpts<'a> {
    pub pixel_selection: Selection,
    pub nodata: Option<f64>,
    pub unscale: bool,
    pub return_mask: bool,
    pub bidx_empty: bool,
    pub has_expr: bool,
    pub has_algorithm: bool,
    pub has_custom_colormap: bool,
    pub colormap: ColormapName,
    pub color_formula: Option<&'a ColorFormula>,
    pub quality_expr: Option<&'a str>,
}

/// Request options for [`compute_mosaic_scenes_statistics_with_fold`].
#[derive(Debug, Clone)]
pub struct MosaicStatsOpts<'a> {
    pub pixel_selection: Selection,
    pub nodata: Option<f64>,
    pub unscale: bool,
    pub resample: ResampleMode,
    pub max_size: u32,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub bidx: &'a [u16],
    pub assets: &'a [String],
    pub expr_raw: Option<&'a str>,
    pub orig_expr_raw: Option<&'a str>,
    pub quality_expr: Option<&'a str>,
}

use crate::mosaic::engine::catalog_err_to_tiler;
use crate::plan::dims::resolve_query_dims_f64;

/// Working-set cap for `Selection::First` `f64` mosaic outputs (`512 MiB`, matching pgSTAC's
/// `MAX_WORKING_BYTES`) so valid 2048×2048 multi-band `NpyF64` exports succeed (#1689).
const MAX_FIRST_F64_WORKING_BYTES: usize = 512 * 1024 * 1024;

/// Preflight a mosaic scene's working-set memory budget BEFORE rendering pixels (#1689).
///
/// Only checks single-scene working bytes (leaving `held_bytes` enforcement post-render so scenes
/// that miss the bbox or have mismatched band counts are skipped rather than falsely failing).
fn preflight_mosaic_scene_working_budget(
    method: Selection,
    nb: usize,
    total_px: usize,
    is_f64: bool,
    has_fill_mask: bool,
    max_bytes: usize,
    limit_hint: &str,
) -> Result<(), TilerError> {
    if nb == 0 || total_px == 0 {
        return Ok(());
    }
    if method == Selection::First && is_f64 {
        // Raw f64 scene + f64 accumulator (+ optional bool fill mask).
        let mask_bytes = if has_fill_mask { total_px } else { 0 };
        let required = nb
            .saturating_mul(total_px)
            .saturating_mul(16)
            .saturating_add(mask_bytes);
        if required > max_bytes {
            return Err(TilerError::BadRequest(format!(
                "mosaic f64 First working set ({required} bytes) exceeds {max_bytes}-byte limit; reduce {limit_hint}"
            )));
        }
        return Ok(());
    }
    if is_f64 {
        Fold::<f64>::check_working_limit(method, nb, total_px, max_bytes, limit_hint)
            .map_err(catalog_err_to_tiler)?;
    } else {
        Fold::<f32>::check_working_limit(method, nb, total_px, max_bytes, limit_hint)
            .map_err(catalog_err_to_tiler)?;
    }
    Ok(())
}

/// Composite up to 64 intersecting MosaicJSON or catalog scenes for `/mosaicjson/{bbox,feature}`,
/// `/mosaic/{name}/{bbox,feature}`, and non-WebMercator tiles.
#[allow(clippy::too_many_arguments)]
pub async fn render_mosaic_scenes_bbox_composite<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    scenes: &[Vec<String>],
    bbox: [f64; 4],
    dst_crs: &CrsModel,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&PolygonMask>,
    opts: &MosaicBboxCompositeOpts<'_>,
    fmt: OutputFormat,
    ct: &'static str,
    build_bands: impl Fn(u16, SampleType) -> Result<RenderStyle, TilerError>,
    resolve_scene_fmt: impl Fn(&OpenedCog, &RenderStyle, SampleType) -> OutputFormat,
    apply_unscale: impl Fn(&mut RenderStyle, &[Arc<OpenedCog>]),
    resolve_lut: impl Fn(&OpenedCog, &RenderStyle) -> Result<Option<CustomColormap>, TilerError>,
    resolve_resample: impl Fn(&OpenedCog) -> ResampleMode,
    paint_fn: impl Fn(Selected, usize, &RenderStyle, Option<&CustomColormap>) -> Result<Vec<u8>, TilerError>,
    wrap_output: impl Fn(Bytes, OutputFormat, bool) -> Bytes,
) -> Result<(Bytes, Vec<String>, Vec<String>), TilerError> {
    if scenes.is_empty() {
        return Err(TilerError::NotFound(
            "no mosaic scenes intersect requested bounds".into(),
        ));
    }
    let out_w = out_w.clamp(1, 4096);
    let out_h = out_h.clamp(1, 4096);
    let scenes = &scenes[..scenes.len().min(64)];
    let method = opts.pixel_selection;
    let total_px = (out_w as usize).saturating_mul(out_h as usize);
    let mut eff_fmt: Option<OutputFormat> = None;
    let mut first_bands: Option<RenderStyle> = None;
    let mut first_lut: Option<CustomColormap> = None;
    let mut first_acc: Option<FirstAccumulator> = None;
    let mut f64_dtype_rule = DtypeRule::empty();
    let mut fold_f64: Option<Fold<f64>> = None;
    let mut fold: Option<Fold> = None;
    let mut taken = 0usize;
    let mut tracker = SceneErrorTracker::default();

    let prescanned_widest_st: Option<SampleType> = if scenes.len() > 1
        && method != Selection::First
        && (matches!(fmt, OutputFormat::RawF32 | OutputFormat::Npy)
            || ct == GEOTIFF_CONTENT_TYPE
            || (ct == "image/png" && !opts.unscale && !opts.has_custom_colormap && opts.color_formula.is_none()))
    {
        let uris: Vec<String> = scenes.iter().take(64).flat_map(|s| s.iter().cloned()).collect();
        crate::mosaic::render_ops::prescan_widest_sample_type(tiler, uris, None).await
    } else {
        None
    };

    for (scene_i, scene) in scenes.iter().enumerate() {
        if scene_i > 0 {
            tokio::task::consume_budget().await;
        }
        let Some(cogs) =
            try_open_scene_cogs(&tiler.store, scene, opts.nodata, &mut tracker).await?
        else {
            continue;
        };
        let (data_bands, sample_type) = scene_data_bands_and_dtype(&cogs);
        let format_st = prescanned_widest_st.map_or(sample_type, |w| wider_type(w, sample_type));
        let mut bands = build_bands(data_bands, format_st)?;
        let scene_fmt = *eff_fmt.get_or_insert_with(|| resolve_scene_fmt(&cogs[0], &bands, format_st));
        let is_float_out = matches!(
            scene_fmt,
            OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
        );
        if !is_float_out {
            match bands {
                RenderStyle::MultiBand { ref bands_1based }
                    if !(method.by_last_band() && matches!(bands_1based.len(), 2 | 4)) =>
                {
                    return Err(TilerError::BadRequest(
                        "multi-band bidx (2 or 4..=15 bands) is only supported for .tif, .npy, or .f32 output"
                            .into(),
                    ));
                }
                RenderStyle::ExprMulti { ref progs }
                    if !(method.by_last_band() && matches!(progs.len(), 2 | 4)) =>
                {
                    return Err(TilerError::BadRequest(format!(
                        "unsupported expression count {} for visual image output (expected 1 or 3; use .tif, .npy, or .f32)",
                        progs.len()
                    )));
                }
                _ => {}
            }
        }
        if first_bands.is_none() {
            first_bands = Some(bands.clone());
        }
        bands.drop_terrain_nodata_height();
        if method.by_last_band()
            && opts.bidx_empty
            && !opts.has_expr
            && !opts.has_algorithm
            && data_bands >= 2
            && matches!(bands, RenderStyle::SingleBand { .. } | RenderStyle::Rgb { .. })
        {
            bands = RenderStyle::MultiBand {
                bands_1based: (1..=data_bands).collect(),
            };
        }
        if opts.unscale {
            apply_unscale(&mut bands, &cogs);
        }
        let custom_lut = if method.skips_custom_lut() && !opts.has_custom_colormap {
            None
        } else {
            resolve_lut(&cogs[0], &bands)?
        };
        if first_lut.is_none() && custom_lut.is_some() {
            first_lut = custom_lut.clone();
        }
        let resample = resolve_resample(&cogs[0]);
        if scenes.len() == 1 && method == Selection::First {
            let Some(d) = tracker.observe_render(
                render_scene_crs_bbox(
                    tiler,
                    &SceneCrsBboxParams {
                        cogs: &cogs,
                        bbox,
                        dst_crs,
                        out_w,
                        out_h,
                        poly_mask,
                        bands: &bands,
                        resample,
                        fmt: scene_fmt,
                        nodata: None,
                        custom_lut: custom_lut.as_ref(),
                        cf: opts.color_formula,
                        return_mask: opts.return_mask,
                        unscale: opts.unscale,
                    },
                )
                .await,
                scene,
                true,
            )? else {
                continue;
            };
            return Ok((
                wrap_output(d, scene_fmt, true),
                scene.clone(),
                tracker.failed_assets,
            ));
        }
        if method == Selection::First
            && matches!(scene_fmt, OutputFormat::RawF64 | OutputFormat::NpyF64)
        {
            let planned_nb = default_raw_band_count(&bands, method).max(1);
            preflight_mosaic_scene_working_budget(
                Selection::First,
                planned_nb,
                total_px,
                true,
                true,
                MAX_FIRST_F64_WORKING_BYTES,
                "width, height, or band count",
            )?;
            let scene_rule: DtypeRule = cogs
                .iter()
                .map(|c| c.index.full_res().sample_type)
                .collect();
            let acc = first_acc.get_or_insert_with(|| FirstAccumulator::f64(total_px, None));
            acc.merge_dtype(scene_rule);
            let Some(raw) = tracker.observe_render(
                render_scene_crs_bbox(
                    tiler,
                    &SceneCrsBboxParams {
                        cogs: &cogs,
                        bbox,
                        dst_crs,
                        out_w,
                        out_h,
                        poly_mask,
                        bands: &bands,
                        resample,
                        fmt: OutputFormat::RawF64,
                        nodata: None,
                        custom_lut: None,
                        cf: None,
                        return_mask: true,
                        unscale: opts.unscale,
                    },
                )
                .await,
                scene,
                true,
            )? else {
                continue;
            };
            tracker.used_assets.extend(scene.iter().cloned());
            let expected_nb = bands.output_bands().max(1);
            let round = SceneRounding::of(reads_whole_numbers(opts.unscale, &bands, sample_type), sample_type, resample);
            acc.push_f64_bytes_exact(&raw, expected_nb, out_h as usize, out_w as usize, round)?;
            if acc.is_complete() {
                break;
            }
            continue;
        }
        if matches!(scene_fmt, OutputFormat::RawF64 | OutputFormat::NpyF64) {
            let planned_nb = default_raw_band_count(&bands, method).max(1);
            preflight_mosaic_scene_working_budget(
                method,
                planned_nb,
                total_px,
                true,
                false,
                MAX_MEDIAN_BUFFER_BYTES,
                "width, height, or band count",
            )?;
            let scene_rule: DtypeRule = cogs
                .iter()
                .map(|c| c.index.full_res().sample_type)
                .collect();
            f64_dtype_rule = f64_dtype_rule.merge(scene_rule);
            let Some(raw) = tracker.observe_render(
                render_scene_crs_bbox(
                    tiler,
                    &SceneCrsBboxParams {
                        cogs: &cogs,
                        bbox,
                        dst_crs,
                        out_w,
                        out_h,
                        poly_mask,
                        bands: &bands,
                        resample,
                        fmt: OutputFormat::RawF64,
                        nodata: None,
                        custom_lut: None,
                        cf: None,
                        return_mask: true,
                        unscale: opts.unscale,
                    },
                )
                .await,
                scene,
                true,
            )? else {
                continue;
            };
            let integer = reads_whole_numbers(opts.unscale, &bands, sample_type);
            let absent = opts
                .nodata
                .or(cogs[0].index.nodata_f64)
                .or_else(|| cogs[0].index.nodata.map(f64::from))
                .unwrap_or(0.0);
            if !push_raw_f64_scene_to_fold(
                &mut fold_f64,
                &mut taken,
                bands.output_bands().max(1),
                &RawSceneFoldParams {
                    raw: &raw,
                    score_raw: None,
                    n_px: total_px,
                    method,
                    integer,
                    absent,
                    quality_expr: opts.quality_expr,
                    limit_hint: "width, height, or band count",
                    round: SceneRounding::of(integer, sample_type, resample),
                    score_round: None,
                },
            )? {
                continue;
            }
            tracker.used_assets.extend(scene.iter().cloned());
            if fold_f64.as_ref().is_some_and(Fold::is_done) {
                break;
            }
            continue;
        }
        if is_float_out || method != Selection::First {
            let planned_nb = default_raw_band_count(&bands, method).max(1);
            preflight_mosaic_scene_working_budget(
                method,
                planned_nb,
                total_px,
                false,
                false,
                MAX_MEDIAN_BUFFER_BYTES,
                "width, height, or band count",
            )?;
            let Some(raw) = tracker.observe_render(
                render_scene_crs_bbox(
                    tiler,
                    &SceneCrsBboxParams {
                        cogs: &cogs,
                        bbox,
                        dst_crs,
                        out_w,
                        out_h,
                        poly_mask,
                        bands: &bands,
                        resample,
                        fmt: OutputFormat::RawF32,
                        nodata: None,
                        custom_lut: None,
                        cf: None,
                        return_mask: true,
                        unscale: opts.unscale,
                    },
                )
                .await,
                scene,
                true,
            )? else {
                continue;
            };
            let integer = reads_whole_numbers(opts.unscale, &bands, sample_type);
            let absent = opts.nodata.map(|v| v as f32).or(cogs[0].index.nodata).unwrap_or(0.0);
            if !push_raw_f32_scene_to_fold(
                &mut fold,
                &mut taken,
                &RawSceneFoldParams {
                    raw: &raw,
                    score_raw: None,
                    n_px: total_px,
                    method,
                    integer,
                    absent,
                    quality_expr: opts.quality_expr,
                    limit_hint: "width, height, or band count",
                    round: SceneRounding::of(integer, sample_type, resample),
                    score_round: None,
                },
            )? {
                continue;
            }
            tracker.used_assets.extend(scene.iter().cloned());
            if fold.as_ref().is_some_and(Fold::is_done) {
                break;
            }
            continue;
        }
        let Some(raw) = tracker.observe_render(
            render_scene_crs_bbox(
                tiler,
                &SceneCrsBboxParams {
                    cogs: &cogs,
                    bbox,
                    dst_crs,
                    out_w,
                    out_h,
                    poly_mask,
                    bands: &bands,
                    resample,
                    fmt: OutputFormat::RawRgba,
                    nodata: None,
                    custom_lut: custom_lut.as_ref(),
                    cf: opts.color_formula,
                    return_mask: true,
                    unscale: opts.unscale,
                },
            )
            .await,
            scene,
            true,
        )? else {
            continue;
        };
        tracker.used_assets.extend(scene.iter().cloned());
        let acc = first_acc.get_or_insert_with(|| FirstAccumulator::rgba(total_px));
        if !acc.push_rgba(&raw) {
            continue;
        }
        if acc.is_complete() {
            break;
        }
    }
    if !tracker.rendered_any
        && let Some(err) = tracker.last_err.take()
    {
        return Err(err);
    }
    if !tracker.any_ok() {
        return Err(TilerError::NotFound(
            "no readable mosaic scenes intersect requested bounds".into(),
        ));
    }
    let (used_assets, failed_assets) = (tracker.used_assets, tracker.failed_assets);
    let final_fmt = eff_fmt.unwrap_or(fmt);
    if method == Selection::First
        && matches!(final_fmt, OutputFormat::RawF64 | OutputFormat::NpyF64)
    {
        let default_nb = first_bands
            .as_ref()
            .map(|b| default_raw_band_count(b, method))
            .unwrap_or(1);
        let (out_nb, vals_f64, _, _, out_kind_f64) = match first_acc {
            Some(acc) => acc.into_f64(default_nb),
            None => (
                default_nb,
                vec![f64::NAN; default_nb * total_px],
                Vec::new(),
                0,
                None,
            ),
        };
        if matches!(final_fmt, OutputFormat::NpyF64) {
            let kind = out_kind_f64.unwrap_or(SampleType::Float64);
            let npy = cogzilla_kernel::encode_npy_typed_f64(
                &vals_f64,
                out_nb,
                out_h as usize,
                out_w as usize,
                kind,
                crate::output::select::npy_absent_fill(opts.unscale, opts.return_mask, opts.nodata),
                opts.return_mask,
            );
            let out = if ct == GEOTIFF_CONTENT_TYPE {
                wrap_output(npy, final_fmt, true)
            } else {
                npy
            };
            return Ok((out, used_assets, failed_assets));
        }
        let mut raw_buf = BytesMut::with_capacity(vals_f64.len() * 8);
        for v in vals_f64 {
            raw_buf.extend_from_slice(&v.to_le_bytes());
        }
        return Ok((
            wrap_output(raw_buf.freeze(), final_fmt, true),
            used_assets,
            failed_assets,
        ));
    }
    if matches!(final_fmt, OutputFormat::RawF64 | OutputFormat::NpyF64) {
        let (out_nb, mut vals_f64): (usize, Vec<f64>) = match fold_f64.and_then(Fold::finish) {
            Some(Selected { bands, values }) => (bands, values),
            None => {
                let nb = first_bands
                    .as_ref()
                    .map(|b| default_raw_band_count(b, method))
                    .unwrap_or(1);
                let fill = if method == Selection::Count {
                    0.0
                } else {
                    f64::NAN
                };
                (nb, vec![fill; nb * total_px])
            }
        };
        if method == Selection::Count
            && let Some(mask) = poly_mask
        {
            let kept = mask.rasterize_all_touched(out_w as usize, out_h as usize, bbox, dst_crs);
            for (v, &inside) in vals_f64.iter_mut().zip(&kept) {
                if !inside {
                    *v = f64::NAN;
                }
            }
        }
        if matches!(final_fmt, OutputFormat::NpyF64) {
            let kind = match method {
                Selection::Count => {
                    if scenes.len() <= 255 {
                        SampleType::Uint8
                    } else {
                        SampleType::Uint16
                    }
                }
                Selection::Stdev => SampleType::Float64,
                Selection::Iqr => SampleType::Float32,
                _ => f64_dtype_rule.resolve().unwrap_or(SampleType::Float64),
            };
            let npy = cogzilla_kernel::encode_npy_typed_f64(
                &vals_f64,
                out_nb,
                out_h as usize,
                out_w as usize,
                kind,
                crate::output::select::npy_absent_fill(opts.unscale, opts.return_mask, opts.nodata),
                opts.return_mask,
            );
            let out = if ct == GEOTIFF_CONTENT_TYPE {
                wrap_output(npy, final_fmt, true)
            } else {
                npy
            };
            return Ok((out, used_assets, failed_assets));
        }
        let mut raw_buf = BytesMut::with_capacity(vals_f64.len() * 8);
        for v in vals_f64 {
            raw_buf.extend_from_slice(&v.to_le_bytes());
        }
        return Ok((
            wrap_output(raw_buf.freeze(), final_fmt, true),
            used_assets,
            failed_assets,
        ));
    }
    if matches!(
        final_fmt,
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
    ) || method != Selection::First
    {
        let gpu_selected = fold
            .as_ref()
            .and_then(|f| f.try_gpu_composite(tiler, out_w, out_h));
        let (out_nb, mut combined): (usize, Vec<f32>) =
            match gpu_selected.or_else(|| fold.and_then(Fold::finish)) {
                Some(Selected { bands, values }) => (bands, values),
                None => {
                    let nb = first_bands
                        .as_ref()
                        .map(|b| default_raw_band_count(b, method))
                        .unwrap_or(1);
                    let fill = if method == Selection::Count {
                        0.0
                    } else {
                        f32::NAN
                    };
                    (nb, vec![fill; nb * total_px])
                }
            };
        if method == Selection::Count
            && let Some(mask) = poly_mask
        {
            let kept = mask.rasterize_all_touched(out_w as usize, out_h as usize, bbox, dst_crs);
            for (v, &inside) in combined.iter_mut().zip(&kept) {
                if !inside {
                    *v = f32::NAN;
                }
            }
        }
        if matches!(
            final_fmt,
            OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
        ) {
            if matches!(final_fmt, OutputFormat::RawF64 | OutputFormat::NpyF64) {
                let vals_f64: Vec<f64> = combined.into_iter().map(f64::from).collect();
                if matches!(final_fmt, OutputFormat::NpyF64) && ct != GEOTIFF_CONTENT_TYPE {
                    return Ok((
                        cogzilla_kernel::encode_npy_typed_f64(
                            &vals_f64,
                            out_nb,
                            out_h as usize,
                            out_w as usize,
                            SampleType::Float64,
                            None,
                            opts.return_mask,
                        ),
                        used_assets,
                        failed_assets,
                    ));
                }
                let mut raw_buf = BytesMut::with_capacity(vals_f64.len() * 8);
                for v in vals_f64 {
                    raw_buf.extend_from_slice(&v.to_le_bytes());
                }
                return Ok((
                    wrap_output(raw_buf.freeze(), final_fmt, true),
                    used_assets,
                    failed_assets,
                ));
            }
            let mut raw_buf = BytesMut::with_capacity(combined.len() * 4);
            for v in combined {
                raw_buf.extend_from_slice(&v.to_le_bytes());
            }
            let raw = raw_buf.freeze();
            if matches!(final_fmt, OutputFormat::Npy)
                && ct != GEOTIFF_CONTENT_TYPE
                && ct != "image/png"
            {
                return Ok((
                    cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(
                        raw,
                        out_nb,
                        out_h,
                        out_w,
                        opts.return_mask,
                    ),
                    used_assets,
                    failed_assets,
                ));
            }
            let wrap_fmt = if ct == "image/png" && matches!(final_fmt, OutputFormat::Npy) {
                OutputFormat::RawF32
            } else {
                final_fmt
            };
            return Ok((wrap_output(raw, wrap_fmt, true), used_assets, failed_assets));
        }
        let fallback_bands = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: opts.colormap,
        };
        let paint_bands = first_bands.as_ref().unwrap_or(&fallback_bands);
        let rgba = paint_fn(
            Selected {
                bands: out_nb,
                values: combined,
            },
            total_px,
            paint_bands,
            first_lut.as_ref(),
        )?;
        let data = crate::encode::encode_mosaic_rgba_output(
            paint_bands,
            out_w as usize,
            out_h as usize,
            &rgba,
            final_fmt,
            opts.return_mask,
        );
        return Ok((wrap_output(data, final_fmt, false), used_assets, failed_assets));
    }
    let mut acc = match first_acc {
        Some(acc) => acc.into_rgba().0,
        None => vec![0u8; total_px * 4],
    };
    // A terrain encoding's `nodata_height` goes into the pixels no scene reached.
    if let Some(fill) = first_bands.as_ref().and_then(RenderStyle::terrain_nodata_fill) {
        crate::encode::fill_clear_pixels(&mut acc, fill);
    }
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    let data = if let Some(gpu) = tiler.accelerated() {
        gpu.encode_rgba_output(out_w as usize, out_h as usize, &acc, final_fmt, opts.return_mask)
    } else {
        encode_rgba_output(out_w as usize, out_h as usize, &acc, final_fmt, opts.return_mask)
    };
    #[cfg(not(all(feature = "gpu", not(target_arch = "wasm32"))))]
    let data = encode_rgba_output(out_w as usize, out_h as usize, &acc, final_fmt, opts.return_mask);
    Ok((wrap_output(data, final_fmt, false), used_assets, failed_assets))
}

/// Compute statistics over a mosaicked set of assets folded through [`Fold`]
/// (honouring all 9 `pixel_selection` methods, `bidx`, `unscale`, `nodata`, `width`/`height`,
/// `max_size`, and optional `poly_mask`), returning `(stats_json, used_assets, failed_assets)`.
#[allow(clippy::too_many_arguments)]
pub async fn compute_mosaic_scenes_statistics_with_fold<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    scenes: &[Vec<String>],
    wgs_bbox: [f64; 4],
    poly_mask: Option<&PolygonMask>,
    opts: &MosaicStatsOpts<'_>,
    stats_opts: &StatsOptions,
    build_expr_bands: impl Fn(u16, SampleType) -> Result<RenderStyle, TilerError>,
    resolve_fallback_dims: impl Fn(&OpenedCog, [f64; 4], u32) -> (u32, u32),
) -> Result<(Value, Vec<String>, Vec<String>), TilerError> {
    if scenes.is_empty() {
        return Err(TilerError::NotFound(
            "no mosaic scenes intersect requested geometry".into(),
        ));
    }
    let scenes = &scenes[..scenes.len().min(64)];
    let method = opts.pixel_selection;
    let dst_crs = CrsModel::Geographic;
    let mut tracker = SceneErrorTracker::default();

    if let Some(mask) = poly_mask
        && opts.width.is_none()
        && opts.height.is_none()
        && opts.expr_raw.is_none()
        && scenes.iter().all(|s| s.len() == 1)
    {
        let mut opened: Vec<(String, Arc<OpenedCog>)> = Vec::with_capacity(scenes.len());
        for scene in scenes {
            let u = &scene[0];
            match tiler
                .open_cog(u)
                .await
                .map(|c| tiler.store.with_nodata(&c, opts.nodata))
            {
                Ok(c) => opened.push((u.clone(), c)),
                Err(e) => tracker.record_open_error(scene, e, true, false)?,
            }
        }
        if opened.is_empty() {
            return Err(tracker.last_err.unwrap_or_else(|| {
                TilerError::NotFound("no readable mosaic scenes intersect requested bounds".into())
            }));
        }
        let mut exact_opts = stats_opts.clone();
        if exact_opts.hist_dtype.is_none() {
            let band_dtype =
                HistDtype::for_sample_type(opened[0].1.index.full_res().sample_type, opts.unscale);
            exact_opts.hist_dtype = Some(if method == Selection::Count {
                HistDtype::Float64
            } else {
                band_dtype
            });
        }
        if let Some(exact) = compute_native_exact_mosaic_fold_stats(
            tiler,
            &opened,
            &crate::zonal_ext::native::MosaicFoldStatsParams {
                pm: mask,
                max_size: opts.max_size,
                unscale: opts.unscale,
                nodata_override: None,
                method,
                quality_expr: opts.quality_expr,
                max_fold_bytes: MAX_MEDIAN_BUFFER_BYTES,
                opts: &exact_opts,
            },
        )
        .await?
        {
            return Ok((exact.0, exact.1, tracker.failed_assets));
        }
    }

    let mut eff_bbox = wgs_bbox;
    let mut out_dims: Option<(u32, u32)> = None;
    let mut first_sample_type: Option<SampleType> = None;
    let mut selected_bidx: Vec<u16> = Vec::new();
    let mut band_descs: Vec<String> = Vec::new();
    let mut expr_bands_tmpl: Option<RenderStyle> = None;
    let mut use_f64: Option<bool> = None;
    let mut fold_f64: Option<Fold<f64>> = None;
    let mut fold: Option<Fold> = None;
    let mut taken = 0usize;
    // Scenes the exact fast path already failed to open stay recorded in `tracker` (so they still
    // reach `X-Failed-Assets` when `First` finishes early) and are not re-fetched here.
    let fast_path_failed = tracker.failed_assets.len();

    for (scene_i, scene) in scenes.iter().enumerate() {
        if scene_i > 0 {
            tokio::task::consume_budget().await;
        }
        if scene.first().is_some_and(|u| tracker.failed_assets[..fast_path_failed].contains(u)) {
            continue;
        }
        let Some(cogs) =
            try_open_scene_cogs(&tiler.store, scene, opts.nodata, &mut tracker).await?
        else {
            continue;
        };
        let full = cogs[0].index.full_res();
        let (data_bands, sample_type) = scene_data_bands_and_dtype(&cogs);
        first_sample_type.get_or_insert(sample_type);
        let (out_w, out_h) = match out_dims {
            Some(d) => d,
            None => {
                if eff_bbox[2] <= eff_bbox[0] || eff_bbox[3] <= eff_bbox[1] {
                    let (px_dx, px_dy) = if matches!(
                        tiler.get_or_build_crs(&cogs[0]),
                        Ok(CrsModel::Geographic)
                    ) && full.pixel_to_crs.a.abs() > 1e-12
                        && full.pixel_to_crs.e.abs() > 1e-12
                    {
                        (full.pixel_to_crs.a.abs(), full.pixel_to_crs.e.abs())
                    } else if let Ok(crs) = tiler.get_or_build_crs(&cogs[0]) {
                        let b = crs.wgs84_bounds(
                            &full.pixel_to_crs,
                            full.gcp_poly.as_deref(),
                            full.width,
                            full.height,
                        );
                        (
                            ((b[2] - b[0]).abs() / full.width.max(1) as f64).max(1e-6),
                            ((b[3] - b[1]).abs() / full.height.max(1) as f64).max(1e-6),
                        )
                    } else {
                        (1e-5, 1e-5)
                    };
                    if eff_bbox[2] <= eff_bbox[0] {
                        eff_bbox[0] -= 0.5 * px_dx;
                        eff_bbox[2] += 0.5 * px_dx;
                    }
                    if eff_bbox[3] <= eff_bbox[1] {
                        eff_bbox[1] -= 0.5 * px_dy;
                        eff_bbox[3] += 0.5 * px_dy;
                    }
                }
                let cap = if opts.max_size == 0 {
                    4096
                } else {
                    opts.max_size.clamp(1, 4096)
                };
                let (w, h) = if matches!(
                    tiler.get_or_build_crs(&cogs[0]),
                    Ok(CrsModel::Geographic)
                ) && full.pixel_to_crs.b.abs() < 1e-12
                    && full.pixel_to_crs.d.abs() < 1e-12
                    && full.pixel_to_crs.a.abs() > 1e-12
                    && full.pixel_to_crs.e.abs() > 1e-12
                {
                    let nat_w_f = (eff_bbox[2] - eff_bbox[0]).abs() / full.pixel_to_crs.a.abs();
                    let nat_h_f = (eff_bbox[3] - eff_bbox[1]).abs() / full.pixel_to_crs.e.abs();
                    if opts.width.is_some() || opts.height.is_some() {
                        resolve_query_dims_f64(nat_w_f, nat_h_f, opts.width, opts.height)
                    } else {
                        let nat_w = nat_w_f.round().max(1.0) as u32;
                        let nat_h = nat_h_f.round().max(1.0) as u32;
                        if nat_w.max(nat_h) <= cap {
                            (nat_w, nat_h)
                        } else if nat_w >= nat_h {
                            let h = ((nat_h as f64 / nat_w as f64) * cap as f64)
                                .ceil()
                                .clamp(1.0, cap as f64) as u32;
                            (cap, h)
                        } else {
                            let w = ((nat_w as f64 / nat_h as f64) * cap as f64)
                                .ceil()
                                .clamp(1.0, cap as f64) as u32;
                            (w, cap)
                        }
                    }
                } else {
                    resolve_fallback_dims(&cogs[0], eff_bbox, cap)
                };
                let dims = (w.clamp(1, 4096), h.clamp(1, 4096));
                out_dims = Some(dims);
                let (bidx, descs, expr_tmpl) = resolve_mosaic_stats_bands(
                    &cogs,
                    data_bands,
                    sample_type,
                    opts,
                    &build_expr_bands,
                )?;
                selected_bidx = bidx;
                band_descs = descs;
                expr_bands_tmpl = expr_tmpl;
                dims
            }
        };
        let total_px = (out_w as usize).saturating_mul(out_h as usize);
        let bands = expr_bands_tmpl
            .clone()
            .unwrap_or_else(|| RenderStyle::MultiBand {
                bands_1based: selected_bidx.clone(),
            });
        let scene_use_f64 = match use_f64 {
            Some(v) => v,
            None => {
                let mut any_wide = sample_type.needs_f64();
                if !any_wide
                    && !opts.unscale
                    && opts.expr_raw.is_none()
                    && crate::output::select::supports_exact_f64_resample(opts.resample)
                    && scenes.len() > 1
                {
                    for later in scenes.iter().skip(1).take(63) {
                        for href in later {
                            if let Ok(cog) =
                                tiler.open_cog(href).await
                                && cog.index.full_res().sample_type.needs_f64()
                            {
                                any_wide = true;
                                break;
                            }
                        }
                        if any_wide {
                            break;
                        }
                    }
                }
                let v = any_wide
                    && !opts.unscale
                    && opts.expr_raw.is_none()
                    && crate::output::select::supports_exact_f64_resample(opts.resample);
                use_f64 = Some(v);
                v
            }
        };
        let planned_nb = default_raw_band_count(&bands, method).max(1);
        let stats_cap = if method == Selection::First && scene_use_f64 {
            MAX_FIRST_F64_WORKING_BYTES
        } else {
            MAX_MEDIAN_BUFFER_BYTES
        };
        preflight_mosaic_scene_working_budget(
            method,
            planned_nb,
            total_px,
            scene_use_f64,
            false,
            stats_cap,
            "max_size, width, height, or band count",
        )?;
        let Some(raw) = tracker.observe_render(
            render_scene_crs_bbox(
                tiler,
                &SceneCrsBboxParams {
                    cogs: &cogs,
                    bbox: eff_bbox,
                    dst_crs: &dst_crs,
                    out_w,
                    out_h,
                    poly_mask: None,
                    bands: &bands,
                    resample: opts.resample,
                    fmt: if scene_use_f64 {
                        OutputFormat::RawF64
                    } else {
                        OutputFormat::RawF32
                    },
                    nodata: None,
                    custom_lut: None,
                    cf: None,
                    return_mask: true,
                    unscale: opts.unscale,
                },
            )
            .await,
            scene,
            true,
        )? else {
            continue;
        };
        let integer = reads_whole_numbers(opts.unscale, &bands, sample_type);
        if scene_use_f64 {
            let absent = opts
                .nodata
                .or(cogs[0].index.nodata_f64)
                .or_else(|| cogs[0].index.nodata.map(f64::from))
                .unwrap_or(0.0);
            if !push_raw_f64_scene_to_fold(
                &mut fold_f64,
                &mut taken,
                bands.output_bands().max(1),
                &RawSceneFoldParams {
                    raw: &raw,
                    score_raw: None,
                    n_px: total_px,
                    method,
                    integer,
                    absent,
                    quality_expr: opts.quality_expr,
                    limit_hint: "max_size, width, height, or band count",
                    round: SceneRounding::of(integer, sample_type, opts.resample),
                    score_round: None,
                },
            )? {
                continue;
            }
            tracker.used_assets.extend(scene.iter().cloned());
            if fold_f64.as_ref().is_some_and(Fold::is_done) {
                break;
            }
            continue;
        }
        let absent = opts.nodata.map(|v| v as f32).or(cogs[0].index.nodata).unwrap_or(0.0);
        if !push_raw_f32_scene_to_fold(
            &mut fold,
            &mut taken,
            &RawSceneFoldParams {
                raw: &raw,
                score_raw: None,
                n_px: total_px,
                method,
                integer,
                absent,
                quality_expr: opts.quality_expr,
                limit_hint: "max_size, width, height, or band count",
                round: SceneRounding::of(integer, sample_type, opts.resample),
                score_round: None,
            },
        )? {
            continue;
        }
        tracker.used_assets.extend(scene.iter().cloned());
        if fold.as_ref().is_some_and(Fold::is_done) {
            break;
        }
    }

    if !tracker.rendered_any {
        if let Some(err) = tracker.last_err.take() {
            return Err(err);
        }
        if let Some(mask) = poly_mask
            && out_dims.is_some()
        {
            let geom_kind = (!mask.is_empty()).then(|| cogzilla_zonal::geom_kind_for_mask(mask));
            return Ok((
                build_empty_mosaic_stats_json(
                    &selected_bidx,
                    &band_descs,
                    first_sample_type,
                    method,
                    opts,
                    stats_opts,
                    geom_kind,
                ),
                Vec::new(),
                Vec::new(),
            ));
        }
        return Err(TilerError::NotFound(
            "no readable mosaic scenes intersect requested bounds".into(),
        ));
    }
    let (used_assets, failed_assets) = (tracker.used_assets, tracker.failed_assets);

    let (out_w, out_h) = out_dims.unwrap_or((1, 1));
    let total_px = (out_w as usize).saturating_mul(out_h as usize);
    let mut eff_opts = stats_opts.clone();
    if eff_opts.hist_dtype.is_none()
        && let Some(st) = first_sample_type
    {
        let band_dtype = HistDtype::for_sample_type(st, opts.unscale);
        eff_opts.hist_dtype = Some(if method == Selection::Count {
            HistDtype::Float64
        } else if let Some(expr) = opts.expr_raw {
            HistDtype::for_expression(expr, band_dtype)
        } else {
            band_dtype
        });
    }
    let key_desc = |bi: usize| {
        let key = if method == Selection::Count {
            "b1".to_string()
        } else {
            format!("b{}", selected_bidx.get(bi).copied().unwrap_or((bi + 1) as u16))
        };
        let desc = if method == Selection::Count {
            "count".to_string()
        } else {
            band_descs.get(bi).cloned().unwrap_or_else(|| key.clone())
        };
        (key, desc)
    };
    if use_f64 == Some(true) {
        let (out_nb, combined): (usize, Vec<f64>) = match fold_f64.and_then(Fold::finish) {
            Some(Selected { bands, values }) => (bands, values),
            None => {
                let nb = if method == Selection::Count {
                    1
                } else if method.by_last_band() {
                    selected_bidx.len().saturating_sub(1).max(1)
                } else {
                    selected_bidx.len().max(1)
                };
                (nb, vec![f64::NAN; nb * total_px])
            }
        };
        if let Some(mask) = poly_mask {
            let keys_descs: Vec<(String, String)> = (0..out_nb).map(key_desc).collect();
            let plane_refs: Vec<(&str, &str, &[f64])> = keys_descs
                .iter()
                .enumerate()
                .map(|(bi, (k, d))| {
                    (
                        k.as_str(),
                        d.as_str(),
                        &combined[bi * total_px..(bi + 1) * total_px],
                    )
                })
                .collect();
            let json = compute_exact_grid_polygon_stats_f64(
                &plane_refs,
                eff_bbox,
                out_w as usize,
                out_h as usize,
                mask,
                &eff_opts,
            )?;
            return Ok((json, used_assets, failed_assets));
        }
        let mut out = Map::new();
        for bi in 0..out_nb {
            let plane = &combined[bi * total_px..(bi + 1) * total_px];
            let (key, desc) = key_desc(bi);
            out.insert(key, compute_f64_band_stats(plane, &desc, &eff_opts));
        }
        return Ok((Value::Object(out), used_assets, failed_assets));
    }
    let (out_nb, combined): (usize, Vec<f32>) = match fold.and_then(Fold::finish) {
        Some(Selected { bands, values }) => (bands, values),
        None => {
            let nb = if method == Selection::Count {
                1
            } else if method.by_last_band() {
                selected_bidx.len().saturating_sub(1).max(1)
            } else {
                selected_bidx.len().max(1)
            };
            (nb, vec![f32::NAN; nb * total_px])
        }
    };
    if let Some(mask) = poly_mask {
        let keys_descs: Vec<(String, String)> = (0..out_nb).map(key_desc).collect();
        let plane_refs: Vec<(&str, &str, &[f32])> = keys_descs
            .iter()
            .enumerate()
            .map(|(bi, (k, d))| {
                (
                    k.as_str(),
                    d.as_str(),
                    &combined[bi * total_px..(bi + 1) * total_px],
                )
            })
            .collect();
        let json = compute_exact_grid_polygon_stats(
            &plane_refs,
            eff_bbox,
            out_w as usize,
            out_h as usize,
            mask,
            &eff_opts,
        )?;
        return Ok((json, used_assets, failed_assets));
    }

    let mut out = Map::new();
    for bi in 0..out_nb {
        let plane = &combined[bi * total_px..(bi + 1) * total_px];
        let (key, desc) = key_desc(bi);
        out.insert(key, compute_f32_band_stats(plane, &desc, &eff_opts));
    }
    Ok((Value::Object(out), used_assets, failed_assets))
}

type ResolvedMosaicStatsBands = (Vec<u16>, Vec<String>, Option<RenderStyle>);

fn resolve_mosaic_stats_bands(
    cogs: &[Arc<OpenedCog>],
    data_bands: u16,
    sample_type: SampleType,
    opts: &MosaicStatsOpts<'_>,
    build_expr_bands: &impl Fn(u16, SampleType) -> Result<RenderStyle, TilerError>,
) -> Result<ResolvedMosaicStatsBands, TilerError> {
    if opts.expr_raw.is_some() {
        let req = build_expr_bands(data_bands, sample_type)?;
        let out_count = req.output_bands();
        let selected_bidx = (1..=out_count as u16).collect();
        let raw_parts: Vec<String> = opts
            .orig_expr_raw
            .map(|r| {
                r.split(';')
                    .map(str::trim)
                    .filter(|p| !p.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let band_descs = (0..out_count)
            .map(|i| {
                raw_parts
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| format!("b{}", i + 1))
            })
            .collect();
        return Ok((selected_bidx, band_descs, Some(req)));
    }
    let selected_bidx = if opts.bidx.is_empty() {
        (1..=data_bands.max(1)).collect()
    } else {
        for &b in opts.bidx {
            if b == 0 || b > data_bands {
                return Err(TilerError::band_out_of_range(
                    usize::from(b),
                    usize::from(data_bands),
                ));
            }
        }
        opts.bidx.to_vec()
    };
    let band_descs = if cogs.len() > 1 {
        selected_bidx
            .iter()
            .map(|&b| {
                opts.assets
                    .get((b - 1) as usize)
                    .cloned()
                    .unwrap_or_else(|| format!("b{b}"))
            })
            .collect()
    } else {
        selected_bidx
            .iter()
            .map(|&b| {
                cogs[0]
                    .index
                    .band_descriptions
                    .get((b - 1) as usize)
                    .filter(|s| !s.is_empty())
                    .cloned()
                    .unwrap_or_else(|| format!("b{b}"))
            })
            .collect()
    };
    Ok((selected_bidx, band_descs, None))
}

fn build_empty_mosaic_stats_json(
    selected_bidx: &[u16],
    band_descs: &[String],
    first_sample_type: Option<SampleType>,
    method: Selection,
    opts: &MosaicStatsOpts<'_>,
    stats_opts: &StatsOptions,
    geom_kind: Option<cogzilla_zonal::ZonalGeomKind>,
) -> Value {
    let out_nb = if method == Selection::Count {
        1
    } else if method.by_last_band() {
        selected_bidx.len().saturating_sub(1).max(1)
    } else {
        selected_bidx.len().max(1)
    };
    let mut eff_opts = stats_opts.clone();
    if eff_opts.hist_dtype.is_none()
        && let Some(st) = first_sample_type
    {
        let band_dtype = HistDtype::for_sample_type(st, opts.unscale);
        eff_opts.hist_dtype = Some(if method == Selection::Count {
            HistDtype::Float64
        } else if let Some(expr) = opts.expr_raw {
            HistDtype::for_expression(expr, band_dtype)
        } else {
            band_dtype
        });
    }
    let mut out = Map::with_capacity(out_nb);
    for bi in 0..out_nb {
        let key = if method == Selection::Count {
            "b1".to_string()
        } else {
            format!(
                "b{}",
                selected_bidx.get(bi).copied().unwrap_or((bi + 1) as u16)
            )
        };
        let desc = if method == Selection::Count {
            "count".to_string()
        } else {
            band_descs.get(bi).cloned().unwrap_or_else(|| key.clone())
        };
        out.insert(
            key,
            crate::zonal_native::empty_band_stats_json(&desc, geom_kind, &eff_opts),
        );
    }
    Value::Object(out)
}

/// Build empty per-band statistics for a mosaic polygon/mask that intersects no scenes,
/// matching the band keys, descriptions, histogram dtype, and geometry fields of an
/// intersecting feature on the same mosaic.
pub async fn compute_mosaic_empty_polygon_stats<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    mosaic: &crate::mosaic::catalog_ops::ResolvedMosaic,
    params: &crate::mosaic::catalog_ops::CatalogFilterParams,
    mask: &PolygonMask,
    opts: &MosaicStatsOpts<'_>,
    stats_opts: &StatsOptions,
    build_expr_bands: impl Fn(u16, SampleType) -> Result<RenderStyle, TilerError>,
) -> Result<(Value, Vec<String>), TilerError> {
    let geom_kind = (!mask.is_empty()).then(|| cogzilla_zonal::geom_kind_for_mask(mask));
    let method = opts.pixel_selection;
    let (_, grouped) = crate::mosaic::catalog_ops::query_scenes_wgs84(
        mosaic,
        mosaic.effective_bounds_wgs84(),
        params,
        None,
    )
    .await?;

    let mut probed: Option<(Vec<u16>, Vec<String>, SampleType)> = None;
    let mut tracker = SceneErrorTracker::default();
    for scene in grouped.iter().take(8) {
        let Some(cogs) =
            try_open_scene_cogs(&tiler.store, scene, opts.nodata, &mut tracker).await?
        else {
            continue;
        };
        let (data_bands, sample_type) = scene_data_bands_and_dtype(&cogs);
        let (selected_bidx, band_descs, _) =
            resolve_mosaic_stats_bands(&cogs, data_bands, sample_type, opts, &build_expr_bands)?;
        probed = Some((selected_bidx, band_descs, sample_type));
        break;
    }

    let (selected_bidx, band_descs, first_sample_type) = match probed {
        Some((b, d, st)) => (b, d, Some(st)),
        None => {
            if let Some(expr) = opts.orig_expr_raw.or(opts.expr_raw) {
                let parts: Vec<String> = expr
                    .split(';')
                    .map(str::trim)
                    .filter(|p| !p.is_empty())
                    .map(str::to_string)
                    .collect();
                let n = parts.len().max(1);
                let bidx = (1..=n as u16).collect();
                let descs = if parts.is_empty() {
                    vec!["b1".to_string()]
                } else {
                    parts
                };
                (bidx, descs, None)
            } else if !opts.bidx.is_empty() {
                let descs = opts.bidx.iter().map(|b| format!("b{b}")).collect();
                (opts.bidx.to_vec(), descs, None)
            } else if !opts.assets.is_empty() {
                let bidx = (1..=opts.assets.len() as u16).collect();
                (bidx, opts.assets.to_vec(), None)
            } else {
                (vec![1], vec!["b1".to_string()], None)
            }
        }
    };

    Ok((
        build_empty_mosaic_stats_json(
            &selected_bidx,
            &band_descs,
            first_sample_type,
            method,
            opts,
            stats_opts,
            geom_kind,
        ),
        Vec::new(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_catalog::{InMemoryCatalog, SceneEntry};
    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::ExprProgram;
    use cogzilla_tiff::geotiff::{
        GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f64_with_nodata_and_options,
    };
    use serde_json::json;

    use crate::mosaic::catalog_ops::{CatalogFilterParams, ResolvedMosaic};

    #[test]
    fn preflight_mosaic_scene_budget_rejects_oversized_first_f64_and_folds_1689() {
        // 4096x4096 x 3 bands x f64 First = 768 MiB + 16 MiB mask > 512 MiB cap.
        let err = preflight_mosaic_scene_working_budget(
            Selection::First,
            3,
            4096 * 4096,
            true,
            true,
            MAX_FIRST_F64_WORKING_BYTES,
            "width",
        )
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));

        // 2048x2048 x 3 band f64 First (192 MiB + 4 MiB mask) fits 512 MiB cap.
        preflight_mosaic_scene_working_budget(
            Selection::First,
            3,
            2048 * 2048,
            true,
            true,
            MAX_FIRST_F64_WORKING_BYTES,
            "width",
        )
        .expect("2048x2048x3 First f64 fits cap");

        // Mean working set (4 bands * 4096x4096 * f32 acc) exceeding 64 MiB cap is rejected before rendering.
        let err_mean = preflight_mosaic_scene_working_budget(
            Selection::Mean,
            4,
            4096 * 4096,
            false,
            false,
            MAX_MEDIAN_BUFFER_BYTES,
            "width",
        )
        .unwrap_err();
        assert!(matches!(err_mean, TilerError::BadRequest(_)));
    }

    fn make_f32_cog(
        planes: &[Vec<f32>],
        w: u32,
        h: u32,
        bbox: [f64; 4],
        nodata: Option<f32>,
    ) -> Vec<u8> {
        let n_px = (w * h) as usize;
        let mut values = Vec::with_capacity(planes.len() * n_px);
        for plane in planes {
            assert_eq!(plane.len(), n_px);
            for &v in plane {
                values.push(f64::from(v));
            }
        }
        write_geotiff_typed_f64_with_nodata_and_options(
            &values,
            planes.len(),
            SampleType::Float32,
            nodata.map(f64::from),
            GeoTiffGridSpec {
                width: w,
                height: h,
                bbox,
                epsg: 4326,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        )
        .to_vec()
    }

    fn make_f64_cog(
        planes: &[Vec<f64>],
        w: u32,
        h: u32,
        bbox: [f64; 4],
        nodata: Option<f64>,
    ) -> Vec<u8> {
        let n_px = (w * h) as usize;
        let mut values = Vec::with_capacity(planes.len() * n_px);
        for plane in planes {
            assert_eq!(plane.len(), n_px);
            values.extend_from_slice(plane);
        }
        write_geotiff_typed_f64_with_nodata_and_options(
            &values,
            planes.len(),
            SampleType::Float64,
            nodata,
            GeoTiffGridSpec {
                width: w,
                height: h,
                bbox,
                epsg: 4326,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        )
        .to_vec()
    }

    fn make_u8_cog(
        planes: &[Vec<u8>],
        w: u32,
        h: u32,
        bbox: [f64; 4],
        nodata: Option<u8>,
    ) -> Vec<u8> {
        let n_px = (w * h) as usize;
        let mut values = Vec::with_capacity(planes.len() * n_px);
        for plane in planes {
            assert_eq!(plane.len(), n_px);
            for &v in plane {
                if nodata == Some(v) {
                    values.push(f64::NAN);
                } else {
                    values.push(f64::from(v));
                }
            }
        }
        write_geotiff_typed_f64_with_nodata_and_options(
            &values,
            planes.len(),
            SampleType::Uint8,
            nodata.map(f64::from),
            GeoTiffGridSpec {
                width: w,
                height: h,
                bbox,
                epsg: 4326,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        )
        .to_vec()
    }

    fn default_bbox_opts(selection: Selection) -> MosaicBboxCompositeOpts<'static> {
        MosaicBboxCompositeOpts {
            pixel_selection: selection,
            nodata: None,
            unscale: false,
            return_mask: true,
            bidx_empty: true,
            has_expr: false,
            has_algorithm: false,
            has_custom_colormap: false,
            colormap: ColormapName::Grayscale,
            color_formula: None,
            quality_expr: None,
        }
    }

    fn default_stats_opts(selection: Selection) -> MosaicStatsOpts<'static> {
        MosaicStatsOpts {
            pixel_selection: selection,
            nodata: None,
            unscale: false,
            resample: ResampleMode::Nearest,
            max_size: 256,
            width: None,
            height: None,
            bidx: &[],
            assets: &[],
            expr_raw: None,
            orig_expr_raw: None,
            quality_expr: None,
        }
    }

    fn simple_paint_fn(
        sel: Selected,
        total_px: usize,
        _bands: &RenderStyle,
        _lut: Option<&CustomColormap>,
    ) -> Result<Vec<u8>, TilerError> {
        let mut rgba = vec![0u8; total_px * 4];
        for i in 0..total_px {
            let v = sel.values[i];
            if v.is_finite() {
                let c = v.round().clamp(0.0, 255.0) as u8;
                rgba[i * 4] = c;
                rgba[i * 4 + 1] = c;
                rgba[i * 4 + 2] = c;
                rgba[i * 4 + 3] = 255;
            }
        }
        Ok(rgba)
    }

    fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn decode_f64_le(bytes: &[u8]) -> Vec<f64> {
        assert_eq!(bytes.len() % 8, 0);
        bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect()
    }

    fn rect_polygon_mask(bbox: [f64; 4]) -> PolygonMask {
        let [minx, miny, maxx, maxy] = bbox;
        let gj = json!({
            "type": "Polygon",
            "coordinates": [[
                [minx, miny],
                [maxx, miny],
                [maxx, maxy],
                [minx, maxy],
                [minx, miny]
            ]]
        });
        let (pm, _) = PolygonMask::from_geojson(&gj).expect("valid polygon");
        pm
    }

    fn single_band_style() -> RenderStyle {
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        }
    }

    #[tokio::test]
    async fn bbox_composite_empty_scenes_and_all_unreadable_return_errors() {
        let tiler = TilerContext::new(MemoryByteStore::new(), 4 * 1024 * 1024);
        let opts = default_bbox_opts(Selection::First);

        let err = render_mosaic_scenes_bbox_composite(
            &tiler,
            &[],
            [0.0, 0.0, 1.0, 1.0],
            &CrsModel::Geographic,
            4,
            4,
            None,
            &opts,
            OutputFormat::RawF32,
            "application/octet-stream",
            |_, _| Ok(single_band_style()),
            |_, _, _| OutputFormat::RawF32,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            simple_paint_fn,
            |b, _, _| b,
        )
        .await
        .expect_err("empty scenes must return NotFound");
        assert!(matches!(err, TilerError::NotFound(_)), "got {err:?}");

        let missing = vec![vec!["mem://composite_ops_missing_scene.tif".to_string()]];
        let err = render_mosaic_scenes_bbox_composite(
            &tiler,
            &missing,
            [0.0, 0.0, 1.0, 1.0],
            &CrsModel::Geographic,
            4,
            4,
            None,
            &opts,
            OutputFormat::RawF32,
            "application/octet-stream",
            |_, _| Ok(single_band_style()),
            |_, _, _| OutputFormat::RawF32,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            simple_paint_fn,
            |b, _, _| b,
        )
        .await
        .expect_err("unreadable scenes must return error");
        assert!(
            matches!(err, TilerError::BadGateway(_)),
            "expected BadGateway for missing asset, got: {err:?}"
        );

        // Opened scene rendering OutOfBounds succeeds cleanly across all 4 composite arms.
        let store_oob = MemoryByteStore::new();
        let oob_uri = "mem://composite_ops_oob_scene.tif";
        store_oob.insert(oob_uri, make_f32_cog(&[vec![5.0; 16]], 4, 4, [0.0, 0.0, 2.0, 2.0], None));
        let tiler_oob = TilerContext::new(store_oob, 4 * 1024 * 1024);
        let oob_scenes = vec![vec![oob_uri.to_string()], vec![oob_uri.to_string()]];
        for (sel, fmt) in [
            (Selection::First, OutputFormat::RawF64),
            (Selection::Mean, OutputFormat::RawF64),
            (Selection::Mean, OutputFormat::RawF32),
            (Selection::First, OutputFormat::RawRgba),
        ] {
            let (out, used, failed) = render_mosaic_scenes_bbox_composite(
                &tiler_oob, &oob_scenes, [50.0, 50.0, 52.0, 52.0], &CrsModel::Geographic,
                2, 2, None, &default_bbox_opts(sel), fmt, "application/octet-stream",
                |_, _| Ok(single_band_style()), |_, _, _| fmt, |_, _| {}, |_, _| Ok(None),
                |_| ResampleMode::Nearest, simple_paint_fn, |b, _, _| b,
            )
            .await
            .unwrap();
            assert!(!out.is_empty() && used.is_empty() && failed.is_empty());

            // A fetch failure is not hidden by another scene missing the bbox.
            let with_missing = vec![vec![oob_uri.to_string()], vec!["mem://gone.tif".to_string()]];
            let err = render_mosaic_scenes_bbox_composite(
                &tiler_oob, &with_missing, [50.0, 50.0, 52.0, 52.0], &CrsModel::Geographic,
                2, 2, None, &default_bbox_opts(sel), fmt, "application/octet-stream",
                |_, _| Ok(single_band_style()), |_, _, _| fmt, |_, _| {}, |_, _| Ok(None),
                |_| ResampleMode::Nearest, simple_paint_fn, |b, _, _| b,
            )
            .await
            .unwrap_err();
            assert!(matches!(err, TilerError::BadGateway(_)), "{err:?}");
        }
    }

    #[tokio::test]
    async fn bbox_composite_rejects_multiband_and_exprmulti_for_visual_output() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 2.0, 2.0];
        let uri = "mem://composite_ops_visual_guard.tif";
        store.insert(
            uri,
            make_f32_cog(
                &[vec![1.0; 16], vec![2.0; 16], vec![3.0; 16], vec![4.0; 16]],
                4,
                4,
                bbox,
                None,
            ),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes = vec![vec![uri.to_string()]];
        let opts = default_bbox_opts(Selection::First);

        // MultiBand with 4 bands on visual RawRgba + Selection::First -> BadRequest.
        let err = render_mosaic_scenes_bbox_composite(
            &tiler,
            &scenes,
            bbox,
            &CrsModel::Geographic,
            4,
            4,
            None,
            &opts,
            OutputFormat::RawRgba,
            "application/octet-stream",
            |_, _| {
                Ok(RenderStyle::MultiBand {
                    bands_1based: vec![1, 2, 3, 4],
                })
            },
            |_, _, _| OutputFormat::RawRgba,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            simple_paint_fn,
            |b, _, _| b,
        )
        .await
        .expect_err("MultiBand on visual output should be rejected");
        match err {
            TilerError::BadRequest(msg) => assert!(msg.contains("multi-band bidx"), "{msg}"),
            other => panic!("expected BadRequest, got {other:?}"),
        }

        // ExprMulti with 2 expressions on visual RawRgba + Selection::First -> BadRequest.
        let err = render_mosaic_scenes_bbox_composite(
            &tiler,
            &scenes,
            bbox,
            &CrsModel::Geographic,
            4,
            4,
            None,
            &opts,
            OutputFormat::RawRgba,
            "application/octet-stream",
            |_, _| {
                Ok(RenderStyle::ExprMulti {
                    progs: vec![
                        ExprProgram::compile("b1").unwrap(),
                        ExprProgram::compile("b2").unwrap(),
                    ],
                })
            },
            |_, _, _| OutputFormat::RawRgba,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            simple_paint_fn,
            |b, _, _| b,
        )
        .await
        .expect_err("ExprMulti on visual output should be rejected");
        match err {
            TilerError::BadRequest(msg) => {
                assert!(msg.contains("unsupported expression count 2"), "{msg}");
            }
            other => panic!("expected BadRequest, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn bbox_composite_single_scene_first_fast_path_and_wrap_output() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 2.0, 2.0];
        let uri = "mem://composite_ops_single_fast.tif";
        // Spatially varying 4x4 grid (distinct per (row, col)) so any flip or mirror fails.
        let plane: Vec<f32> = (0..4)
            .flat_map(|y| (0..4).map(move |x| (y * 10 + x) as f32 + 0.5))
            .collect();
        store.insert(uri, make_f32_cog(&[plane], 4, 4, bbox, None));
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes = vec![vec![uri.to_string()]];
        let opts = default_bbox_opts(Selection::First);

        let wrapped_flag = std::sync::atomic::AtomicBool::new(false);
        let (bytes, used, failed) = render_mosaic_scenes_bbox_composite(
            &tiler,
            &scenes,
            bbox,
            &CrsModel::Geographic,
            4,
            4,
            None,
            &opts,
            OutputFormat::RawF32,
            "application/octet-stream",
            |_, _| Ok(single_band_style()),
            |_, _, _| OutputFormat::RawF32,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            simple_paint_fn,
            |b, f, is_raw| {
                assert_eq!(f, OutputFormat::RawF32);
                assert!(is_raw);
                wrapped_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                b
            },
        )
        .await
        .expect("single-scene fast path should succeed");

        assert!(wrapped_flag.load(std::sync::atomic::Ordering::SeqCst));
        assert_eq!(used, vec![uri.to_string()]);
        assert!(failed.is_empty());
        let vals = decode_f32_le(&bytes);
        assert_eq!(vals.len(), 16);
        for y in 0..4 {
            for x in 0..4 {
                let expected = (y * 10 + x) as f32 + 0.5;
                assert!(
                    (vals[y * 4 + x] - expected).abs() < 1e-5,
                    "pixel ({x},{y}): got {}, expected {expected}",
                    vals[y * 4 + x]
                );
            }
        }
    }

    #[tokio::test]
    async fn bbox_composite_multi_scene_rgba_first_fills_holes_skips_failed_and_early_exits() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 2.0, 2.0];
        // Spatially varying 4x2 grids: distinct values per (row, col) so vertical flip or horizontal mirror fails.
        // Scene 1: left 2 cols valid (row 0: 10, 11; row 1: 20, 21), right 2 cols nodata (0).
        let s1_plane = vec![10u8, 11, 0, 0, 20, 21, 0, 0];
        // Scene 2: all valid (row 0: 50, 51, 102, 103; row 1: 60, 61, 112, 113) -> only right cols fill holes.
        let s2_plane = vec![50u8, 51, 102, 103, 60, 61, 112, 113];
        // Scene 3: all valid (250) -> should never be reached due to early exit.
        let s3_plane = vec![250u8; 8];

        let u_missing = "mem://composite_ops_rgba_missing.tif";
        let u1 = "mem://composite_ops_rgba_s1.tif";
        let u2 = "mem://composite_ops_rgba_s2.tif";
        let u3 = "mem://composite_ops_rgba_s3.tif";
        store.insert(u1, make_u8_cog(&[s1_plane], 4, 2, bbox, Some(0)));
        store.insert(u2, make_u8_cog(&[s2_plane], 4, 2, bbox, Some(0)));
        store.insert(u3, make_u8_cog(&[s3_plane], 4, 2, bbox, Some(0)));

        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes = vec![
            vec![u_missing.to_string()],
            vec![u1.to_string()],
            vec![u2.to_string()],
            vec![u3.to_string()],
        ];
        let opts = default_bbox_opts(Selection::First);

        let (rgba, used, failed) = render_mosaic_scenes_bbox_composite(
            &tiler,
            &scenes,
            bbox,
            &CrsModel::Geographic,
            4,
            2,
            None,
            &opts,
            OutputFormat::RawRgba,
            "application/octet-stream",
            |_, _| Ok(single_band_style()),
            |_, _, _| OutputFormat::RawRgba,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            simple_paint_fn,
            |b, _, _| b,
        )
        .await
        .expect("multi-scene RGBA first should succeed");

        assert_eq!(failed, vec![u_missing.to_string()]);
        assert_eq!(used, vec![u1.to_string(), u2.to_string()]);
        assert_eq!(rgba.len(), 4 * 2 * 4);
        let expected_grid: [[u8; 4]; 2] = [[10, 11, 102, 103], [20, 21, 112, 113]];
        for (y, row) in expected_grid.iter().enumerate() {
            for (x, &expected) in row.iter().enumerate() {
                let idx = (y * 4 + x) * 4;
                assert_eq!(rgba[idx], expected, "pixel ({x},{y}) R mismatch");
                assert_eq!(rgba[idx + 3], 255, "pixel ({x},{y}) A mismatch");
            }
        }
    }

    #[tokio::test]
    async fn bbox_composite_multi_scene_f64_first_and_npy_f64() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 2.0, 2.0];
        let base = 1_000_000_000.0_f64;
        // Spatially varying 4x2 grids with exact dyadic fractions above 1e9 (lost in f32):
        // Scene 1: left half valid, right half NaN.
        let p1 = vec![
            base + 0.125,
            base + 0.25,
            f64::NAN,
            f64::NAN,
            base + 10.125,
            base + 10.25,
            f64::NAN,
            f64::NAN,
        ];
        // Scene 2: all valid with distinct per-(row, col) values; fills right half only.
        let p2 = vec![
            base + 100.5,
            base + 100.625,
            base + 0.75,
            base + 0.875,
            base + 110.5,
            base + 110.625,
            base + 10.75,
            base + 10.875,
        ];
        let u1 = "mem://composite_ops_f64_first_1.tif";
        let u2 = "mem://composite_ops_f64_first_2.tif";
        store.insert(u1, make_f64_cog(&[p1], 4, 2, bbox, Some(-9999.0)));
        store.insert(u2, make_f64_cog(&[p2], 4, 2, bbox, Some(-9999.0)));
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes = vec![vec![u1.to_string()], vec![u2.to_string()]];
        let opts = default_bbox_opts(Selection::First);

        // RawF64 preserves exact f64 precision and per-(row, col) orientation.
        let (raw, used, failed) = render_mosaic_scenes_bbox_composite(
            &tiler,
            &scenes,
            bbox,
            &CrsModel::Geographic,
            4,
            2,
            None,
            &opts,
            OutputFormat::RawF64,
            "application/octet-stream",
            |_, _| Ok(single_band_style()),
            |_, _, _| OutputFormat::RawF64,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            simple_paint_fn,
            |b, _, _| b,
        )
        .await
        .expect("RawF64 first should succeed");
        assert_eq!(used, vec![u1.to_string(), u2.to_string()]);
        assert!(failed.is_empty());
        let vals = decode_f64_le(&raw);
        assert_eq!(vals.len(), 8);
        let expected_grid: [[f64; 4]; 2] = [
            [base + 0.125, base + 0.25, base + 0.75, base + 0.875],
            [base + 10.125, base + 10.25, base + 10.75, base + 10.875],
        ];
        for (y, row) in expected_grid.iter().enumerate() {
            for (x, &expected) in row.iter().enumerate() {
                assert_eq!(vals[y * 4 + x], expected, "pixel ({x},{y})");
            }
        }

        // NpyF64 encodes a valid NumPy header with float64 dtype.
        let (npy, _, _) = render_mosaic_scenes_bbox_composite(
            &tiler,
            &scenes,
            bbox,
            &CrsModel::Geographic,
            4,
            2,
            None,
            &opts,
            OutputFormat::NpyF64,
            "application/x-npy",
            |_, _| Ok(single_band_style()),
            |_, _, _| OutputFormat::NpyF64,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            simple_paint_fn,
            |b, _, _| b,
        )
        .await
        .expect("NpyF64 first should succeed");
        assert!(npy.starts_with(b"\x93NUMPY"));
        let header = String::from_utf8_lossy(&npy[..npy.len().min(128)]);
        assert!(header.contains("<f8"), "expected <f8 in header: {header}");
    }

    #[tokio::test]
    async fn bbox_composite_multi_scene_f64_mean_and_count_with_poly_mask() {
        let store = MemoryByteStore::new();
        let full_bbox = [0.0, 0.0, 2.0, 2.0];
        let right_bbox = [1.0, 0.0, 2.0, 2.0];
        let u1 = "mem://composite_ops_f64_fold_1.tif";
        let u2 = "mem://composite_ops_f64_fold_2.tif";
        // Spatially varying grids (distinct per (row, col)) so any flip or mirror fails.
        let s1_plane: Vec<f64> = (0..4)
            .flat_map(|y| (0..4).map(move |x| (y * 10 + x) as f64))
            .collect();
        let s2_plane: Vec<f64> = (0..4)
            .flat_map(|y| (0..2).map(move |rx| (100 + y * 20 + rx * 2) as f64))
            .collect();
        store.insert(u1, make_f64_cog(&[s1_plane], 4, 4, full_bbox, None));
        store.insert(u2, make_f64_cog(&[s2_plane], 2, 4, right_bbox, None));
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes = vec![vec![u1.to_string()], vec![u2.to_string()]];

        // Mean in RawF64: left half = s1(y, x), right half = (s1(y, x) + s2(y, x - 2)) / 2
        let mean_opts = default_bbox_opts(Selection::Mean);
        let (raw_mean, _, _) = render_mosaic_scenes_bbox_composite(
            &tiler,
            &scenes,
            full_bbox,
            &CrsModel::Geographic,
            4,
            4,
            None,
            &mean_opts,
            OutputFormat::RawF64,
            "application/octet-stream",
            |_, _| Ok(single_band_style()),
            |_, _, _| OutputFormat::RawF64,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            simple_paint_fn,
            |b, _, _| b,
        )
        .await
        .expect("RawF64 mean should succeed");
        let vals = decode_f64_le(&raw_mean);
        assert_eq!(vals.len(), 16);
        for y in 0..4 {
            for x in 0..4 {
                let s1 = (y * 10 + x) as f64;
                let expected = if x < 2 {
                    s1
                } else {
                    let s2 = (100 + y * 20 + (x - 2) * 2) as f64;
                    (s1 + s2) / 2.0
                };
                assert!(
                    (vals[y * 4 + x] - expected).abs() < 1e-9,
                    "({x},{y}): got {}, expected {expected}",
                    vals[y * 4 + x]
                );
            }
        }

        // Count in RawF64 with poly_mask covering only the bottom half [0, 0, 2, 1].
        let bottom_mask = rect_polygon_mask([0.0, 0.0, 2.0, 1.0]);
        let count_opts = default_bbox_opts(Selection::Count);
        let (raw_count, _, _) = render_mosaic_scenes_bbox_composite(
            &tiler,
            &scenes,
            full_bbox,
            &CrsModel::Geographic,
            4,
            4,
            Some(&bottom_mask),
            &count_opts,
            OutputFormat::RawF64,
            "application/octet-stream",
            |_, _| Ok(single_band_style()),
            |_, _, _| OutputFormat::RawF64,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            simple_paint_fn,
            |b, _, _| b,
        )
        .await
        .expect("RawF64 count with poly_mask should succeed");
        let counts = decode_f64_le(&raw_count);
        assert_eq!(counts.len(), 16);
        // Rows 0..2 (y in [1.0, 2.0]) are strictly outside [0, 0, 2, 1] -> NaN.
        for y in 0..2 {
            for x in 0..4 {
                assert!(counts[y * 4 + x].is_nan(), "row {y} col {x} should be NaN");
            }
        }
        // Rows 2..4 (y in [0.0, 1.0]) are inside -> left=1.0, right=2.0.
        for y in 2..4 {
            for x in 0..4 {
                let expected = if x < 2 { 1.0 } else { 2.0 };
                assert_eq!(counts[y * 4 + x], expected, "row {y} col {x}");
            }
        }

        // Count in NpyF64 uses Uint8 dtype when scenes.len() <= 255.
        let (npy_count, _, _) = render_mosaic_scenes_bbox_composite(
            &tiler,
            &scenes,
            full_bbox,
            &CrsModel::Geographic,
            4,
            4,
            Some(&bottom_mask),
            &count_opts,
            OutputFormat::NpyF64,
            "application/x-npy",
            |_, _| Ok(single_band_style()),
            |_, _, _| OutputFormat::NpyF64,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            simple_paint_fn,
            |b, _, _| b,
        )
        .await
        .expect("NpyF64 count should succeed");
        assert!(npy_count.starts_with(b"\x93NUMPY"));
        let header = String::from_utf8_lossy(&npy_count[..npy_count.len().min(128)]);
        assert!(header.contains("|u1"), "expected |u1 in header: {header}");
    }

    #[tokio::test]
    async fn bbox_composite_f32_fold_mean_count_poly_mask_npy_and_visual_paint() {
        let store = MemoryByteStore::new();
        let full_bbox = [0.0, 0.0, 2.0, 2.0];
        let right_bbox = [1.0, 0.0, 2.0, 2.0];
        let u1 = "mem://composite_ops_f32_fold_1.tif";
        let u2 = "mem://composite_ops_f32_fold_2.tif";
        // Spatially varying even integers (distinct per (row, col)) so means are exact integers for RGBA too.
        let s1_plane: Vec<f32> = (0..4)
            .flat_map(|y| (0..4).map(move |x| (10 + y * 20 + x * 2) as f32))
            .collect();
        let s2_plane: Vec<f32> = (0..4)
            .flat_map(|y| (0..2).map(move |rx| (110 + y * 30 + rx * 4) as f32))
            .collect();
        store.insert(u1, make_f32_cog(&[s1_plane], 4, 4, full_bbox, None));
        store.insert(u2, make_f32_cog(&[s2_plane], 2, 4, right_bbox, None));
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes = vec![vec![u1.to_string()], vec![u2.to_string()]];

        // Mean in RawF32
        let mean_opts = default_bbox_opts(Selection::Mean);
        let (raw_mean, _, _) = render_mosaic_scenes_bbox_composite(
            &tiler,
            &scenes,
            full_bbox,
            &CrsModel::Geographic,
            4,
            4,
            None,
            &mean_opts,
            OutputFormat::RawF32,
            "application/octet-stream",
            |_, _| Ok(single_band_style()),
            |_, _, _| OutputFormat::RawF32,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            simple_paint_fn,
            |b, _, _| b,
        )
        .await
        .expect("RawF32 mean should succeed");
        let vals = decode_f32_le(&raw_mean);
        for y in 0..4 {
            for x in 0..4 {
                let s1 = (10 + y * 20 + x * 2) as f32;
                let expected = if x < 2 {
                    s1
                } else {
                    let s2 = (110 + y * 30 + (x - 2) * 4) as f32;
                    (s1 + s2) / 2.0
                };
                assert!(
                    (vals[y * 4 + x] - expected).abs() < 1e-4,
                    "({x},{y}): got {}, expected {expected}",
                    vals[y * 4 + x]
                );
            }
        }

        // Mean in Npy
        let (npy_mean, _, _) = render_mosaic_scenes_bbox_composite(
            &tiler,
            &scenes,
            full_bbox,
            &CrsModel::Geographic,
            4,
            4,
            None,
            &mean_opts,
            OutputFormat::Npy,
            "application/x-npy",
            |_, _| Ok(single_band_style()),
            |_, _, _| OutputFormat::Npy,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            simple_paint_fn,
            |b, _, _| b,
        )
        .await
        .expect("Npy mean should succeed");
        assert!(npy_mean.starts_with(b"\x93NUMPY"));

        // Count in RawF32 with poly_mask
        let bottom_mask = rect_polygon_mask([0.0, 0.0, 2.0, 1.0]);
        let count_opts = default_bbox_opts(Selection::Count);
        let (raw_count, _, _) = render_mosaic_scenes_bbox_composite(
            &tiler,
            &scenes,
            full_bbox,
            &CrsModel::Geographic,
            4,
            4,
            Some(&bottom_mask),
            &count_opts,
            OutputFormat::RawF32,
            "application/octet-stream",
            |_, _| Ok(single_band_style()),
            |_, _, _| OutputFormat::RawF32,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            simple_paint_fn,
            |b, _, _| b,
        )
        .await
        .expect("RawF32 count with poly_mask should succeed");
        let counts = decode_f32_le(&raw_count);
        for y in 0..2 {
            for x in 0..4 {
                assert!(counts[y * 4 + x].is_nan(), "row {y} col {x} should be NaN");
            }
        }
        for y in 2..4 {
            for x in 0..4 {
                let expected = if x < 2 { 1.0 } else { 2.0 };
                assert_eq!(counts[y * 4 + x], expected, "row {y} col {x}");
            }
        }

        // Mean in visual RawRgba goes through paint_fn + encode_mosaic_rgba_output
        let (rgba, _, _) = render_mosaic_scenes_bbox_composite(
            &tiler,
            &scenes,
            full_bbox,
            &CrsModel::Geographic,
            4,
            4,
            None,
            &mean_opts,
            OutputFormat::RawRgba,
            "application/octet-stream",
            |_, _| Ok(single_band_style()),
            |_, _, _| OutputFormat::RawRgba,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            simple_paint_fn,
            |b, _, _| b,
        )
        .await
        .expect("RawRgba mean should succeed");
        assert_eq!(rgba.len(), 16 * 4);
        for y in 0..4 {
            for x in 0..4 {
                let idx = (y * 4 + x) * 4;
                let s1 = 10 + y * 20 + x * 2;
                let expected = if x < 2 {
                    s1 as u8
                } else {
                    let s2 = 110 + y * 30 + (x - 2) * 4;
                    ((s1 + s2) / 2) as u8
                };
                assert_eq!(rgba[idx], expected, "pixel ({x},{y}) R mismatch");
                assert_eq!(rgba[idx + 3], 255, "pixel ({x},{y}) A mismatch");
            }
        }
    }

    #[tokio::test]
    async fn bbox_composite_by_last_band_auto_promotes_and_selects_highest() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 2.0, 2.0];
        // 4x2, 2 bands: band 1 = spatially varying data, band 2 = asymmetric quality score
        let s1_data = vec![10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0];
        let s1_qual = vec![0.3, 0.9, 0.3, 0.9, 0.9, 0.9, 0.2, 0.1];
        let s2_data = vec![100.0, 101.0, 102.0, 103.0, 110.0, 111.0, 112.0, 113.0];
        let s2_qual = vec![0.8, 0.2, 0.8, 0.2, 0.2, 0.1, 0.8, 0.7];
        let u1 = "mem://composite_ops_highest_1.tif";
        let u2 = "mem://composite_ops_highest_2.tif";
        store.insert(u1, make_f32_cog(&[s1_data, s1_qual], 4, 2, bbox, None));
        store.insert(u2, make_f32_cog(&[s2_data, s2_qual], 4, 2, bbox, None));
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes = vec![vec![u1.to_string()], vec![u2.to_string()]];

        // bidx_empty=true + SingleBand -> auto-promoted to MultiBand([1, 2]) for Selection::LastBandHigh
        let opts = default_bbox_opts(Selection::LastBandHigh);
        let (raw, _, _) = render_mosaic_scenes_bbox_composite(
            &tiler,
            &scenes,
            bbox,
            &CrsModel::Geographic,
            4,
            2,
            None,
            &opts,
            OutputFormat::RawF32,
            "application/octet-stream",
            |_, _| Ok(single_band_style()),
            |_, _, _| OutputFormat::RawF32,
            |_, _| {},
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            simple_paint_fn,
            |b, _, _| b,
        )
        .await
        .expect("Selection::LastBandHigh should succeed");

        let vals = decode_f32_le(&raw);
        assert_eq!(vals.len(), 8, "quality band must be dropped from output");
        let expected_grid: [[f32; 4]; 2] = [
            [100.0, 11.0, 102.0, 13.0],
            [20.0, 21.0, 112.0, 113.0],
        ];
        for (y, row) in expected_grid.iter().enumerate() {
            for (x, &expected) in row.iter().enumerate() {
                assert!(
                    (vals[y * 4 + x] - expected).abs() < 1e-4,
                    "({x},{y}): got {}, expected {expected}",
                    vals[y * 4 + x]
                );
            }
        }
    }

    #[tokio::test]
    async fn resolve_mosaic_stats_bands_expr_bidx_bounds_and_descriptions() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 1.0, 1.0];
        let u1 = "mem://composite_ops_resolve_bands_1.tif";
        let u2 = "mem://composite_ops_resolve_bands_2.tif";
        store.insert(
            u1,
            make_f32_cog(&[vec![1.0; 4], vec![2.0; 4], vec![3.0; 4]], 2, 2, bbox, None),
        );
        store.insert(u2, make_f32_cog(&[vec![4.0; 4]], 2, 2, bbox, None));
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let c1 = tiler.open_cog(u1).await.unwrap();
        let c2 = tiler.open_cog(u2).await.unwrap();

        let no_expr = |_, _| -> Result<RenderStyle, TilerError> { unreachable!() };

        // Empty bidx -> all 3 bands
        let opts_all = default_stats_opts(Selection::First);
        let (bidx, descs, tmpl) = resolve_mosaic_stats_bands(
            std::slice::from_ref(&c1),
            3,
            SampleType::Float32,
            &opts_all,
            &no_expr,
        )
        .unwrap();
        assert_eq!(bidx, vec![1, 2, 3]);
        assert_eq!(descs, vec!["b1", "b2", "b3"]);
        assert!(tmpl.is_none());

        // Explicit bidx subset
        let mut opts_sub = default_stats_opts(Selection::First);
        opts_sub.bidx = &[3, 1];
        let (bidx, descs, _) = resolve_mosaic_stats_bands(
            std::slice::from_ref(&c1),
            3,
            SampleType::Float32,
            &opts_sub,
            &no_expr,
        )
        .unwrap();
        assert_eq!(bidx, vec![3, 1]);
        assert_eq!(descs, vec!["b3", "b1"]);

        // Out-of-range bidx (0 and > data_bands)
        let mut opts_zero = default_stats_opts(Selection::First);
        opts_zero.bidx = &[0];
        assert!(matches!(
            resolve_mosaic_stats_bands(
                std::slice::from_ref(&c1),
                3,
                SampleType::Float32,
                &opts_zero,
                &no_expr
            ),
            Err(TilerError::BadRequest(_))
        ));
        let mut opts_high = default_stats_opts(Selection::First);
        opts_high.bidx = &[4];
        assert!(matches!(
            resolve_mosaic_stats_bands(
                std::slice::from_ref(&c1),
                3,
                SampleType::Float32,
                &opts_high,
                &no_expr
            ),
            Err(TilerError::BadRequest(_))
        ));

        // Multi-COG uses opts.assets for band descriptions with b{b} fallback
        let assets = vec!["red".to_string()];
        let mut opts_multi = default_stats_opts(Selection::First);
        opts_multi.assets = &assets;
        let (bidx, descs, _) = resolve_mosaic_stats_bands(
            &[c1.clone(), c2.clone()],
            2,
            SampleType::Float32,
            &opts_multi,
            &no_expr,
        )
        .unwrap();
        assert_eq!(bidx, vec![1, 2]);
        assert_eq!(descs, vec!["red", "b2"]);

        // Expression path splits orig_expr_raw on `;`, trims, skips empty, falls back to b{i+1}
        let mut opts_expr = default_stats_opts(Selection::First);
        opts_expr.expr_raw = Some("b1+b2;b2-b1;b3");
        opts_expr.orig_expr_raw = Some(" sum ; ; diff ");
        let (bidx, descs, tmpl) = resolve_mosaic_stats_bands(
            &[c1],
            3,
            SampleType::Float32,
            &opts_expr,
            &|_, _| {
                Ok(RenderStyle::ExprMulti {
                    progs: vec![
                        ExprProgram::compile("b1+b2").unwrap(),
                        ExprProgram::compile("b2-b1").unwrap(),
                        ExprProgram::compile("b3").unwrap(),
                    ],
                })
            },
        )
        .unwrap();
        assert_eq!(bidx, vec![1, 2, 3]);
        assert_eq!(descs, vec!["sum", "diff", "b3"]);
        assert!(tmpl.is_some());
    }

    #[test]
    fn build_empty_mosaic_stats_json_count_by_last_band_and_standard() {
        let stats_opts = StatsOptions::default();

        // Selection::Count -> single "b1" key with description "count"
        let opts_count = default_stats_opts(Selection::Count);
        let j_count = build_empty_mosaic_stats_json(
            &[1, 2, 3],
            &["r".into(), "g".into(), "b".into()],
            Some(SampleType::Uint8),
            Selection::Count,
            &opts_count,
            &stats_opts,
            None,
        );
        let obj = j_count.as_object().unwrap();
        assert_eq!(obj.len(), 1);
        assert_eq!(obj["b1"]["description"], "count");
        assert_eq!(obj["b1"]["count"], 0.0);

        // Selection::LastBandHigh (by_last_band) drops the last quality band
        let opts_hi = default_stats_opts(Selection::LastBandHigh);
        let j_hi = build_empty_mosaic_stats_json(
            &[1, 2, 3],
            &["r".into(), "g".into(), "qa".into()],
            Some(SampleType::Float32),
            Selection::LastBandHigh,
            &opts_hi,
            &stats_opts,
            None,
        );
        let obj = j_hi.as_object().unwrap();
        assert_eq!(obj.len(), 2);
        assert_eq!(obj["b1"]["description"], "r");
        assert_eq!(obj["b2"]["description"], "g");
        assert!(!obj.contains_key("b3"));

        // Standard selection keeps all bands and respects expr_raw + geom_kind
        let mut opts_mean = default_stats_opts(Selection::Mean);
        opts_mean.expr_raw = Some("b1+b2");
        let mask = rect_polygon_mask([0.0, 0.0, 1.0, 1.0]);
        let gk = Some(cogzilla_zonal::geom_kind_for_mask(&mask));
        let j_mean = build_empty_mosaic_stats_json(
            &[1, 2],
            &["red".into(), "nir".into()],
            Some(SampleType::Uint16),
            Selection::Mean,
            &opts_mean,
            &stats_opts,
            gk,
        );
        let obj = j_mean.as_object().unwrap();
        assert_eq!(obj.len(), 2);
        assert_eq!(obj["b1"]["description"], "red");
        assert_eq!(obj["b2"]["description"], "nir");
        assert_eq!(obj["b1"]["count"], 0.0);
    }

    #[tokio::test]
    async fn compute_stats_with_fold_empty_and_multiscene_first_mean_max_count() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 2.0, 2.0];
        let u1 = "mem://composite_ops_stats_s1.tif";
        let u2 = "mem://composite_ops_stats_s2.tif";
        store.insert(u1, make_f32_cog(&[vec![10.0; 16]], 4, 4, bbox, None));
        store.insert(u2, make_f32_cog(&[vec![30.0; 16]], 4, 4, bbox, None));
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes = vec![vec![u1.to_string()], vec![u2.to_string()]];
        let stats_opts = StatsOptions::default();

        // Empty scenes -> NotFound
        let err = compute_mosaic_scenes_statistics_with_fold(
            &tiler,
            &[],
            bbox,
            None,
            &default_stats_opts(Selection::First),
            &stats_opts,
            |_, _| unreachable!(),
            |_, _, _| (4, 4),
        )
        .await
        .expect_err("empty scenes must fail");
        assert!(matches!(err, TilerError::NotFound(_)));

        // Selection::First early-exits after scene 1 fills all pixels
        let (v_first, used_first, _) = compute_mosaic_scenes_statistics_with_fold(
            &tiler,
            &scenes,
            bbox,
            None,
            &default_stats_opts(Selection::First),
            &stats_opts,
            |_, _| unreachable!(),
            |_, _, _| (4, 4),
        )
        .await
        .unwrap();
        assert_eq!(used_first, vec![u1.to_string()]);
        assert_eq!(v_first["b1"]["mean"], 10.0);

        // Selection::Mean averages 10 and 30 -> 20
        let (v_mean, used_mean, _) = compute_mosaic_scenes_statistics_with_fold(
            &tiler,
            &scenes,
            bbox,
            None,
            &default_stats_opts(Selection::Mean),
            &stats_opts,
            |_, _| unreachable!(),
            |_, _, _| (4, 4),
        )
        .await
        .unwrap();
        assert_eq!(used_mean, vec![u1.to_string(), u2.to_string()]);
        assert_eq!(v_mean["b1"]["mean"], 20.0);
        assert_eq!(v_mean["b1"]["min"], 20.0);
        assert_eq!(v_mean["b1"]["max"], 20.0);

        // Selection::Highest picks 30
        let (v_max, _, _) = compute_mosaic_scenes_statistics_with_fold(
            &tiler,
            &scenes,
            bbox,
            None,
            &default_stats_opts(Selection::Highest),
            &stats_opts,
            |_, _| unreachable!(),
            |_, _, _| (4, 4),
        )
        .await
        .unwrap();
        assert_eq!(v_max["b1"]["max"], 30.0);
        assert_eq!(v_max["b1"]["min"], 30.0);

        // Selection::Count reports 2.0 per pixel with description "count"
        let (v_count, _, _) = compute_mosaic_scenes_statistics_with_fold(
            &tiler,
            &scenes,
            bbox,
            None,
            &default_stats_opts(Selection::Count),
            &stats_opts,
            |_, _| unreachable!(),
            |_, _, _| (4, 4),
        )
        .await
        .unwrap();
        assert_eq!(v_count["b1"]["description"], "count");
        assert_eq!(v_count["b1"]["mean"], 2.0);
    }

    #[tokio::test]
    async fn compute_stats_with_fold_f64_precision_and_grid_polygon_mask() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 2.0, 2.0];
        let base = 1_000_000_000.0_f64;
        // Spatially varying 4x4 grids so bottom-left polygon mask distinguishes orientation
        // while preserving sub-integer f64 precision above 1e9 (lost in f32).
        let p1: Vec<f64> = (0..4)
            .flat_map(|y| (0..4).map(move |x| base + (y * 10 + x) as f64 + 0.125))
            .collect();
        let p2: Vec<f64> = (0..4)
            .flat_map(|y| (0..4).map(move |x| base + (y * 10 + x) as f64 + 0.375))
            .collect();
        let u1 = "mem://composite_ops_stats_f64_1.tif";
        let u2 = "mem://composite_ops_stats_f64_2.tif";
        store.insert(u1, make_f64_cog(&[p1], 4, 4, bbox, None));
        store.insert(u2, make_f64_cog(&[p2], 4, 4, bbox, None));
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes = vec![vec![u1.to_string()], vec![u2.to_string()]];
        let stats_opts = StatsOptions::default();

        // Global f64 fold stats: mean over all (y in 0..4, x in 0..4) of base + 10*y + x + 0.25
        // = base + 15.0 + 1.5 + 0.25 = 1_000_000_016.75.
        let (v_global, _, _) = compute_mosaic_scenes_statistics_with_fold(
            &tiler,
            &scenes,
            bbox,
            None,
            &default_stats_opts(Selection::Mean),
            &stats_opts,
            |_, _| unreachable!(),
            |_, _, _| (4, 4),
        )
        .await
        .unwrap();
        let mean_global = v_global["b1"]["mean"].as_f64().unwrap();
        assert!(
            (mean_global - 1_000_000_016.75).abs() < 1e-6,
            "expected exact f64 global mean 1_000_000_016.75, got {mean_global}"
        );

        // Grid polygon-masked f64 fold stats for bottom-left [0, 0, 1, 1] (rows 2..4, cols 0..2):
        // Row 2 covers lat [0.5, 1.0] (mean base + 20.75) and row 3 covers lat [0.0, 0.5]
        // (mean base + 30.75); vertical flip would yield ~base + 5.75.
        // With default area_weighted=true on a geographic grid, row 3 has slightly larger WGS84
        // cell area than row 2, shifting the mean by +0.0001854 above the unweighted 25.75.
        let poly = rect_polygon_mask([0.0, 0.0, 1.0, 1.0]);
        let mut opts_poly = default_stats_opts(Selection::Mean);
        opts_poly.width = Some(4);
        opts_poly.height = Some(4);
        let (v_poly, _, _) = compute_mosaic_scenes_statistics_with_fold(
            &tiler,
            &scenes,
            bbox,
            Some(&poly),
            &opts_poly,
            &stats_opts,
            |_, _| unreachable!(),
            |_, _, _| (4, 4),
        )
        .await
        .unwrap();
        let mean_poly = v_poly["b1"]["mean"].as_f64().unwrap();
        let a_row2 = cogzilla_zonal::wgs84_geographic_cell_area_m2(0.0, 0.5, 0.5, 1.0);
        let a_row3 = cogzilla_zonal::wgs84_geographic_cell_area_m2(0.0, 0.5, 0.0, 0.5);
        let expected_weighted = base + (a_row2 * 20.75 + a_row3 * 30.75) / (a_row2 + a_row3);
        assert!(
            (mean_poly - expected_weighted).abs() < 1e-6,
            "expected exact f64 area-weighted polygon mean {expected_weighted}, got {mean_poly}"
        );

        // With area_weighted=false, rows 2 and 3 have equal weight -> exact 1_000_000_025.75.
        let mut unweighted_stats_opts = stats_opts.clone();
        unweighted_stats_opts.area_weighted = false;
        let (v_poly_unweighted, _, _) = compute_mosaic_scenes_statistics_with_fold(
            &tiler,
            &scenes,
            bbox,
            Some(&poly),
            &opts_poly,
            &unweighted_stats_opts,
            |_, _| unreachable!(),
            |_, _, _| (4, 4),
        )
        .await
        .unwrap();
        let mean_poly_unweighted = v_poly_unweighted["b1"]["mean"].as_f64().unwrap();
        assert!(
            (mean_poly_unweighted - 1_000_000_025.75).abs() < 1e-6,
            "expected exact f64 unweighted polygon mean 1_000_000_025.75, got {mean_poly_unweighted}"
        );
    }

    #[tokio::test]
    async fn compute_stats_with_fold_native_exact_polygon_degenerate_bbox_and_oob() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 2.0, 2.0];
        let u1 = "mem://composite_ops_stats_native_1.tif";
        let u2 = "mem://composite_ops_stats_native_2.tif";
        store.insert(u1, make_f32_cog(&[vec![12.0; 16]], 4, 4, bbox, None));
        store.insert(u2, make_f32_cog(&[vec![28.0; 16]], 4, 4, bbox, None));
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes = vec![vec![u1.to_string()], vec![u2.to_string()]];
        let stats_opts = StatsOptions::default();

        // Native exact mosaic fold fast path (poly_mask=Some, width/height/expr=None, single-asset scenes)
        let poly = rect_polygon_mask([0.25, 0.25, 1.75, 1.75]);
        let (v_exact, used_exact, _) = compute_mosaic_scenes_statistics_with_fold(
            &tiler,
            &scenes,
            [0.25, 0.25, 1.75, 1.75],
            Some(&poly),
            &default_stats_opts(Selection::Mean),
            &stats_opts,
            |_, _| unreachable!(),
            |_, _, _| (4, 4),
        )
        .await
        .unwrap();
        assert_eq!(used_exact.len(), 2);
        let mean_exact = v_exact["b1"]["mean"].as_f64().unwrap();
        assert!(
            (mean_exact - 20.0).abs() < 1e-12,
            "expected ~20.0, got {mean_exact}"
        );

        // Degenerate point bbox expands by 0.5 pixel and still computes valid stats
        let (v_pt, _, _) = compute_mosaic_scenes_statistics_with_fold(
            &tiler,
            &scenes,
            [1.0, 1.0, 1.0, 1.0],
            None,
            &default_stats_opts(Selection::First),
            &stats_opts,
            |_, _| unreachable!(),
            |_, _, _| (1, 1),
        )
        .await
        .unwrap();
        assert!(v_pt["b1"]["count"].as_f64().unwrap() >= 1.0);
        assert_eq!(v_pt["b1"]["mean"], 12.0);

        // Out-of-bounds bbox with poly_mask + explicit dims -> empty stats JSON (count == 0)
        let oob_bbox = [50.0, 50.0, 52.0, 52.0];
        let oob_mask = rect_polygon_mask(oob_bbox);
        let mut oob_opts = default_stats_opts(Selection::Mean);
        oob_opts.width = Some(4);
        oob_opts.height = Some(4);
        let (v_oob, used_oob, _) = compute_mosaic_scenes_statistics_with_fold(
            &tiler,
            &scenes,
            oob_bbox,
            Some(&oob_mask),
            &oob_opts,
            &stats_opts,
            |_, _| unreachable!(),
            |_, _, _| (4, 4),
        )
        .await
        .unwrap();
        assert!(used_oob.is_empty());
        assert_eq!(v_oob["b1"]["count"], 0.0);

        // Out-of-bounds bbox without poly_mask -> NotFound
        let err = compute_mosaic_scenes_statistics_with_fold(
            &tiler,
            &scenes,
            oob_bbox,
            None,
            &default_stats_opts(Selection::Mean),
            &stats_opts,
            |_, _| unreachable!(),
            |_, _, _| (4, 4),
        )
        .await
        .expect_err("OOB without poly_mask must return NotFound");
        assert!(matches!(err, TilerError::NotFound(_)), "got {err:?}");
    }

    #[tokio::test]
    async fn compute_stats_with_fold_expression_and_max_size_clamping() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 4.0, 2.0];
        let u1 = "mem://composite_ops_stats_expr.tif";
        store.insert(
            u1,
            make_f32_cog(&[vec![10.0; 128], vec![30.0; 128]], 16, 8, bbox, None),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes = vec![vec![u1.to_string()]];
        let stats_opts = StatsOptions::default();

        let mut opts = default_stats_opts(Selection::First);
        opts.max_size = 4;
        opts.expr_raw = Some("b1+b2");
        opts.orig_expr_raw = Some("b1 + b2");

        let (v, used, _) = compute_mosaic_scenes_statistics_with_fold(
            &tiler,
            &scenes,
            bbox,
            None,
            &opts,
            &stats_opts,
            |_, _| {
                Ok(RenderStyle::ExprVm {
                    prog: ExprProgram::compile("b1 + b2").unwrap(),
                    rescale: (0.0, 100.0),
                    colormap: ColormapName::Grayscale,
                })
            },
            |_, _, _| (4, 2),
        )
        .await
        .unwrap();
        assert_eq!(used, vec![u1.to_string()]);
        assert_eq!(v["b1"]["description"], "b1 + b2");
        assert_eq!(v["b1"]["mean"], 40.0);
        // 16x8 clamped to max_size=4 -> 4x2 = 8 pixels
        assert_eq!(v["b1"]["count"], 8.0);
    }

    #[tokio::test]
    async fn compute_mosaic_empty_polygon_stats_probed_and_fallbacks() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 2.0, 2.0];
        let u1 = "mem://composite_ops_empty_poly_probed.tif";
        store.insert(
            u1,
            make_f32_cog(&[vec![1.0; 4], vec![2.0; 4]], 2, 2, bbox, None),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let mask = rect_polygon_mask([10.0, 10.0, 11.0, 11.0]);
        let filter = CatalogFilterParams::default();
        let stats_opts = StatsOptions::default();

        // Probed path: catalog has a readable 2-band COG
        let probed_cat = InMemoryCatalog::new(vec![SceneEntry {
            uri: u1.to_string(),
            bbox_3857: [0.0, 0.0, 100_000.0, 100_000.0],
            priority: 1,
        }]);
        let mosaic_probed = ResolvedMosaic::Catalog {
            catalog: Arc::new(probed_cat),
        };
        let (v_probed, used) = compute_mosaic_empty_polygon_stats(
            &tiler,
            &mosaic_probed,
            &filter,
            &mask,
            &default_stats_opts(Selection::First),
            &stats_opts,
            |_, _| unreachable!(),
        )
        .await
        .unwrap();
        assert!(used.is_empty());
        let obj = v_probed.as_object().unwrap();
        assert_eq!(obj.len(), 2);
        assert_eq!(obj["b1"]["count"], 0.0);
        assert_eq!(obj["b2"]["count"], 0.0);

        // Fallback paths: empty catalog (no readable scenes)
        let empty_cat = InMemoryCatalog::new(vec![]);
        let mosaic_empty = ResolvedMosaic::Catalog {
            catalog: Arc::new(empty_cat),
        };

        // 1) orig_expr_raw fallback
        let mut opts_expr = default_stats_opts(Selection::First);
        opts_expr.orig_expr_raw = Some("ndvi ; ndwi");
        let (v_expr, _) = compute_mosaic_empty_polygon_stats(
            &tiler,
            &mosaic_empty,
            &filter,
            &mask,
            &opts_expr,
            &stats_opts,
            |_, _| unreachable!(),
        )
        .await
        .unwrap();
        assert_eq!(v_expr["b1"]["description"], "ndvi");
        assert_eq!(v_expr["b2"]["description"], "ndwi");

        // 2) bidx fallback
        let mut opts_bidx = default_stats_opts(Selection::First);
        opts_bidx.bidx = &[2, 4];
        let (v_bidx, _) = compute_mosaic_empty_polygon_stats(
            &tiler,
            &mosaic_empty,
            &filter,
            &mask,
            &opts_bidx,
            &stats_opts,
            |_, _| unreachable!(),
        )
        .await
        .unwrap();
        let obj = v_bidx.as_object().unwrap();
        assert_eq!(obj.len(), 2);
        assert!(obj.contains_key("b2"));
        assert!(obj.contains_key("b4"));

        // 3) assets fallback
        let assets = vec!["red".to_string(), "nir".to_string()];
        let mut opts_assets = default_stats_opts(Selection::First);
        opts_assets.assets = &assets;
        let (v_assets, _) = compute_mosaic_empty_polygon_stats(
            &tiler,
            &mosaic_empty,
            &filter,
            &mask,
            &opts_assets,
            &stats_opts,
            |_, _| unreachable!(),
        )
        .await
        .unwrap();
        assert_eq!(v_assets["b1"]["description"], "red");
        assert_eq!(v_assets["b2"]["description"], "nir");

        // 4) default single-band fallback
        let (v_def, _) = compute_mosaic_empty_polygon_stats(
            &tiler,
            &mosaic_empty,
            &filter,
            &mask,
            &default_stats_opts(Selection::First),
            &stats_opts,
            |_, _| unreachable!(),
        )
        .await
        .unwrap();
        let obj = v_def.as_object().unwrap();
        assert_eq!(obj.len(), 1);
        assert_eq!(obj["b1"]["description"], "b1");
    }
}
