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

use crate::array_type::wider_type;
use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::plan::RenderStyle;
use crate::encode::encode_rgba_output;
use crate::error::{TilerError, asset_fetch_error};
use crate::mosaic::engine::{composite_float_first, composite_rgba_first};
use crate::mosaic::gpu::FoldGpuExt;
use crate::mosaic::render_ops::{
    MAX_MEDIAN_BUFFER_BYTES, RawSceneFoldF64Params, RawSceneFoldParams, SceneCrsBboxParams,
    SceneRenderStep, classify_scene_render_result, default_raw_band_count,
    push_raw_f32_scene_to_fold, push_raw_f64_scene_to_fold, reads_whole_numbers,
    render_scene_crs_bbox, scene_data_bands_and_dtype, try_open_scene_cogs,
};
use crate::zonal_ext::compute_native_exact_mosaic_fold_stats;

const GEOTIFF_CONTENT_TYPE: &str = "image/tiff; application=geotiff";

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

use crate::plan::dims::resolve_query_dims_f64;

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
    let mut acc_rgba: Option<Vec<u8>> = None;
    let mut acc_f64: Option<(usize, Vec<f64>)> = None;
    let mut out_kind_f64: Option<SampleType> = None;
    let mut filled_mask_f64: Vec<bool> = Vec::new();
    let mut fold_f64: Option<Fold<f64>> = None;
    let mut fold: Option<Fold> = None;
    let mut taken = 0usize;
    let mut filled = 0usize;
    let mut opaque_count = 0usize;
    let mut any_ok = false;
    let mut last_err: Option<TilerError> = None;
    let mut used_assets: Vec<String> = Vec::new();
    let mut failed_assets: Vec<String> = Vec::new();

    let prescanned_widest_st: Option<SampleType> = if scenes.len() > 1
        && (matches!(fmt, OutputFormat::RawF32 | OutputFormat::Npy)
            || ct == GEOTIFF_CONTENT_TYPE
            || ct == "image/png")
    {
        let mut widest: Option<SampleType> = None;
        for scene in scenes.iter().take(64) {
            for href in scene {
                if let Ok(cog) = tiler.open_cog(href).await {
                    let st = cog.index.full_res().sample_type;
                    widest = Some(match widest {
                        Some(prev) => wider_type(prev, st),
                        None => st,
                    });
                }
            }
        }
        widest
    } else {
        None
    };

    for (scene_i, scene) in scenes.iter().enumerate() {
        if scene_i > 0 {
            tokio::task::consume_budget().await;
        }
        let Some(cogs) = try_open_scene_cogs(
            &tiler.store,
            scene,
            opts.nodata,
            Some(&mut failed_assets),
            &mut last_err,
        )
        .await?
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
            let d = render_scene_crs_bbox(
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
            .await?;
            return Ok((wrap_output(d, scene_fmt, true), scene.clone(), failed_assets));
        }
        if method == Selection::First
            && matches!(scene_fmt, OutputFormat::RawF64 | OutputFormat::NpyF64)
        {
            out_kind_f64 = Some(match out_kind_f64 {
                Some(prev) => wider_type(prev, sample_type),
                None => sample_type,
            });
            let raw = match classify_scene_render_result(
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
                Some(&mut failed_assets),
                &mut last_err,
            )? {
                SceneRenderStep::Rendered(b) => b,
                SceneRenderStep::OutOfBounds => {
                    any_ok = true;
                    continue;
                }
                SceneRenderStep::Skipped => continue,
            };
            any_ok = true;
            used_assets.extend(scene.iter().cloned());
            if total_px == 0 {
                continue;
            }
            let expected_nb = default_raw_band_count(&bands, method);
            let (nb, is_f64) = if expected_nb > 0 && raw.len() == expected_nb * total_px * 8 {
                (expected_nb, true)
            } else if expected_nb > 0 && raw.len() == expected_nb * total_px * 4 {
                (expected_nb, false)
            } else if raw.len() >= total_px * 8 && raw.len().is_multiple_of(total_px * 8) {
                (raw.len() / (total_px * 8), true)
            } else if raw.len() >= total_px * 4 && raw.len().is_multiple_of(total_px * 4) {
                (raw.len() / (total_px * 4), false)
            } else {
                continue;
            };
            if nb == 0 {
                continue;
            }
            if filled_mask_f64.is_empty() {
                filled_mask_f64.resize(total_px, false);
            }
            let (acc_nb, acc) =
                acc_f64.get_or_insert_with(|| (nb, vec![f64::NAN; nb * total_px]));
            if *acc_nb != nb {
                continue;
            }
            if is_f64 {
                composite_float_first::<f64, f64>(
                    acc,
                    &mut filled_mask_f64,
                    &raw,
                    nb,
                    total_px,
                    &mut filled,
                );
            } else {
                composite_float_first::<f32, f64>(
                    acc,
                    &mut filled_mask_f64,
                    &raw,
                    nb,
                    total_px,
                    &mut filled,
                );
            }
            if filled >= total_px {
                break;
            }
            continue;
        }
        if matches!(scene_fmt, OutputFormat::RawF64 | OutputFormat::NpyF64) {
            out_kind_f64 = Some(match out_kind_f64 {
                Some(prev) => wider_type(prev, sample_type),
                None => sample_type,
            });
            let raw = match classify_scene_render_result(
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
                Some(&mut failed_assets),
                &mut last_err,
            )? {
                SceneRenderStep::Rendered(b) => b,
                SceneRenderStep::OutOfBounds | SceneRenderStep::Skipped => continue,
            };
            any_ok = true;
            let integer = reads_whole_numbers(opts.unscale, &bands, sample_type);
            let absent = opts
                .nodata
                .or(cogs[0].index.nodata_f64)
                .or_else(|| cogs[0].index.nodata.map(f64::from))
                .unwrap_or(0.0);
            if !push_raw_f64_scene_to_fold(
                &mut fold_f64,
                &mut taken,
                &RawSceneFoldF64Params {
                    raw: &raw,
                    expected_nb: default_raw_band_count(&bands, method),
                    n_px: total_px,
                    method,
                    integer,
                    absent,
                    quality_expr: opts.quality_expr,
                    limit_hint: "width, height, or band count",
                },
            )? {
                continue;
            }
            used_assets.extend(scene.iter().cloned());
            if fold_f64.as_ref().is_some_and(Fold::is_done) {
                break;
            }
            continue;
        }
        if is_float_out || method != Selection::First {
            let raw = match classify_scene_render_result(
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
                Some(&mut failed_assets),
                &mut last_err,
            )? {
                SceneRenderStep::Rendered(b) => b,
                SceneRenderStep::OutOfBounds | SceneRenderStep::Skipped => continue,
            };
            any_ok = true;
            let integer = reads_whole_numbers(opts.unscale, &bands, sample_type);
            let absent = opts.nodata.map(|v| v as f32).or(cogs[0].index.nodata).unwrap_or(0.0);
            if !push_raw_f32_scene_to_fold(
                &mut fold,
                &mut taken,
                &RawSceneFoldParams {
                    raw: &raw,
                    n_px: total_px,
                    method,
                    integer,
                    absent,
                    quality_expr: opts.quality_expr,
                    limit_hint: "width, height, or band count",
                },
            )? {
                continue;
            }
            used_assets.extend(scene.iter().cloned());
            if fold.as_ref().is_some_and(Fold::is_done) {
                break;
            }
            continue;
        }
        let raw = match classify_scene_render_result(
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
            Some(&mut failed_assets),
            &mut last_err,
        )? {
            SceneRenderStep::Rendered(b) => b,
            SceneRenderStep::OutOfBounds | SceneRenderStep::Skipped => continue,
        };
        any_ok = true;
        used_assets.extend(scene.iter().cloned());
        if raw.len() != total_px * 4 {
            continue;
        }
        let acc = acc_rgba.get_or_insert_with(|| vec![0u8; total_px * 4]);
        composite_rgba_first(acc, &raw, &mut filled, &mut opaque_count);
        if filled >= total_px {
            break;
        }
    }
    if !any_ok {
        return Err(last_err.unwrap_or_else(|| {
            TilerError::NotFound("no readable mosaic scenes intersect requested bounds".into())
        }));
    }
    let final_fmt = eff_fmt.unwrap_or(fmt);
    if method == Selection::First
        && matches!(final_fmt, OutputFormat::RawF64 | OutputFormat::NpyF64)
    {
        let (out_nb, vals_f64) = acc_f64.unwrap_or_else(|| {
            let nb = first_bands
                .as_ref()
                .map(|b| default_raw_band_count(b, method))
                .unwrap_or(1);
            (nb, vec![f64::NAN; nb * total_px])
        });
        if matches!(final_fmt, OutputFormat::NpyF64) {
            let kind = out_kind_f64.unwrap_or(SampleType::Float64);
            let npy = cogzilla_kernel::encode_npy_typed_f64(
                &vals_f64,
                out_nb,
                out_h as usize,
                out_w as usize,
                kind,
                if opts.unscale { None } else { opts.nodata },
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
                (nb, vec![f64::NAN; nb * total_px])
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
                _ => out_kind_f64.unwrap_or(SampleType::Float64),
            };
            let npy = cogzilla_kernel::encode_npy_typed_f64(
                &vals_f64,
                out_nb,
                out_h as usize,
                out_w as usize,
                kind,
                opts.nodata,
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
                    (nb, vec![f32::NAN; nb * total_px])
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
    let mut acc = acc_rgba.unwrap_or_else(|| vec![0u8; total_px * 4]);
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
/// `max_size`, and optional `poly_mask`), returning `(stats_json, used_assets)`.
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
) -> Result<(Value, Vec<String>), TilerError> {
    if scenes.is_empty() {
        return Err(TilerError::NotFound(
            "no mosaic scenes intersect requested geometry".into(),
        ));
    }
    let scenes = &scenes[..scenes.len().min(64)];
    let method = opts.pixel_selection;
    let dst_crs = CrsModel::Geographic;

    if let Some(mask) = poly_mask
        && opts.width.is_none()
        && opts.height.is_none()
        && opts.expr_raw.is_none()
        && scenes.iter().all(|s| s.len() == 1)
    {
        let mut opened: Vec<(String, Arc<OpenedCog>)> = Vec::with_capacity(scenes.len());
        let mut open_err: Option<TilerError> = None;
        for scene in scenes {
            let u = &scene[0];
            match tiler
                .open_cog(u)
                .await
                .map(|c| tiler.store.with_nodata(&c, opts.nodata))
            {
                Ok(c) => opened.push((u.clone(), c)),
                Err(e) if e.is_fatal() => return Err(e),
                Err(TilerError::Io(e)) => open_err = Some(asset_fetch_error(u, e)),
                Err(e) => open_err = Some(e),
            }
        }
        if opened.is_empty() {
            return Err(open_err.unwrap_or_else(|| {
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
            return Ok(exact);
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
    let mut any_ok = false;
    let mut last_err: Option<TilerError> = None;
    let mut used_assets: Vec<String> = Vec::new();

    for (scene_i, scene) in scenes.iter().enumerate() {
        if scene_i > 0 {
            tokio::task::consume_budget().await;
        }
        let Some(cogs) =
            try_open_scene_cogs(&tiler.store, scene, opts.nodata, None, &mut last_err).await?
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
        let raw = match classify_scene_render_result(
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
            None,
            &mut last_err,
        )? {
            SceneRenderStep::Rendered(b) => b,
            SceneRenderStep::OutOfBounds | SceneRenderStep::Skipped => continue,
        };
        any_ok = true;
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
                &RawSceneFoldF64Params {
                    raw: &raw,
                    expected_nb: default_raw_band_count(&bands, method),
                    n_px: total_px,
                    method,
                    integer,
                    absent,
                    quality_expr: opts.quality_expr,
                    limit_hint: "max_size, width, height, or band count",
                },
            )? {
                continue;
            }
            used_assets.extend(scene.iter().cloned());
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
                n_px: total_px,
                method,
                integer,
                absent,
                quality_expr: opts.quality_expr,
                limit_hint: "max_size, width, height, or band count",
            },
        )? {
            continue;
        }
        used_assets.extend(scene.iter().cloned());
        if fold.as_ref().is_some_and(Fold::is_done) {
            break;
        }
    }

    if !any_ok {
        if let Some(err) = last_err {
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
            ));
        }
        return Err(TilerError::NotFound(
            "no readable mosaic scenes intersect requested bounds".into(),
        ));
    }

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
            );
            return Ok((json, used_assets));
        }
        let mut out = Map::new();
        for bi in 0..out_nb {
            let plane = &combined[bi * total_px..(bi + 1) * total_px];
            let (key, desc) = key_desc(bi);
            out.insert(key, compute_f64_band_stats(plane, &desc, &eff_opts));
        }
        return Ok((Value::Object(out), used_assets));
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
        );
        return Ok((json, used_assets));
    }

    let mut out = Map::new();
    for bi in 0..out_nb {
        let plane = &combined[bi * total_px..(bi + 1) * total_px];
        let (key, desc) = key_desc(bi);
        out.insert(key, compute_f32_band_stats(plane, &desc, &eff_opts));
    }
    Ok((Value::Object(out), used_assets))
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
                return Err(TilerError::BadRequest(format!(
                    "band index b{b} out of range (dataset has {data_bands} bands)"
                )));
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
    let mut last_err: Option<TilerError> = None;
    for scene in grouped.iter().take(8) {
        let Some(cogs) =
            try_open_scene_cogs(&tiler.store, scene, opts.nodata, None, &mut last_err).await?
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
