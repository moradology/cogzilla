//! Mosaic bbox compositing and folded zonal/global statistics helpers.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::pixel_selection::{Fold, Selected, Selection};
use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormapLookup, OutputFormat, ResampleMode,
};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_zonal::histogram::HistDtype;
use cogzilla_zonal::{
    PolygonMask, StatsOptions, compute_exact_grid_polygon_stats_in_crs, compute_f32_band_stats,
    compute_f64_band_stats,
};
use serde_json::{Map, Value};

use crate::array_type::{DtypeRule, SceneRounding};
use crate::bbox::BboxRenderRequest;
use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::encode::{GEOTIFF_CONTENT_TYPE, f32_slice_to_le_bytes};
use crate::error::TilerError;
use crate::mosaic::count::{CountAlgorithm, CountGrid};
use crate::mosaic::fold::{
    FirstCanvas, MosaicFoldState, SceneErrorTracker, encode_f64_raw_or_npy_with_alpha,
    encode_rgba_with_gpu_fallback, promote_by_last_band_style, resolve_f64_npy_sample_type,
};
use crate::mosaic::render_ops::{
    MAX_MEDIAN_BUFFER_BYTES, MosaicHeaders, OpacityFold, RawSceneFoldParams, RenderedFoldScene,
    SceneFoldMeta, default_raw_band_count, reads_whole_numbers, render_count_scene,
    render_first_scene_payload, render_scene_crs_bbox, render_scene_with_prepaid_score_raw,
    scene_default_bands_and_dtype, try_open_scene_cogs, visual_rgb_fold,
};
use crate::output::select::DefaultBands;
use crate::plan::RenderStyle;
use crate::plan::dims::apply_unscale_cogs;
use crate::zonal_ext::native::compute_native_exact_mosaic_fold_stats_with_style;

/// Request options for [`render_mosaic_scenes_bbox_composite`].
#[derive(Debug, Clone)]
pub struct MosaicBboxCompositeOpts<'a> {
    pub common_nodata: Option<&'a super::render_ops::CommonNodata>,
    pub output_dtype: Option<SampleType>,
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
    /// The request's algorithm when `pixel_selection` is [`Selection::Count`]. It works on the
    /// count, and `build_bands` then gives what is read of each scene.
    pub count_algorithm: Option<CountAlgorithm>,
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
        Fold::<f64>::check_working_limit(method, nb, total_px, max_bytes, limit_hint)?;
    } else {
        Fold::<f32>::check_working_limit(method, nb, total_px, max_bytes, limit_hint)?;
    }
    Ok(())
}

fn numeric_fold_bytes<T: cogzilla_kernel::pixel_selection::Sample>(
    method: Selection,
    bands: usize,
    pixels: usize,
    scenes: usize,
) -> usize {
    Fold::<T>::working_bytes(method, bands, pixels)
        .saturating_add(Fold::<T>::held_bytes(method, scenes, bands, pixels))
}

fn first_f64_accumulator_bytes(bands: usize, pixels: usize, carry_alpha: bool) -> usize {
    let masks = if carry_alpha { 1 + size_of::<f32>() } else { 1 };
    pixels.saturating_mul(bands.saturating_mul(size_of::<f64>()).saturating_add(masks))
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
    build_bands: impl Fn(DefaultBands, SampleType) -> Result<RenderStyle, TilerError>,
    resolve_scene_fmt: impl Fn(&OpenedCog, &RenderStyle, SampleType) -> OutputFormat,
    resolve_lut: impl Fn(&OpenedCog, &RenderStyle) -> Result<Option<CustomColormapLookup>, TilerError>,
    resolve_resample: impl Fn(&OpenedCog) -> ResampleMode,
    paint_fn: impl Fn(
        Selected,
        usize,
        &RenderStyle,
        Option<&CustomColormapLookup>,
    ) -> Result<Vec<u8>, TilerError>,
    wrap_output: impl Fn(Bytes, OutputFormat, bool) -> Result<Bytes, TilerError>,
) -> Result<(Bytes, Vec<String>, Vec<String>), TilerError> {
    let probe = crate::work::current_cancel_probe();
    probe.check()?;
    if scenes.is_empty() {
        return Err(TilerError::OutOfBounds(
            "no mosaic scenes intersect requested bounds".into(),
        ));
    }
    let out_w = out_w.clamp(1, 4096);
    let out_h = out_h.clamp(1, 4096);
    let scenes = &scenes[..scenes.len().min(64)];
    let method = opts.pixel_selection;
    // NPY has no metadata writer to supply a tracker. Reuse the GeoTIFF
    // tracker when present so the fill and tag reflect the same scenes.
    let local_nodata = super::render_ops::CommonNodata::default();
    let inherited = (method == Selection::First
        && fmt == OutputFormat::NpyF64
        && !opts.has_expr
        && opts.nodata.is_none()
        && !opts.return_mask
        && !opts.unscale)
        .then_some(opts.common_nodata.unwrap_or(&local_nodata));
    let count_algorithm = opts
        .count_algorithm
        .as_ref()
        .filter(|_| method == Selection::Count);
    let count_style = count_algorithm.and_then(CountAlgorithm::paint_style);
    let out_grid = CountGrid {
        bbox,
        width: out_w,
        height: out_h,
    };
    // Scenes are folded on `read_grid`: the output, with the halo an algorithm on the count needs.
    let read_grid =
        count_algorithm.map_or(out_grid, |algorithm| algorithm.read_grid(out_grid, dst_crs));
    // The polygon cuts the algorithm's result. Cutting the count would put an edge in it.
    let scene_mask = poly_mask.filter(|_| count_algorithm.is_none());
    let parts = count_algorithm
        .map(|_| read_grid.parts(dst_crs))
        .unwrap_or_default();
    let total_px = read_grid.pixels();
    let out_px = out_grid.pixels();
    let mut lease = tiler.working_mem.try_acquire(0)?;
    let configured = tiler.working_mem_configured;
    let mut eff_fmt: Option<OutputFormat> = None;
    let mut first_bands: Option<RenderStyle> = None;
    let mut first_lut: Option<CustomColormapLookup> = None;
    let mut first_acc: Option<FirstCanvas> = None;
    let mut first_alpha_out: Option<Vec<f32>> = None;
    let mut first_used_continuous_alpha = false;
    let mut opacity = OpacityFold::default();
    let mut fold_state = MosaicFoldState::new_f32();
    let mut tracker = SceneErrorTracker::default();

    let headers = if scenes.len() > 1
        && method != Selection::First
        && (matches!(fmt, OutputFormat::RawF32 | OutputFormat::Npy)
            || ct == GEOTIFF_CONTENT_TYPE
            || (matches!(ct, "image/png" | "image/jxl")
                && !opts.unscale
                && !opts.has_custom_colormap
                && opts.color_formula.is_none()))
    {
        Some(
            MosaicHeaders::scan(
                tiler,
                scenes.iter().flatten().cloned().collect(),
                &[],
                false,
            )
            .await,
        )
    } else {
        None
    };
    let prescanned_widest_st = headers
        .as_ref()
        .and_then(|headers| headers.sample_types().resolve());

    for (scene_i, scene) in scenes.iter().enumerate() {
        probe.check()?;
        if scene_i > 0 {
            tokio::task::consume_budget().await;
        }
        let Some(cogs) = try_open_scene_cogs(
            &tiler.store,
            scene,
            opts.nodata,
            &mut tracker,
            headers.as_ref(),
        )
        .await?
        else {
            continue;
        };
        if let Some(nd) = opts.common_nodata.or(inherited) {
            nd.observe(&cogs);
        }
        let (data_bands, sample_type) = scene_default_bands_and_dtype(&cogs);
        let scene_rule: DtypeRule = cogs
            .iter()
            .map(|c| c.index.full_res().sample_type)
            .collect();
        let format_st = prescanned_widest_st.unwrap_or(sample_type);
        let mut bands = build_bands(data_bands, format_st)?;
        let scene_fmt = match eff_fmt {
            Some(f) => f,
            None => {
                let f = resolve_scene_fmt(&cogs[0], count_style.unwrap_or(&bands), format_st);
                if matches!(f, OutputFormat::RawF64 | OutputFormat::NpyF64) {
                    fold_state = MosaicFoldState::new_f64();
                }
                eff_fmt = Some(f);
                f
            }
        };
        let is_float_out = matches!(
            scene_fmt,
            OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
        );
        if !is_float_out && !method.by_last_band() && method != Selection::Count {
            crate::plan::tile::reject_multiband_visual(&bands)?;
        }
        if first_bands.is_none() {
            first_bands = Some(count_style.unwrap_or(&bands).clone());
        }
        // Only a fold needs missing pixels to stay transparent for later scenes.
        let direct_scene =
            scenes.len() == 1 && method == Selection::First && opts.output_dtype.is_none();
        if !direct_scene {
            if method != Selection::First
                && let Some(elev_style) = bands.terrain_elevation_scene_style()
            {
                bands = elev_style;
            }
            bands.drop_terrain_nodata_height();
        }
        promote_by_last_band_style(
            &mut bands,
            method,
            opts.bidx_empty,
            opts.has_expr,
            opts.has_algorithm,
            &cogs,
        );
        super::fold::validate_last_band_input(method, bands.output_bands())?;
        if opts.unscale {
            apply_unscale_cogs(&mut bands, &cogs, None);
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
        let scene_req = |fmt, styled: bool, return_mask: bool| {
            BboxRenderRequest::new(
                read_grid.bbox,
                read_grid.width,
                read_grid.height,
                &bands,
                fmt,
            )
            .dst_crs(dst_crs)
            .poly_mask(scene_mask)
            .resample(resample)
            .styling(
                styled.then_some(custom_lut.as_ref()).flatten(),
                styled.then_some(opts.color_formula).flatten(),
            )
            .return_mask(return_mask)
            .unscale(opts.unscale)
        };
        if direct_scene {
            let Some(d) = tracker.observe_render(
                render_scene_crs_bbox(tiler, &cogs, &scene_req(scene_fmt, true, opts.return_mask))
                    .await,
                scene,
                true,
            )?
            else {
                continue;
            };
            return Ok((
                wrap_output(d, scene_fmt, true)?,
                scene.clone(),
                tracker.failed_assets,
            ));
        }
        let use_f64 = matches!(scene_fmt, OutputFormat::RawF64 | OutputFormat::NpyF64);
        let visual_rgb = visual_rgb_fold(method, scene_fmt, &bands, opts.has_expr);
        let may_sample_alpha = visual_rgb
            && cogs.len() == 1
            && !cogs[0].index.full_res().has_usable_mask_ifd()
            && cogs[0].index.full_res().alpha_channel().is_some();
        let carry_opacity =
            visual_rgb && opts.return_mask && (may_sample_alpha || opacity.active());
        let nb = bands.output_bands().max(1);
        let scene_bytes = if method == Selection::First && !is_float_out {
            total_px.saturating_mul(4)
        } else {
            (nb + usize::from(may_sample_alpha))
                .saturating_mul(total_px)
                .saturating_mul(if use_f64 { 8 } else { 4 })
        };
        let carry_alpha = method == Selection::First
            && matches!(scene_fmt, OutputFormat::NpyF64)
            && opts.return_mask;
        let scene_has_alpha = carry_alpha
            && cogs.iter().any(|c| {
                let full = c.index.full_res();
                full.alpha_channel().is_some()
                    && !full.has_usable_mask_ifd()
                    && !c.index.tile_nodata().replaces_alpha(full.sample_type)
            });
        let scene_needs_f64 = cogs
            .iter()
            .any(|c| c.index.full_res().sample_type.needs_f64());
        let mut scratch = scene_bytes;
        if method.accepts_quality_expr() && opts.has_expr {
            scratch = scratch.saturating_add(
                usize::from(data_bands.count())
                    .saturating_mul(total_px)
                    .saturating_mul(if use_f64 { 8 } else { 4 }),
            );
        }
        if parts.len() > 1 {
            // The parts are drawn one by one and put together.
            scratch = scratch.saturating_add(scene_bytes);
        }
        if configured {
            let accumulator = if method == Selection::First && use_f64 {
                first_f64_accumulator_bytes(nb, total_px, carry_alpha)
            } else if method == Selection::First && !is_float_out {
                scene_bytes
            } else if use_f64 {
                numeric_fold_bytes::<f64>(method, nb, total_px, scene_i + 1)
            } else {
                numeric_fold_bytes::<f32>(
                    method,
                    nb + usize::from(carry_opacity),
                    total_px,
                    scene_i + 1,
                )
            };
            if scene_has_alpha && scene_needs_f64 {
                scratch =
                    scratch.saturating_add((nb + 1).saturating_mul(total_px).saturating_mul(4));
            }
            lease.try_grow_to(accumulator.saturating_add(scratch) as u64)?;
        }
        let credit = if configured { scene_bytes as u64 } else { 0 };
        if method == Selection::First && use_f64 {
            let planned_nb = default_raw_band_count(&bands, method).max(1);
            preflight_mosaic_scene_working_budget(
                Selection::First,
                planned_nb,
                total_px,
                true,
                true,
                if configured {
                    usize::MAX
                } else {
                    MAX_FIRST_F64_WORKING_BYTES
                },
                "width, height, or band count",
            )?;
            let alpha_credit = if configured {
                (scratch - scene_bytes) as u64
            } else {
                0
            };
            let Some(payload) = tracker.observe_render(
                render_first_scene_payload(
                    tiler,
                    &cogs,
                    &scene_req(OutputFormat::RawF64, false, true),
                    carry_alpha,
                    credit,
                    alpha_credit,
                )
                .await,
                scene,
                true,
            )?
            else {
                continue;
            };
            let acc = first_acc.get_or_insert_with(|| FirstCanvas::f64(total_px, None));
            let alpha_buf = carry_alpha.then(|| {
                first_alpha_out
                    .get_or_insert_with(|| vec![0.0f32; total_px])
                    .as_mut_slice()
            });
            let integer = reads_whole_numbers(opts.unscale, &bands, sample_type)
                && scene_rule.is_all_integer();
            let round = SceneRounding::of(integer, sample_type, resample);
            payload.push_f64(
                acc,
                bands.output_bands().max(1),
                out_h as usize,
                out_w as usize,
                round,
                scene_rule,
                alpha_buf,
                &mut first_used_continuous_alpha,
            )?;
            tracker.used_assets.extend(scene.iter().cloned());
            if acc.is_complete() {
                break;
            }
            continue;
        }
        if use_f64 || is_float_out || method != Selection::First {
            let planned_nb = default_raw_band_count(&bands, method).max(1);
            let working_limit = if configured {
                usize::MAX
            } else {
                read_grid.fold_limit(out_grid, if use_f64 { 8 } else { 4 })
            };
            preflight_mosaic_scene_working_budget(
                method,
                planned_nb + usize::from(carry_opacity),
                total_px,
                use_f64,
                false,
                working_limit,
                "width, height, or band count",
            )?;
            let raw_fmt = if use_f64 {
                OutputFormat::RawF64
            } else {
                OutputFormat::RawF32
            };
            let raw_req = scene_req(raw_fmt, false, true);
            let Some(RenderedFoldScene {
                alpha,
                raw,
                score_raw,
                last_band_scores,
            }) = tracker.observe_render(
                if parts.len() <= 1 {
                    render_scene_with_prepaid_score_raw(
                        tiler,
                        opts.has_expr,
                        method,
                        data_bands,
                        &cogs,
                        &raw_req,
                        opts.nodata,
                        visual_rgb,
                        (
                            credit,
                            if configured {
                                (scratch - scene_bytes) as u64
                            } else {
                                0
                            },
                        ),
                    )
                    .await
                } else {
                    render_count_scene(tiler, &cogs, &raw_req, &parts, credit).await
                },
                scene,
                true,
            )?
            else {
                continue;
            };
            let meta = SceneFoldMeta::for_scene(
                &cogs,
                &bands,
                sample_type,
                resample,
                opts.unscale,
                opts.nodata,
            );
            if !fold_state.push_raw(
                bands.output_bands().max(1),
                &RawSceneFoldParams {
                    working_limit,
                    raw: &raw,
                    score_raw: score_raw.as_deref(),
                    last_band_scores: last_band_scores.as_ref(),
                    n_px: total_px,
                    method,
                    meta,
                    quality_expr: opts.quality_expr,
                    limit_hint: "width, height, or band count",
                },
            )? {
                continue;
            }
            if visual_rgb && opts.return_mask && (alpha.is_some() || scenes.len() > 1) {
                opacity.push(method, &raw, alpha.as_deref(), total_px)?;
            }
            tracker.used_assets.extend(scene.iter().cloned());
            if fold_state.is_done() {
                break;
            }
            continue;
        }
        let Some(raw) = tracker.observe_render(
            crate::bbox::core::with_scene_scratch(
                credit,
                render_scene_crs_bbox(tiler, &cogs, &scene_req(OutputFormat::RawRgba, true, true)),
            )
            .await,
            scene,
            true,
        )?
        else {
            continue;
        };
        tracker.used_assets.extend(scene.iter().cloned());
        probe.check()?;
        let acc = first_acc.get_or_insert_with(|| FirstCanvas::rgba(total_px));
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
    let default_nb = first_bands
        .as_ref()
        .map(|b| default_raw_band_count(b, method))
        .unwrap_or(1);
    // A count is a value at every pixel, so the polygon is cut out of it here.
    let kept = poly_mask
        .filter(|_| method == Selection::Count)
        .map(|mask| {
            mask.rasterize_all_touched_in_crs(out_w as usize, out_h as usize, bbox, dst_crs)
        });
    if configured && count_algorithm.is_some() {
        // The count, a copy with a full halo, and up to three bands of output with opacity.
        let floats = total_px
            .saturating_mul(3)
            .saturating_add(out_px.saturating_mul(4));
        lease.try_grow_to(floats.saturating_mul(4) as u64)?;
    }
    let mut count_alpha = None;
    if matches!(final_fmt, OutputFormat::RawF64 | OutputFormat::NpyF64) {
        let (out_nb, mut vals_f64, kind) = if method == Selection::First {
            let (nb, vals, _, _, out_kind) = match first_acc {
                Some(acc) => acc.into_f64(default_nb),
                None => (
                    default_nb,
                    vec![f64::NAN; default_nb * total_px],
                    Vec::new(),
                    0,
                    None,
                ),
            };
            (nb, vals, out_kind.unwrap_or(SampleType::Float64))
        } else {
            let widest = fold_state.widest_sample_type();
            let fill = if method == Selection::Count {
                0.0
            } else {
                f64::NAN
            };
            let Selected {
                bands: nb,
                values: vals,
            } = fold_state.finish_f64(default_nb, total_px, fill);
            let kind = resolve_f64_npy_sample_type(method, scenes.len(), false, widest);
            if let Some(algorithm) = count_algorithm {
                let result = algorithm.apply(
                    vals.into_iter().map(|v| v as f32).collect(),
                    out_grid,
                    dst_crs,
                    first_lut.as_ref(),
                    kept.as_deref(),
                    true,
                )?;
                count_alpha = result.alpha;
                let Selected { bands, values } = result.selected;
                let vals = values.into_iter().map(f64::from).collect();
                (bands, vals, SampleType::Float32)
            } else {
                (nb, vals, kind)
            }
        };
        if count_algorithm.is_none()
            && let Some(kept) = &kept
        {
            for (v, &inside) in vals_f64.iter_mut().zip(kept) {
                if !inside {
                    *v = f64::NAN;
                }
            }
        }
        let encoded = encode_f64_raw_or_npy_with_alpha(
            &vals_f64,
            out_nb,
            out_w as usize,
            out_h as usize,
            final_fmt,
            opts.output_dtype.unwrap_or(kind),
            crate::output::select::npy_absent_fill(
                opts.unscale,
                opts.return_mask,
                opts.nodata.or_else(|| inherited?.shared_fill()),
            ),
            first_alpha_out
                .as_deref()
                .filter(|_| first_used_continuous_alpha)
                .or(count_alpha.as_deref()),
            opts.return_mask,
        );
        let body = if matches!(final_fmt, OutputFormat::NpyF64) && ct != GEOTIFF_CONTENT_TYPE {
            encoded
        } else {
            wrap_output(encoded, final_fmt, true)?
        };
        return Ok((body, used_assets, failed_assets));
    }
    if matches!(final_fmt, OutputFormat::RawF32 | OutputFormat::Npy) || method != Selection::First {
        let fill = if method == Selection::Count {
            0.0
        } else {
            f32::NAN
        };
        let (
            Selected {
                bands: out_nb,
                values: mut combined,
            },
            _,
        ) = fold_state.finish_f32(
            tiler,
            read_grid.width,
            read_grid.height,
            false,
            default_nb,
            total_px,
            fill,
        );
        if count_algorithm.is_none()
            && let Some(kept) = &kept
        {
            for (v, &inside) in combined.iter_mut().zip(kept) {
                if !inside {
                    *v = f32::NAN;
                }
            }
        }
        let (mut out_nb, mut combined) = (out_nb, combined);
        let numeric = matches!(final_fmt, OutputFormat::RawF32 | OutputFormat::Npy);
        if let Some(algorithm) = count_algorithm {
            let result = algorithm.apply(
                combined,
                out_grid,
                dst_crs,
                first_lut.as_ref(),
                kept.as_deref(),
                numeric,
            )?;
            count_alpha = result.alpha;
            Selected {
                bands: out_nb,
                values: combined,
            } = result.selected;
        } else if let Some(RenderStyle::Terrain { algorithm, .. }) = first_bands.as_ref()
            && method != Selection::First
            && method != Selection::Count
            && out_nb == 1
        {
            let encoded = crate::style::paint::encode_selected_terrain_f32(
                Selected {
                    bands: out_nb,
                    values: combined,
                },
                total_px,
                *algorithm,
            );
            out_nb = encoded.bands;
            combined = encoded.values;
        }
        if method == Selection::First
            && out_nb == 3
            && let Some(style) = &first_bands
        {
            crate::style::paint::fill_missing_terrain_planes(&mut combined, None, style);
        }
        if numeric {
            let raw = f32_slice_to_le_bytes(&combined);
            if matches!(final_fmt, OutputFormat::Npy)
                && (count_alpha.is_some() || (ct != GEOTIFF_CONTENT_TYPE && ct != "image/png"))
            {
                let npy = cogzilla_kernel::wrap_raw_f32_as_npy_with_alpha_mask(
                    raw,
                    out_nb,
                    out_h,
                    out_w,
                    count_alpha.as_deref(),
                    opts.return_mask,
                );
                let out = if matches!(ct, "image/jxl" | "image/png" | GEOTIFF_CONTENT_TYPE) {
                    wrap_output(npy, OutputFormat::Npy, true)?
                } else {
                    npy
                };
                return Ok((out, used_assets, failed_assets));
            }
            let wrap_fmt = if matches!(ct, "image/png" | GEOTIFF_CONTENT_TYPE)
                && matches!(final_fmt, OutputFormat::Npy)
            {
                OutputFormat::RawF32
            } else {
                final_fmt
            };
            return Ok((
                wrap_output(raw, wrap_fmt, true)?,
                used_assets,
                failed_assets,
            ));
        }
        let fallback_bands = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: opts.colormap,
        };
        let paint_bands = first_bands.as_ref().unwrap_or(&fallback_bands);
        let mut rgba = paint_fn(
            Selected {
                bands: out_nb,
                values: combined,
            },
            out_px,
            paint_bands,
            first_lut.as_ref(),
        )?;
        opacity.apply(&mut rgba);
        if let Some(alpha) = &count_alpha {
            cogzilla_kernel::apply_continuous_alpha_to_rgba(&mut rgba, alpha);
        }
        let data = crate::encode::encode_mosaic_rgba_output(
            paint_bands,
            out_w as usize,
            out_h as usize,
            &rgba,
            final_fmt,
            opts.return_mask,
        );
        return Ok((
            wrap_output(data, final_fmt, false)?,
            used_assets,
            failed_assets,
        ));
    }
    let mut acc = match first_acc {
        Some(acc) => acc.into_rgba().0,
        None => vec![0u8; total_px * 4],
    };
    // A terrain encoding's `nodata_height` goes into the pixels no scene reached.
    if let Some(fill) = first_bands
        .as_ref()
        .and_then(RenderStyle::terrain_nodata_fill)
    {
        crate::encode::fill_clear_pixels(&mut acc, fill);
    }
    let data = encode_rgba_with_gpu_fallback(
        tiler,
        out_w as usize,
        out_h as usize,
        &acc,
        final_fmt,
        opts.return_mask,
    );
    Ok((
        wrap_output(data, final_fmt, false)?,
        used_assets,
        failed_assets,
    ))
}

// Style resolution can lower trivial expressions such as b2 to a direct read.
// Keep expression output numbering (b1, b2, ...) even in that case.
fn native_expression_programs(style: RenderStyle) -> Option<Vec<crate::ExprProgram>> {
    let programs = match style {
        RenderStyle::ExprVm { prog, .. } => vec![prog],
        RenderStyle::ExprMulti { progs } => progs,
        RenderStyle::ExprRgb { progs, .. } => Vec::from(progs),
        _ => style
            .direct_band_indices()?
            .iter()
            .map(|b| crate::ExprProgram::compile(&format!("b{b}")).ok())
            .collect::<Option<Vec<_>>>()?,
    };
    programs
        .iter()
        .all(|p| p.halo_pixels() == 0)
        .then_some(programs)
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
    build_expr_bands: impl Fn(DefaultBands, SampleType) -> Result<RenderStyle, TilerError>,
    resolve_fallback_dims: impl Fn(&OpenedCog, [f64; 4], u32) -> (u32, u32),
) -> Result<(Value, Vec<String>, Vec<String>), TilerError> {
    let probe = crate::work::current_cancel_probe();
    probe.check()?;
    if scenes.is_empty() {
        return Err(TilerError::NotFound(
            "no mosaic scenes intersect requested geometry".into(),
        ));
    }
    let scenes = &scenes[..scenes.len().min(64)];
    let method = opts.pixel_selection;
    let dst_crs = poly_mask
        .and(stats_opts.dst_crs.as_ref())
        .cloned()
        .unwrap_or(CrsModel::WGS84);
    let mut tracker = SceneErrorTracker::default();

    if let Some(mask) = poly_mask
        && stats_opts.dst_crs.is_none()
        && opts.width.is_none()
        && opts.height.is_none()
        && scenes.iter().all(|s| s.len() == 1)
    {
        let mut opened: Vec<(String, Arc<OpenedCog>)> = Vec::with_capacity(scenes.len());
        for scene in scenes {
            probe.check()?;
            let u = &scene[0];
            match tiler
                .open_cog(u)
                .await
                .map(|c| tiler.with_nodata(&c, opts.nodata))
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
        let mut direct_style = None;
        if opts.expr_raw.is_some() {
            let cogs = std::slice::from_ref(&opened[0].1);
            let (bands, dtype) = scene_default_bands_and_dtype(cogs);
            let (_, descriptions, style) =
                resolve_mosaic_stats_bands(cogs, bands, dtype, opts, &build_expr_bands)?;
            // Compiling direct reads into programs loses their integer fold semantics.
            direct_style = style
                .as_ref()
                .filter(|s| s.direct_band_indices().is_some())
                .cloned();
            exact_opts.expressions = style.and_then(native_expression_programs).map(|programs| {
                crate::ExprProgram::unwrap_all(descriptions.into_iter().zip(programs).collect())
            });
        }
        if exact_opts.hist_dtype.is_none() {
            let band_dtype = cogzilla_zonal::hist_dtype_for(
                opened[0].1.index.full_res().sample_type,
                opts.unscale,
            );
            exact_opts.hist_dtype = Some(if method == Selection::Count {
                HistDtype::Float64
            } else if let Some(expr) = opts.expr_raw {
                crate::statistics::expression_hist_dtype(expr, band_dtype)
            } else {
                band_dtype
            });
        }
        // The compiled programs hold one scene's band numbers, which a preset does not fix.
        let same_bands = opts.expr_raw.is_none_or(|expr| {
            !crate::algorithm_math::names_preset(expr)
                || opened
                    .iter()
                    .map(|(_, cog)| DefaultBands::of(cog.index.full_res()))
                    .all(|bands| bands == DefaultBands::of(opened[0].1.index.full_res()))
        });
        if same_bands
            && (opts.expr_raw.is_none() || exact_opts.expressions.is_some())
            && let Some(exact) = compute_native_exact_mosaic_fold_stats_with_style(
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
                direct_style.as_ref(),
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
    let mut expr_bands_tmpl: Option<(DefaultBands, RenderStyle)> = None;
    let can_use_f64 = !opts.unscale
        && opts.expr_raw.is_none()
        && crate::output::select::supports_exact_f64_resample(opts.resample);
    let mut headers = None;
    let mut use_f64 = false;
    let mut lease = tiler.working_mem.try_acquire(0)?;
    let mut fold_state = MosaicFoldState::new_f32();
    // Scenes the exact fast path already failed to open stay recorded in `tracker` (so they still
    // reach `X-Failed-Assets` when `First` finishes early) and are not re-fetched here.
    let fast_path_failed = tracker.failed_assets.len();

    for (scene_i, scene) in scenes.iter().enumerate() {
        probe.check()?;
        if scene_i > 0 {
            tokio::task::consume_budget().await;
        }
        if scene
            .first()
            .is_some_and(|u| tracker.failed_assets[..fast_path_failed].contains(u))
        {
            continue;
        }
        let Some(cogs) = try_open_scene_cogs(
            &tiler.store,
            scene,
            opts.nodata,
            &mut tracker,
            headers.as_ref(),
        )
        .await?
        else {
            continue;
        };
        let full = cogs[0].index.full_res();
        let (data_bands, sample_type) = scene_default_bands_and_dtype(&cogs);
        first_sample_type.get_or_insert(sample_type);
        let (out_w, out_h) = match out_dims {
            Some(d) => d,
            None => {
                if eff_bbox[2] <= eff_bbox[0] || eff_bbox[3] <= eff_bbox[1] {
                    let (px_dx, px_dy) =
                        if matches!(tiler.get_or_build_crs(&cogs[0]), Ok(CrsModel::WGS84))
                            && full.pixel_to_crs.a.abs() > 1e-12
                            && full.pixel_to_crs.e.abs() > 1e-12
                        {
                            (full.pixel_to_crs.a.abs(), full.pixel_to_crs.e.abs())
                        } else if let Ok(crs) = tiler.get_or_build_crs(&cogs[0]) {
                            let b = crate::geo::ifd_wgs84_bounds(&crs, full);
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
                if let Some(mask) = poly_mask {
                    eff_bbox = crate::statistics::polygon_grid_bbox(mask, eff_bbox, &dst_crs)?;
                }
                let cap = crate::MaxSize::from_raw(opts.max_size).capped(4096);
                let (w, h) = if dst_crs.is_wgs84_degrees()
                    && matches!(tiler.get_or_build_crs(&cogs[0]), Ok(CrsModel::WGS84))
                    && full.pixel_to_crs.b.abs() < 1e-12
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
                expr_bands_tmpl = expr_tmpl.map(|style| (data_bands, style));
                dims
            }
        };
        let total_px = (out_w as usize).saturating_mul(out_h as usize);
        let bands = match &expr_bands_tmpl {
            Some((from, style)) if *from == data_bands => style.clone(),
            // A preset reads this scene's own data bands.
            Some(_) => build_expr_bands(data_bands, sample_type)?,
            None => {
                let bands_1based: Vec<u16> = if opts.bidx.is_empty() {
                    data_bands.iter().take(selected_bidx.len()).collect()
                } else {
                    selected_bidx.clone()
                };
                // As on the native grid, a scene without all the bands gives none. Selection by the
                // last band refuses it in the fold, and a count needs only one band.
                if bands_1based.len() < selected_bidx.len()
                    && method != Selection::Count
                    && !method.by_last_band()
                {
                    continue;
                }
                RenderStyle::MultiBand { bands_1based }
            }
        };
        if can_use_f64 && headers.is_none() {
            let hrefs = scenes[scene_i + 1..].iter().flatten().cloned().collect();
            let prepared = MosaicHeaders::scan(tiler, hrefs, &cogs, true).await;
            use_f64 = prepared.needs_f64();
            if use_f64 {
                fold_state = MosaicFoldState::new_f64();
            }
            headers = Some(prepared);
        }
        let planned_nb = default_raw_band_count(&bands, method).max(1);
        let mut scene_credit = 0;
        let mut score_credit = 0;
        let stats_cap = if tiler.working_mem_configured {
            let nb = bands.output_bands().max(1);
            let score_bands = if method.accepts_quality_expr() && opts.expr_raw.is_some() {
                usize::from(data_bands.count())
            } else {
                0
            };
            let plane_bytes = total_px.saturating_mul(if use_f64 { 8 } else { 4 });
            scene_credit = nb.saturating_mul(plane_bytes);
            score_credit = score_bands.saturating_mul(plane_bytes);
            let accumulator = if use_f64 {
                numeric_fold_bytes::<f64>(method, nb, total_px, scene_i + 1)
            } else {
                numeric_fold_bytes::<f32>(method, nb, total_px, scene_i + 1)
            };
            lease.try_grow_to(
                accumulator
                    .saturating_add(scene_credit)
                    .saturating_add(score_credit) as u64,
            )?;
            usize::MAX
        } else if method == Selection::First && use_f64 {
            MAX_FIRST_F64_WORKING_BYTES
        } else {
            MAX_MEDIAN_BUFFER_BYTES
        };
        preflight_mosaic_scene_working_budget(
            method,
            planned_nb,
            total_px,
            use_f64,
            false,
            stats_cap,
            "max_size, width, height, or band count",
        )?;
        let stats_req = BboxRenderRequest::new(
            eff_bbox,
            out_w,
            out_h,
            &bands,
            if use_f64 {
                OutputFormat::RawF64
            } else {
                OutputFormat::RawF32
            },
        )
        .dst_crs(&dst_crs)
        .resample(opts.resample)
        .return_mask(true)
        .unscale(opts.unscale);
        let Some(RenderedFoldScene {
            alpha: _,
            raw,
            score_raw,
            last_band_scores,
        }) = tracker.observe_render(
            render_scene_with_prepaid_score_raw(
                tiler,
                opts.expr_raw.is_some(),
                method,
                data_bands,
                &cogs,
                &stats_req,
                opts.nodata,
                false,
                (scene_credit as u64, score_credit as u64),
            )
            .await,
            scene,
            true,
        )?
        else {
            continue;
        };
        let meta = SceneFoldMeta::for_scene(
            &cogs,
            &bands,
            sample_type,
            opts.resample,
            opts.unscale,
            opts.nodata,
        );
        if !fold_state.push_raw(
            bands.output_bands().max(1),
            &RawSceneFoldParams {
                working_limit: stats_cap,
                raw: &raw,
                score_raw: score_raw.as_deref(),
                last_band_scores: last_band_scores.as_ref(),
                n_px: total_px,
                method,
                meta,
                quality_expr: opts.quality_expr,
                limit_hint: "max_size, width, height, or band count",
            },
        )? {
            continue;
        }
        tracker.used_assets.extend(scene.iter().cloned());
        if fold_state.is_done() {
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
    let eff_opts = with_mosaic_hist_dtype(stats_opts, first_sample_type, method, opts);
    let key_desc = |bi: usize| mosaic_band_key_desc(method, &selected_bidx, &band_descs, bi);
    let empty_nb = if method == Selection::Count {
        1
    } else if method.by_last_band() {
        selected_bidx.len().saturating_sub(1).max(1)
    } else {
        selected_bidx.len().max(1)
    };
    let json = if use_f64 {
        let Selected {
            bands: out_nb,
            values: combined,
        } = fold_state.finish_f64(empty_nb, total_px, f64::NAN);
        finalize_mosaic_stats_planes(
            &combined,
            out_nb,
            total_px,
            eff_bbox,
            out_w as usize,
            out_h as usize,
            poly_mask,
            &eff_opts,
            &key_desc,
            compute_f64_band_stats,
        )?
    } else {
        let Selected {
            bands: out_nb,
            values: combined,
        } = fold_state.finish_f32_cpu(empty_nb, total_px, f32::NAN);
        finalize_mosaic_stats_planes(
            &combined,
            out_nb,
            total_px,
            eff_bbox,
            out_w as usize,
            out_h as usize,
            poly_mask,
            &eff_opts,
            &key_desc,
            compute_f32_band_stats,
        )?
    };
    Ok((json, used_assets, failed_assets))
}

#[allow(clippy::too_many_arguments)]
fn finalize_mosaic_stats_planes<T: cogzilla_zonal::Sample>(
    combined: &[T],
    out_nb: usize,
    total_px: usize,
    eff_bbox: [f64; 4],
    out_w: usize,
    out_h: usize,
    poly_mask: Option<&PolygonMask>,
    eff_opts: &StatsOptions,
    key_desc: &impl Fn(usize) -> (String, String),
    compute_band: fn(&[T], &str, &StatsOptions) -> Value,
) -> Result<Value, TilerError> {
    if let Some(mask) = poly_mask {
        let keys_descs: Vec<(String, String)> = (0..out_nb).map(key_desc).collect();
        let plane_refs: Vec<(&str, &str, &[T])> = keys_descs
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
        return Ok(compute_exact_grid_polygon_stats_in_crs(
            &plane_refs,
            eff_bbox,
            eff_opts.dst_crs.as_ref().unwrap_or(&CrsModel::WGS84),
            out_w,
            out_h,
            mask,
            eff_opts,
        )?);
    }
    let mut out = Map::new();
    for bi in 0..out_nb {
        let plane = &combined[bi * total_px..(bi + 1) * total_px];
        let (key, desc) = key_desc(bi);
        out.insert(key, compute_band(plane, &desc, eff_opts));
    }
    Ok(Value::Object(out))
}

type ResolvedMosaicStatsBands = (Vec<u16>, Vec<String>, Option<RenderStyle>);

fn resolve_mosaic_stats_bands(
    cogs: &[Arc<OpenedCog>],
    data_bands: DefaultBands,
    sample_type: SampleType,
    opts: &MosaicStatsOpts<'_>,
    build_expr_bands: &impl Fn(DefaultBands, SampleType) -> Result<RenderStyle, TilerError>,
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
        data_bands.iter().collect()
    } else {
        for &b in opts.bidx {
            if b == 0 || b > data_bands.source_count() {
                return Err(TilerError::band_out_of_range(
                    usize::from(b),
                    usize::from(data_bands.source_count()),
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

/// `stats_opts` with the histogram dtype the mosaic output implies, unless the caller set one.
fn with_mosaic_hist_dtype(
    stats_opts: &StatsOptions,
    first_sample_type: Option<SampleType>,
    method: Selection,
    opts: &MosaicStatsOpts<'_>,
) -> StatsOptions {
    let mut eff_opts = stats_opts.clone();
    if eff_opts.hist_dtype.is_none()
        && let Some(st) = first_sample_type
    {
        let band_dtype = cogzilla_zonal::hist_dtype_for(st, opts.unscale);
        eff_opts.hist_dtype = Some(if method == Selection::Count {
            HistDtype::Float64
        } else if let Some(expr) = opts.expr_raw {
            crate::statistics::expression_hist_dtype(expr, band_dtype)
        } else {
            band_dtype
        });
    }
    eff_opts
}

/// JSON key and description of output band `bi`; `count` always has the single band `b1`.
fn mosaic_band_key_desc(
    method: Selection,
    selected_bidx: &[u16],
    band_descs: &[String],
    bi: usize,
) -> (String, String) {
    if method == Selection::Count {
        return ("b1".to_string(), "count".to_string());
    }
    let key = format!(
        "b{}",
        selected_bidx.get(bi).copied().unwrap_or((bi + 1) as u16)
    );
    let desc = band_descs.get(bi).cloned().unwrap_or_else(|| key.clone());
    (key, desc)
}

fn build_empty_mosaic_stats_json(
    selected_bidx: &[u16],
    band_descs: &[String],
    first_sample_type: Option<SampleType>,
    method: Selection,
    opts: &MosaicStatsOpts<'_>,
    stats_opts: &StatsOptions,
    geom_kind: Option<cogzilla_zonal::GeomKind>,
) -> Value {
    let out_nb = if method == Selection::Count {
        1
    } else if method.by_last_band() {
        selected_bidx.len().saturating_sub(1).max(1)
    } else {
        selected_bidx.len().max(1)
    };
    let eff_opts = with_mosaic_hist_dtype(stats_opts, first_sample_type, method, opts);
    let mut out = Map::with_capacity(out_nb);
    for bi in 0..out_nb {
        let (key, desc) = mosaic_band_key_desc(method, selected_bidx, band_descs, bi);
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
///
/// Also returns failed schema-probe assets when probe failures forced fallback metadata
/// (empty when a probe succeeded or no probes failed).
pub async fn compute_mosaic_empty_polygon_stats_with_failures<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    mosaic: &crate::mosaic::catalog_ops::ResolvedMosaic,
    params: &crate::mosaic::catalog_ops::CatalogFilterParams,
    mask: &PolygonMask,
    opts: &MosaicStatsOpts<'_>,
    stats_opts: &StatsOptions,
    build_expr_bands: impl Fn(DefaultBands, SampleType) -> Result<RenderStyle, TilerError>,
) -> Result<(Value, Vec<String>, Vec<String>), TilerError> {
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
    let probe = crate::work::current_cancel_probe();
    for scene in grouped.iter().take(8) {
        probe.check()?;
        let Some(cogs) =
            try_open_scene_cogs(&tiler.store, scene, opts.nodata, &mut tracker, None).await?
        else {
            continue;
        };
        let (data_bands, sample_type) = scene_default_bands_and_dtype(&cogs);
        let (selected_bidx, band_descs, _) =
            resolve_mosaic_stats_bands(&cogs, data_bands, sample_type, opts, &build_expr_bands)?;
        probed = Some((selected_bidx, band_descs, sample_type));
        break;
    }

    let (selected_bidx, band_descs, first_sample_type, fallback_failed) = match probed {
        Some((b, d, st)) => (b, d, Some(st), Vec::new()),
        None => {
            let (bidx, descs) = if let Some(expr) = opts.orig_expr_raw.or(opts.expr_raw) {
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
                (bidx, descs)
            } else if !opts.bidx.is_empty() {
                let descs = opts.bidx.iter().map(|b| format!("b{b}")).collect();
                (opts.bidx.to_vec(), descs)
            } else if !opts.assets.is_empty() {
                let bidx = (1..=opts.assets.len() as u16).collect();
                (bidx, opts.assets.to_vec())
            } else {
                (vec![1], vec!["b1".to_string()])
            };
            (bidx, descs, None, tracker.failed_assets)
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
        fallback_failed,
    ))
}

#[cfg(test)]
mod tests;
