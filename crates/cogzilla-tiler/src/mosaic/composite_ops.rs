//! Mosaic bbox compositing and folded zonal/global statistics helpers.

use std::sync::Arc;

use bytes::{Bytes, BytesMut};
use cogzilla_catalog::pixel_selection::{Fold, Selected, Selection};
use cogzilla_io::{CogStore, OpenedCog};
use cogzilla_kernel::{ColorFormula, ColormapName, CustomColormap, OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_zonal::histogram::HistDtype;
use cogzilla_zonal::{
    PolygonMask, StatsOptions, compute_exact_grid_polygon_stats, compute_f32_band_stats,
};
use serde_json::{Map, Value};

use crate::cog::{BandRequest, TilerContext};
use crate::encode::encode_rgba_output;
use crate::error::{TilerError, asset_fetch_error};
use crate::mosaic::engine::catalog_err_to_tiler;
use crate::mosaic::gpu::FoldGpuExt;
use crate::mosaic::render_ops::{
    MAX_MEDIAN_BUFFER_BYTES, default_raw_band_count, open_scene_cogs, reads_whole_numbers,
    render_scene_crs_bbox, scene_data_bands_and_dtype,
};
use crate::zonal_ext::compute_native_exact_mosaic_fold_stats;

const GEOTIFF_CONTENT_TYPE: &str = "image/tiff; application=geotiff";

/// Request options for [`render_mosaic_scenes_bbox_composite`].
pub struct MosaicBboxCompositeOpts<'a> {
    pub pixel_selection: Selection,
    pub nodata: Option<f32>,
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
pub struct MosaicStatsOpts<'a> {
    pub pixel_selection: Selection,
    pub nodata: Option<f32>,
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

fn resolve_query_dims_f64(
    default_w: f64,
    default_h: f64,
    q_w: Option<u32>,
    q_h: Option<u32>,
) -> (u32, u32) {
    match (q_w, q_h) {
        (Some(w), Some(h)) => (w.clamp(1, 4096), h.clamp(1, 4096)),
        (Some(w), None) => {
            let w = w.clamp(1, 4096);
            let h = ((w as f64 * (default_h / default_w.max(1e-9))).round() as u32)
                .clamp(1, 4096);
            (w, h)
        }
        (None, Some(h)) => {
            let h = h.clamp(1, 4096);
            let w = ((h as f64 * (default_w / default_h.max(1e-9))).round() as u32)
                .clamp(1, 4096);
            (w, h)
        }
        (None, None) => (
            default_w.round().clamp(1.0, 4096.0) as u32,
            default_h.round().clamp(1.0, 4096.0) as u32,
        ),
    }
}

/// Composite up to 64 intersecting MosaicJSON or catalog scenes for `/mosaicjson/{bbox,feature}`,
/// `/mosaic/{name}/{bbox,feature}`, and non-WebMercator tiles.
#[allow(clippy::too_many_arguments)]
pub async fn render_mosaic_scenes_bbox_composite(
    tiler: &TilerContext<CogStore>,
    scenes: &[Vec<String>],
    bbox: [f64; 4],
    dst_crs: &CrsModel,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&PolygonMask>,
    opts: &MosaicBboxCompositeOpts<'_>,
    fmt: OutputFormat,
    ct: &'static str,
    build_bands: impl Fn(u16, SampleType) -> Result<BandRequest, TilerError>,
    resolve_scene_fmt: impl Fn(&OpenedCog, &BandRequest, SampleType) -> OutputFormat,
    apply_unscale: impl Fn(&mut BandRequest, &[Arc<OpenedCog>]),
    resolve_lut: impl Fn(&OpenedCog, &BandRequest) -> Result<Option<CustomColormap>, TilerError>,
    resolve_resample: impl Fn(&OpenedCog) -> ResampleMode,
    paint_fn: impl Fn(Selected, usize, &BandRequest, Option<&CustomColormap>) -> Result<Vec<u8>, TilerError>,
    wrap_output: impl Fn(Bytes, OutputFormat, bool) -> Bytes,
) -> Result<(Bytes, Vec<String>), TilerError> {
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
    let mut first_bands: Option<BandRequest> = None;
    let mut first_lut: Option<CustomColormap> = None;
    let mut acc_rgba: Option<Vec<u8>> = None;
    let mut fold: Option<Fold> = None;
    let mut taken = 0usize;
    let mut opaque_count = 0usize;
    let mut any_ok = false;
    let mut last_err: Option<TilerError> = None;
    let mut used_assets: Vec<String> = Vec::new();

    for (scene_i, scene) in scenes.iter().enumerate() {
        if scene_i > 0 {
            tokio::task::consume_budget().await;
        }
        let cogs = match open_scene_cogs(&tiler.store, scene, opts.nodata).await {
            Ok(c) => c,
            Err(e) if e.is_fatal() => return Err(e),
            Err(e) => {
                last_err = Some(e);
                continue;
            }
        };
        let (data_bands, sample_type) = scene_data_bands_and_dtype(&cogs);
        let mut bands = build_bands(data_bands, sample_type)?;
        let scene_fmt = *eff_fmt.get_or_insert_with(|| resolve_scene_fmt(&cogs[0], &bands, sample_type));
        let is_f32_out = matches!(scene_fmt, OutputFormat::RawF32 | OutputFormat::Npy);
        if !is_f32_out {
            match bands {
                BandRequest::MultiBand { ref bands_1based }
                    if !(method.by_last_band() && matches!(bands_1based.len(), 2 | 4)) =>
                {
                    return Err(TilerError::BadRequest(
                        "multi-band bidx (2 or 4..=15 bands) is only supported for .tif, .npy, or .f32 output"
                            .into(),
                    ));
                }
                BandRequest::CustomExprMulti { ref progs }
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
        if method.by_last_band()
            && opts.bidx_empty
            && !opts.has_expr
            && !opts.has_algorithm
            && data_bands >= 2
            && matches!(bands, BandRequest::Single { .. } | BandRequest::Rgb { .. })
        {
            bands = BandRequest::MultiBand {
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
                tiler, &cogs, bbox, dst_crs, out_w, out_h, poly_mask, &bands, resample,
                scene_fmt, opts.nodata, custom_lut.as_ref(), opts.color_formula, opts.return_mask, opts.unscale,
            ).await?;
            return Ok((wrap_output(d, scene_fmt, true), scene.clone()));
        }
        if is_f32_out || method != Selection::First {
            let raw = match render_scene_crs_bbox(
                tiler, &cogs, bbox, dst_crs, out_w, out_h, poly_mask, &bands, resample,
                OutputFormat::RawF32, opts.nodata, None, None, opts.return_mask, opts.unscale,
            ).await {
                Ok(b) => b,
                Err(TilerError::NotFound(_)) => continue,
                Err(e) => return Err(e),
            };
            any_ok = true;
            if total_px == 0 || raw.len() % (total_px * 4) != 0 {
                continue;
            }
            let nb = raw.len() / (total_px * 4);
            if nb == 0 {
                continue;
            }
            let fold = match &mut fold {
                Some(f) => f,
                None => {
                    if method.by_last_band() && nb < 2 {
                        return Err(TilerError::BadRequest(
                            "pixel_selection by the last band needs at least two bands".into(),
                        ));
                    }
                    Fold::<f32>::check_working_limit(
                        method,
                        nb,
                        total_px,
                        MAX_MEDIAN_BUFFER_BYTES,
                        "width, height, or band count",
                    )
                    .map_err(catalog_err_to_tiler)?;
                    let integer = reads_whole_numbers(opts.unscale, &bands, sample_type);
                    let absent = opts.nodata.or(cogs[0].index.nodata).unwrap_or(0.0);
                    fold.insert(
                        Fold::new(method, nb, total_px, integer)
                            .absent_as(absent)
                            .with_quality_expr(opts.quality_expr)
                            .map_err(catalog_err_to_tiler)?,
                    )
                }
            };
            if fold.bands() != nb {
                continue;
            }
            taken += 1;
            Fold::<f32>::check_held_limit(
                method,
                taken,
                nb,
                total_px,
                MAX_MEDIAN_BUFFER_BYTES,
                "width, height, or band count",
            )
            .map_err(catalog_err_to_tiler)?;
            fold.add_le_bytes(&raw);
            used_assets.extend(scene.iter().cloned());
            if fold.is_done() {
                break;
            }
            continue;
        }
        let raw = match render_scene_crs_bbox(
            tiler, &cogs, bbox, dst_crs, out_w, out_h, poly_mask, &bands, resample,
            OutputFormat::RawRgba, opts.nodata, custom_lut.as_ref(), opts.color_formula, true, opts.unscale,
        ).await {
            Ok(b) => b,
            Err(TilerError::NotFound(_)) => continue,
            Err(e) => return Err(e),
        };
        any_ok = true;
        used_assets.extend(scene.iter().cloned());
        if raw.len() != total_px * 4 {
            continue;
        }
        let acc = acc_rgba.get_or_insert_with(|| vec![0u8; total_px * 4]);
        for i in 0..total_px {
            let off = i * 4;
            if acc[off + 3] == 0 && raw[off + 3] > 0 {
                acc[off..off + 4].copy_from_slice(&raw[off..off + 4]);
                if raw[off + 3] == 255 {
                    opaque_count += 1;
                }
            }
        }
        if opaque_count >= total_px {
            break;
        }
    }
    if !any_ok {
        return Err(last_err.unwrap_or_else(|| {
            TilerError::NotFound("no readable mosaic scenes intersect requested bounds".into())
        }));
    }
    let final_fmt = eff_fmt.unwrap_or(fmt);
    if matches!(final_fmt, OutputFormat::RawF32 | OutputFormat::Npy) || method != Selection::First {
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
        if matches!(final_fmt, OutputFormat::RawF32 | OutputFormat::Npy) {
            let mut raw_buf = BytesMut::with_capacity(combined.len() * 4);
            for v in combined {
                raw_buf.extend_from_slice(&v.to_le_bytes());
            }
            let raw = raw_buf.freeze();
            if matches!(final_fmt, OutputFormat::Npy) && ct != GEOTIFF_CONTENT_TYPE {
                return Ok((
                    cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(
                        raw,
                        out_nb,
                        out_h,
                        out_w,
                        opts.return_mask,
                    ),
                    used_assets,
                ));
            }
            return Ok((wrap_output(raw, final_fmt, true), used_assets));
        }
        let fallback_bands = BandRequest::Single {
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
        let data = encode_rgba_output(
            out_w as usize,
            out_h as usize,
            &rgba,
            final_fmt,
            opts.return_mask,
        );
        return Ok((wrap_output(data, final_fmt, false), used_assets));
    }
    let acc = acc_rgba.unwrap_or_else(|| vec![0u8; total_px * 4]);
    #[cfg(feature = "gpu")]
    let data = if let Some(gpu) = tiler.accelerated() {
        gpu.encode_rgba_output(out_w as usize, out_h as usize, &acc, final_fmt, opts.return_mask)
    } else {
        encode_rgba_output(out_w as usize, out_h as usize, &acc, final_fmt, opts.return_mask)
    };
    #[cfg(not(feature = "gpu"))]
    let data = encode_rgba_output(out_w as usize, out_h as usize, &acc, final_fmt, opts.return_mask);
    Ok((wrap_output(data, final_fmt, false), used_assets))
}

/// Compute statistics over a mosaicked set of assets folded through [`Fold`]
/// (honouring all 9 `pixel_selection` methods, `bidx`, `unscale`, `nodata`, `width`/`height`,
/// `max_size`, and optional `poly_mask`), returning `(stats_json, used_assets)`.
#[allow(clippy::too_many_arguments)]
pub async fn compute_mosaic_scenes_statistics_with_fold(
    tiler: &TilerContext<CogStore>,
    scenes: &[Vec<String>],
    wgs_bbox: [f64; 4],
    poly_mask: Option<&PolygonMask>,
    opts: &MosaicStatsOpts<'_>,
    stats_opts: &StatsOptions,
    build_expr_bands: impl Fn(u16, SampleType) -> Result<BandRequest, TilerError>,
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
                .store
                .open_uri(u)
                .await
                .map(|c| tiler.store.with_nodata(&c, opts.nodata))
            {
                Ok(c) => opened.push((u.clone(), c)),
                Err(e) if e.is_fatal() => return Err(TilerError::Io(e)),
                Err(e) => open_err = Some(asset_fetch_error(u, e)),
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
            mask,
            opts.max_size,
            opts.unscale,
            opts.nodata,
            method,
            opts.quality_expr,
            MAX_MEDIAN_BUFFER_BYTES,
            &exact_opts,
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
    let mut expr_bands_tmpl: Option<BandRequest> = None;
    let mut fold: Option<Fold> = None;
    let mut taken = 0usize;
    let mut any_ok = false;
    let mut last_err: Option<TilerError> = None;
    let mut used_assets: Vec<String> = Vec::new();

    for (scene_i, scene) in scenes.iter().enumerate() {
        if scene_i > 0 {
            tokio::task::consume_budget().await;
        }
        let cogs = match open_scene_cogs(&tiler.store, scene, opts.nodata).await {
            Ok(c) => c,
            Err(e) if e.is_fatal() => return Err(e),
            Err(e) => {
                last_err = Some(e);
                continue;
            }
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
                if opts.expr_raw.is_some() {
                    let req = build_expr_bands(data_bands, sample_type)?;
                    let out_count = req.output_bands();
                    selected_bidx = (1..=out_count as u16).collect();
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
                    band_descs = (0..out_count)
                        .map(|i| {
                            raw_parts
                                .get(i)
                                .cloned()
                                .unwrap_or_else(|| format!("b{}", i + 1))
                        })
                        .collect();
                    expr_bands_tmpl = Some(req);
                } else {
                    selected_bidx = if opts.bidx.is_empty() {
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
                    band_descs = if cogs.len() > 1 {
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
                }
                dims
            }
        };
        let total_px = (out_w as usize).saturating_mul(out_h as usize);
        let bands = expr_bands_tmpl
            .clone()
            .unwrap_or_else(|| BandRequest::MultiBand {
                bands_1based: selected_bidx.clone(),
            });
        let raw = match render_scene_crs_bbox(
            tiler, &cogs, eff_bbox, &dst_crs, out_w, out_h, None, &bands, opts.resample,
            OutputFormat::RawF32, opts.nodata, None, None, true, opts.unscale,
        ).await {
            Ok(b) => b,
            Err(TilerError::NotFound(_)) => continue,
            Err(e) => return Err(e),
        };
        any_ok = true;
        if total_px == 0 || raw.len() % (total_px * 4) != 0 {
            continue;
        }
        let nb = raw.len() / (total_px * 4);
        if nb == 0 {
            continue;
        }
        let fold = match &mut fold {
            Some(f) => f,
            None => {
                if method.by_last_band() && nb < 2 {
                    return Err(TilerError::BadRequest(
                        "pixel_selection by the last band needs at least two bands".into(),
                    ));
                }
                Fold::<f32>::check_working_limit(
                    method,
                    nb,
                    total_px,
                    MAX_MEDIAN_BUFFER_BYTES,
                    "max_size, width, height, or band count",
                )
                .map_err(catalog_err_to_tiler)?;
                let integer = reads_whole_numbers(opts.unscale, &bands, sample_type);
                let absent = opts.nodata.or(cogs[0].index.nodata).unwrap_or(0.0);
                fold.insert(
                    Fold::new(method, nb, total_px, integer)
                        .absent_as(absent)
                        .with_quality_expr(opts.quality_expr)
                        .map_err(catalog_err_to_tiler)?,
                )
            }
        };
        if fold.bands() != nb {
            continue;
        }
        taken += 1;
        Fold::<f32>::check_held_limit(
            method,
            taken,
            nb,
            total_px,
            MAX_MEDIAN_BUFFER_BYTES,
            "max_size, width, height, or band count",
        )
        .map_err(catalog_err_to_tiler)?;
        fold.add_le_bytes(&raw);
        used_assets.extend(scene.iter().cloned());
        if fold.is_done() {
            break;
        }
    }

    if !any_ok {
        return Err(last_err.unwrap_or_else(|| {
            TilerError::NotFound("no readable mosaic scenes intersect requested bounds".into())
        }));
    }

    let (out_w, out_h) = out_dims.unwrap_or((1, 1));
    let total_px = (out_w as usize).saturating_mul(out_h as usize);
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
