//! COG and polygon-masked band statistics computation (CPU + GPU fast paths).

mod cpu;
mod expr;
#[doc(hidden)]
pub mod options;
mod resampled;
mod tiles;

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode};
use cogzilla_rt::WorkingMemorySite;
use cogzilla_tiff::PlanarConfig;
use cogzilla_zonal::{HistDtype, PolygonMask, PolygonMaskCrsExt, StatsOptions};

use crate::band_stats::compute_f32_band_stats_with_context;
use crate::bbox::{
    BboxRenderRequest, BboxStatsRequest, render_bbox_stats_in_crs, render_bbox_with_request,
};
use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;
use crate::geo::native_bbox_dims_in_crs;
use crate::plan::RenderStyle;
use crate::work::{
    acquire_lease_checked, exact_coverage_burn_bytes, exact_grid_stats_bytes,
    ifd_decoded_blocks_bytes,
};

use self::cpu::{CpuStatsParams, compute_statistics_checked};
use self::resampled::{ResampledStatsParams, compute_resampled_statistics};
use self::tiles::StatsTiles;

/// Render the input union once on the same grid as the expression outputs.
/// Testing outputs instead would mask siblings on e.g. division by zero.
pub(crate) async fn expression_grid_mask<
    F: std::future::Future<Output = Result<Bytes, TilerError>>,
>(
    exprs: &[(String, crate::ExprProgram)],
    pixels: usize,
    render: impl FnOnce(RenderStyle) -> F,
) -> Result<Option<Vec<bool>>, TilerError> {
    if exprs.len() < 2 {
        return Ok(None);
    }
    let bands_1based = crate::zonal_native::needed_expr_bands(exprs);
    let count = bands_1based.len();
    if count == 0 || pixels == 0 {
        return Ok(None);
    }
    let raw = match render(RenderStyle::MultiBand { bands_1based }).await {
        Ok(raw) => raw,
        Err(TilerError::NotFound(_)) => return Ok(Some(vec![false; pixels])),
        Err(e) => return Err(e),
    };
    if raw.len() / 4 / pixels < count {
        return Err(TilerError::Internal("short expression input grid".into()));
    }
    let mut valid = vec![true; pixels];
    for plane in raw.chunks_exact(pixels * 4).take(count) {
        for (ok, sample) in valid.iter_mut().zip(plane.as_chunks::<4>().0) {
            *ok &= f32::from_le_bytes(*sample).is_finite();
        }
    }
    Ok(Some(valid))
}

pub(crate) fn mask_grid_values(values: &mut [f32], valid: Option<&[bool]>) {
    if let Some(valid) = valid {
        for (v, &ok) in values.iter_mut().zip(valid) {
            if !ok {
                *v = f32::NAN;
            }
        }
    }
}

/// Use original geometry coordinates when available. A WGS84 envelope
/// can be larger than the transformed polygon, especially between UTM zones.
pub fn polygon_grid_bbox(
    mask: &PolygonMask,
    mut wgs: [f64; 4],
    dst: &cogzilla_proj::CrsModel,
) -> Result<[f64; 4], TilerError> {
    if let Some(b) = mask.densified_bbox_in_crs(dst)
        && b[0] < b[2]
        && b[1] < b[3]
    {
        return Ok(b);
    }
    if dst.is_wgs84_degrees() {
        return Ok(wgs);
    }
    crate::geo::pad_degenerate_wgs84_bbox(&mut wgs);
    crate::geo::reproject_wgs84_bounds(wgs, dst)
}

/// Returns `true` when `scale` or `offset` cannot be represented without precision loss in `f32`,
/// requiring the exact `f64` CPU statistics path instead of `f32` GPU/CPU fast paths.
#[inline]
pub(crate) fn scale_offset_needs_f64(scale: f64, offset: f64) -> bool {
    scale != f64::from(scale as f32) || offset != f64::from(offset as f32)
}

/// Whether unscaling 0-based band `b0` of `cog` needs `f64` (see [`scale_offset_needs_f64`]).
#[inline]
pub(crate) fn band_unscale_needs_f64(cog: &OpenedCog, b0: usize) -> bool {
    scale_offset_needs_f64(cog.index.band_scale_f64(b0), cog.index.band_offset_f64(b0))
}

/// The default histogram edge type for a band of `sample_type`. Values kept in `f64` because
/// `f32` cannot hold the scale/offset (`f64_unscale`) take the edges of `f64` samples.
#[inline]
pub(crate) fn band_hist_dtype(
    sample_type: cogzilla_raster::SampleType,
    unscale: bool,
    f64_unscale: bool,
) -> HistDtype {
    let st = if f64_unscale {
        cogzilla_raster::SampleType::Float64
    } else {
        sample_type
    };
    cogzilla_zonal::hist_dtype_for(st, unscale)
}

/// Estimate peak transient working memory (bytes) for `PolygonMask::rasterize_all_touched_bits`:
/// `N` bytes bool mask + (`24*N + 8*H` bytes exact-coverage & scanline scratch when polygons are
/// present, or `N.div_ceil(8)` packed bitset words while `bools` is live).
pub(crate) fn estimate_all_touched_burn_bytes(
    w: usize,
    h: usize,
    has_polygons: bool,
) -> Option<u64> {
    let n = cogzilla_rt::checked_working_bytes(&[w, h])?;
    if has_polygons {
        n.checked_add(exact_coverage_burn_bytes(w, h)?)
    } else {
        n.checked_add(n.div_ceil(8))
    }
}

/// TiTiler-compatible `/cog/statistics` computed from the finest overview whose target window
/// fits within `max_size` (for `POST /statistics` with a polygon, sized to the polygon's pixel
/// window rather than the whole raster so small polygons sample at full native resolution).
/// Zero disables the size limit. Explicit output dimensions still take precedence, and
/// native reads are subject to the same block and working-memory limits as sampled reads.
pub async fn compute_statistics_with_options<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &Arc<OpenedCog>,
    max_size: u32,
    poly_mask: Option<&PolygonMask>,
    unscale: bool,
    nodata_override: Option<f64>,
    opts: &StatsOptions,
) -> Result<serde_json::Value, TilerError> {
    compute_statistics_with_options_and_ortho(
        engine,
        cog,
        max_size,
        poly_mask,
        unscale,
        nodata_override,
        opts,
        &crate::ortho::OrthoOptions::default(),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn compute_statistics_with_options_and_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &Arc<OpenedCog>,
    max_size: u32,
    poly_mask: Option<&PolygonMask>,
    unscale: bool,
    nodata_override: Option<f64>,
    opts: &StatsOptions,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<serde_json::Value, TilerError> {
    compute_cog_stack_statistics(
        engine,
        std::slice::from_ref(cog),
        max_size,
        poly_mask,
        unscale,
        nodata_override,
        opts,
        ortho,
    )
    .await
}

/// Each URL in a stack contributes its first band. Plain statistics retain each
/// source's native grid and precision. Expressions need a shared render grid.
#[allow(clippy::too_many_arguments)]
pub async fn compute_cog_stack_statistics<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    max_size: u32,
    poly_mask: Option<&PolygonMask>,
    unscale: bool,
    nodata_override: Option<f64>,
    opts: &StatsOptions,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<serde_json::Value, TilerError> {
    let cog = cogs
        .first()
        .ok_or_else(|| TilerError::BadRequest("statistics requires a COG".into()))?;
    let count = if cogs.len() == 1 {
        cog.index.full_res().samples_per_pixel
    } else {
        u16::try_from(cogs.len()).map_err(|_| TilerError::BadRequest("too many COGs".into()))?
    };
    if let Some(ref bidx) = opts.bidx {
        for &b in bidx {
            if b == 0 || b > count {
                return Err(TilerError::band_out_of_range(
                    usize::from(b),
                    usize::from(count),
                ));
            }
        }
    }
    if let Some(ref exprs) = opts.expressions {
        for (_, prog) in exprs {
            for b in crate::ExprProgram::used_bands_of(prog) {
                if b == 0 || b > count {
                    return Err(TilerError::BadRequest(format!(
                        "expression references band {b} out of range (dataset has {count} bands)"
                    )));
                }
            }
        }
    }
    if cogs.len() > 1 && opts.expressions.is_none() {
        let selected = select_non_alpha_bands(&opts.bidx, count, &[]);
        let local = StatsOptions {
            bidx: Some(vec![1]),
            ..opts.clone()
        };
        let mut out = serde_json::Map::new();
        for b in selected {
            let source = &cogs[usize::from(b - 1)];
            let mut result = compute_on_grid(
                engine,
                std::slice::from_ref(source),
                max_size,
                poly_mask,
                unscale,
                nodata_override,
                &local,
                ortho,
            )
            .await?;
            let key = format!("b{b}");
            let mut stats = result["b1"].take();
            if source
                .index
                .band_descriptions
                .first()
                .is_none_or(String::is_empty)
            {
                stats["description"] = key.clone().into();
            }
            out.insert(key, stats);
        }
        return Ok(serde_json::Value::Object(out));
    }
    compute_on_grid(
        engine,
        cogs,
        max_size,
        poly_mask,
        unscale,
        nodata_override,
        opts,
        ortho,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn compute_on_grid<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    max_size: u32,
    poly_mask: Option<&PolygonMask>,
    unscale: bool,
    nodata_override: Option<f64>,
    opts: &StatsOptions,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<serde_json::Value, TilerError> {
    let cog = &cogs[0];
    const MAX_STATS_BLOCKS: usize = 512;
    const MAX_STATS_MASK_TILES: usize = 65_536;
    let crs = if poly_mask.is_none() && !cog.index.is_georeferenced() {
        cogzilla_proj::CrsModel::WGS84
    } else {
        engine.get_or_build_crs(cog)?
    };
    let rpc_ctx = if poly_mask.is_some() {
        crate::ortho::resolve_cog_rpc(cog, ortho)?
    } else {
        None
    };
    if let Some(pm) = poly_mask {
        let coverage = crate::CoverageModel::for_statistics(opts);
        if cogs.len() == 1
            && rpc_ctx.is_none()
            && (opts.dst_crs.is_none() || pm.is_empty())
            && (pm.is_empty() || coverage == crate::CoverageModel::ExactAreaFraction)
            && let Some(exact) = crate::zonal_native::compute_native_exact_polygon_stats(
                engine,
                cog,
                &crs,
                pm,
                max_size,
                unscale,
                nodata_override,
                opts,
            )
            .await?
        {
            return Ok(exact);
        }
        let full = cog.index.full_res();
        let count = full.samples_per_pixel;
        // Pad degenerate zero-span axes (e.g. Point or axis-aligned LineString) by half a source pixel.
        let mut eff_bbox = pm.bbox;
        if (eff_bbox[2] - eff_bbox[0]).abs() < 1e-12 || (eff_bbox[3] - eff_bbox[1]).abs() < 1e-12 {
            let cx = 0.5 * (eff_bbox[0] + eff_bbox[2]);
            let cy = 0.5 * (eff_bbox[1] + eff_bbox[3]);
            let (dlon, dlat) = if let Some(ref resolved) = rpc_ctx {
                let (rx0, ry0) = resolved.model.nominal_deg_per_px();
                (rx0.max(1e-6), ry0.max(1e-6))
            } else if let Some(crs_to_px) = full.pixel_to_crs.invert() {
                let (sx, sy) = crs.from_lonlat_deg(cx, cy);
                let (col, row) = crs_to_px.forward(sx, sy);
                let (sx1, sy1) = full.pixel_to_crs.forward(col + 1.0, row + 1.0);
                let (lo1, la1) = crs.to_lonlat_deg(sx1, sy1);
                ((lo1 - cx).abs().max(1e-6), (la1 - cy).abs().max(1e-6))
            } else {
                (1e-5, 1e-5)
            };
            if (eff_bbox[2] - eff_bbox[0]).abs() < 1e-12 {
                eff_bbox[0] = cx - 0.5 * dlon;
                eff_bbox[2] = cx + 0.5 * dlon;
            }
            if (eff_bbox[3] - eff_bbox[1]).abs() < 1e-12 {
                eff_bbox[1] = cy - 0.5 * dlat;
                eff_bbox[3] = cy + 0.5 * dlat;
            }
        }
        let wgs_bbox = eff_bbox;
        let wgs = cogzilla_proj::CrsModel::WGS84;
        let dst = opts.dst_crs.as_ref().unwrap_or(&wgs);
        eff_bbox = polygon_grid_bbox(pm, wgs_bbox, dst)?;
        let (nat_w, nat_h) = if let Some(ref resolved) = rpc_ctx {
            let (rx0, ry0) = resolved.model.nominal_deg_per_px();
            let dx = (wgs_bbox[2] - wgs_bbox[0]).abs();
            let dy = (wgs_bbox[3] - wgs_bbox[1]).abs();
            (
                (dx / rx0.max(1e-12)).round().clamp(1.0, 4096.0) as u32,
                (dy / ry0.max(1e-12)).round().clamp(1.0, 4096.0) as u32,
            )
        } else {
            native_bbox_dims_in_crs(full, &crs, dst, wgs_bbox, eff_bbox)
        };
        let (out_w, out_h) = match (opts.width, opts.height) {
            (Some(w), Some(h)) => (w.clamp(1, 4096), h.clamp(1, 4096)),
            (Some(w), None) => {
                let w = w.clamp(1, 4096);
                let h = ((nat_h as f64 / nat_w.max(1) as f64) * w as f64)
                    .ceil()
                    .clamp(1.0, 4096.0) as u32;
                (w, h)
            }
            (None, Some(h)) => {
                let h = h.clamp(1, 4096);
                let w = ((nat_w as f64 / nat_h.max(1) as f64) * h as f64)
                    .ceil()
                    .clamp(1.0, 4096.0) as u32;
                (w, h)
            }
            (None, None) => {
                let cap = if opts.max_size_explicit {
                    crate::MaxSize::from_raw(max_size).capped(4096)
                } else {
                    4096
                };
                crate::plan::dims::max_size_dims(nat_w, nat_h, cap)
            }
        };

        let n_px = (out_w as usize) * (out_h as usize);
        let render_expr = async |style: &RenderStyle| {
            render_bbox_with_request(
                engine,
                cogs,
                &BboxRenderRequest::new(eff_bbox, out_w, out_h, style, OutputFormat::RawF32)
                    .dst_crs(dst)
                    .poly_mask((coverage != crate::CoverageModel::ExactAreaFraction).then_some(pm))
                    .resample(opts.resample)
                    .nodata(nodata_override)
                    .return_mask(true)
                    .unscale(unscale)
                    .ortho(ortho),
            )
            .await
        };
        let valid = if let Some(exprs) = opts.expressions.as_ref().filter(|e| e.len() > 1) {
            expression_grid_mask(&crate::ExprProgram::wrap_all(exprs), n_px, async |style| {
                render_expr(&style).await
            })
            .await?
        } else {
            None
        };
        // When we fell back from native exact stats because explicit `max_size > 0` required
        // downsampling, run exact analytical coverage on the `max_size`-capped output grid so
        // `area`, `length`, `category_areas`, and FeatureCollection schemas stay 100% consistent.
        if coverage == crate::CoverageModel::ExactAreaFraction {
            // Reserve retained rendered band planes + exact-grid coverage (24 B/px) upfront (#1755).
            let est_bands = opts
                .expressions
                .as_ref()
                .map(|e| e.len())
                .or_else(|| opts.bidx.as_ref().map(|b| b.len()))
                .unwrap_or(count as usize)
                .max(1);
            let poly_est = exact_grid_stats_bytes(
                out_w as usize,
                out_h as usize,
                est_bands,
                opts.area_weighted,
            );
            let _poly_lease = acquire_lease_checked(
                &engine.working_mem,
                WorkingMemorySite::StatisticsPolygonPlanes,
                poly_est,
            )?;
            let mut rendered: Vec<(String, String, Vec<f32>)> = Vec::new();
            let grid_opts = if let Some(ref exprs) = opts.expressions {
                let expr_dtype = exprs.first().map(|(desc, _)| {
                    HistDtype::for_expression(
                        desc,
                        cogzilla_zonal::hist_dtype_for(full.sample_type, unscale),
                    )
                });
                for (i, (desc, prog)) in exprs.iter().enumerate() {
                    let bands = RenderStyle::ExprVm {
                        prog: crate::ExprProgram::from(prog.clone()),
                        rescale: (0.0, 1.0),
                        colormap: ColormapName::Grayscale,
                    };
                    let raw = match render_expr(&bands).await {
                        Ok(b) => b,
                        Err(TilerError::NotFound(_)) => Bytes::new(),
                        Err(e) => return Err(e),
                    };
                    let mut pixels = crate::bbox::mixed_grid::le_bytes_to_f32_vec(&raw, n_px);
                    mask_grid_values(&mut pixels, valid.as_deref());
                    rendered.push((format!("b{}", i + 1), desc.clone(), pixels));
                }
                StatsOptions {
                    hist_dtype: opts.hist_dtype.or(expr_dtype),
                    ..opts.clone()
                }
            } else {
                let sel_bands = select_non_alpha_bands(&opts.bidx, count, &full.extra_samples);
                for chunk in sel_bands.chunks(15) {
                    let bands_req = if chunk.len() == 1 {
                        RenderStyle::SingleBand {
                            band_1based: chunk[0],
                            rescale: (0.0, 1.0),
                            colormap: ColormapName::Grayscale,
                        }
                    } else {
                        RenderStyle::MultiBand {
                            bands_1based: chunk.to_vec(),
                        }
                    };
                    let raw = match render_bbox_with_request(
                        engine,
                        cogs,
                        &BboxRenderRequest::new(
                            eff_bbox,
                            out_w,
                            out_h,
                            &bands_req,
                            OutputFormat::RawF32,
                        )
                        .dst_crs(dst)
                        .resample(opts.resample)
                        .nodata(nodata_override)
                        .return_mask(true)
                        .unscale(unscale)
                        .ortho(ortho),
                    )
                    .await
                    {
                        Ok(b) => b,
                        Err(TilerError::NotFound(_)) => Bytes::new(),
                        Err(e) => return Err(e),
                    };
                    for (ci, &b1) in chunk.iter().enumerate() {
                        let pixels = slice_raw_f32_band(&raw, ci, n_px, true);
                        rendered.push((format!("b{b1}"), band_description(cog, b1), pixels));
                    }
                }
                StatsOptions {
                    hist_dtype: opts.hist_dtype.or(Some(cogzilla_zonal::hist_dtype_for(
                        full.sample_type,
                        unscale,
                    ))),
                    ..opts.clone()
                }
            };
            let plane_refs: Vec<(&str, &str, &[f32])> = rendered
                .iter()
                .map(|(k, d, p)| (k.as_str(), d.as_str(), p.as_slice()))
                .collect();
            return Ok(cogzilla_zonal::compute_exact_grid_polygon_stats_in_crs(
                &plane_refs,
                eff_bbox,
                dst,
                out_w as usize,
                out_h as usize,
                pm,
                &grid_opts,
            )?);
        }
        // Reserve actual rasterization peak (`N` bool mask + `24*N + 8*H` coverage & scratch)
        // scoped strictly to the burn so the lease releases before subsequent bbox renders (#1904).
        let feature_covered_px = {
            let burn_bytes = estimate_all_touched_burn_bytes(
                out_w as usize,
                out_h as usize,
                !pm.polygons().is_empty(),
            );
            let _burn_lease = acquire_lease_checked(
                &engine.working_mem,
                WorkingMemorySite::StatisticsCoverage,
                burn_bytes,
            )?;
            pm.rasterize_all_touched_bits_in_crs(out_w as usize, out_h as usize, eff_bbox, dst)
                .1
        };
        let patch_valid_percent = |mut stat: serde_json::Value| -> serde_json::Value {
            if feature_covered_px > 0
                && let Some(obj) = stat.as_object_mut()
                && let Some(vp) = obj.get("valid_pixels").and_then(|v| v.as_f64())
            {
                let pct = ((vp / feature_covered_px as f64) * 100.0).min(100.0);
                obj.insert(
                    "valid_percent".into(),
                    serde_json::json!((pct * 100.0).round_ties_even() / 100.0),
                );
            }
            stat
        };
        let mut out = serde_json::Map::new();
        if let Some(ref exprs) = opts.expressions {
            for (i, (desc, prog)) in exprs.iter().enumerate() {
                let bands = RenderStyle::ExprVm {
                    prog: crate::ExprProgram::from(prog.clone()),
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                };
                let expr_opts = StatsOptions {
                    hist_dtype: opts.hist_dtype.or(Some(HistDtype::for_expression(
                        desc,
                        cogzilla_zonal::hist_dtype_for(full.sample_type, unscale),
                    ))),
                    ..opts.clone()
                };
                let stat = if valid.is_some() {
                    let raw = match render_expr(&bands).await {
                        Ok(b) => b,
                        Err(TilerError::NotFound(_)) => Bytes::new(),
                        Err(e) => return Err(e),
                    };
                    let mut pixels = crate::bbox::mixed_grid::le_bytes_to_f32_vec(&raw, n_px);
                    mask_grid_values(&mut pixels, valid.as_deref());
                    compute_f32_band_stats_with_context(engine, &pixels, desc, &expr_opts)
                } else {
                    match render_bbox_stats_in_crs(
                        engine,
                        cogs,
                        &BboxStatsRequest {
                            bbox: eff_bbox,
                            width: out_w,
                            height: out_h,
                            poly_mask: Some(pm),
                            style: &bands,
                            resample: opts.resample,
                            nodata_override,
                            unscale,
                            description: desc,
                            stats_opts: &expr_opts,
                            ortho,
                        },
                        dst,
                    )
                    .await
                    {
                        Ok(v) => v,
                        Err(TilerError::NotFound(_)) => {
                            compute_f32_band_stats_with_context(engine, &[], desc, &expr_opts)
                        }
                        Err(e) => return Err(e),
                    }
                };
                out.insert(format!("b{}", i + 1), patch_valid_percent(stat));
            }
            return Ok(serde_json::Value::Object(out));
        }
        let sel_bands = select_non_alpha_bands(&opts.bidx, count, &full.extra_samples);
        // Plain bands: numpy builds the histogram's edges in the band's own type.
        let band_opts = StatsOptions {
            hist_dtype: opts.hist_dtype.or(Some(cogzilla_zonal::hist_dtype_for(
                full.sample_type,
                unscale,
            ))),
            ..opts.clone()
        };
        for chunk in sel_bands.chunks(15) {
            if chunk.len() == 1 {
                let b1 = chunk[0];
                let bands_req = RenderStyle::SingleBand {
                    band_1based: b1,
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                };
                let desc = band_description(cog, b1);
                let stat = match render_bbox_stats_in_crs(
                    engine,
                    cogs,
                    &BboxStatsRequest {
                        bbox: eff_bbox,
                        width: out_w,
                        height: out_h,
                        poly_mask: Some(pm),
                        style: &bands_req,
                        resample: opts.resample,
                        nodata_override,
                        unscale,
                        description: &desc,
                        stats_opts: &band_opts,
                        ortho,
                    },
                    dst,
                )
                .await
                {
                    Ok(v) => v,
                    Err(TilerError::NotFound(_)) => {
                        compute_f32_band_stats_with_context(engine, &[], &desc, &band_opts)
                    }
                    Err(e) => return Err(e),
                };
                out.insert(format!("b{b1}"), patch_valid_percent(stat));
                continue;
            }
            let bands_req = RenderStyle::MultiBand {
                bands_1based: chunk.to_vec(),
            };
            let raw = match render_bbox_with_request(
                engine,
                cogs,
                &BboxRenderRequest::new(eff_bbox, out_w, out_h, &bands_req, OutputFormat::RawF32)
                    .poly_mask(Some(pm))
                    .dst_crs(dst)
                    .resample(opts.resample)
                    .nodata(nodata_override)
                    .return_mask(true)
                    .unscale(unscale)
                    .ortho(ortho),
            )
            .await
            {
                Ok(b) => b,
                Err(TilerError::NotFound(_)) => Bytes::new(),
                Err(e) => return Err(e),
            };
            for (ci, &b1) in chunk.iter().enumerate() {
                let pixels = slice_raw_f32_band(&raw, ci, n_px, false);
                let desc = band_description(cog, b1);
                out.insert(
                    format!("b{b1}"),
                    patch_valid_percent(compute_f32_band_stats_with_context(
                        engine, &pixels, &desc, &band_opts,
                    )),
                );
            }
        }
        return Ok(serde_json::Value::Object(out));
    }
    // Unmasked full-image statistics: match rio-tiler's exact `max_size` target dimensions
    // and select the coarsest IFD that is >= target dimensions (falling back to IFD 0).
    let full = cog.index.full_res();
    // rio-tiler rounds a derived side up (`math.ceil`), from the `height / width` ratio.
    let ratio = f64::from(full.height.max(1)) / f64::from(full.width.max(1));
    let (out_w, out_h) = match (opts.width, opts.height) {
        (Some(w), Some(h)) => (w.clamp(1, 4096) as usize, h.clamp(1, 4096) as usize),
        (Some(w), None) => {
            let w = w.clamp(1, 4096);
            let h = (f64::from(w) * ratio).ceil().clamp(1.0, 4096.0);
            (w as usize, h as usize)
        }
        (None, Some(h)) => {
            let h = h.clamp(1, 4096);
            let w = (f64::from(h) / ratio).ceil().clamp(1.0, 4096.0);
            (w as usize, h as usize)
        }
        (None, None) => {
            let (w, h) = crate::plan::dims::max_size_dims(full.width, full.height, max_size);
            (w as usize, h as usize)
        }
    };
    if cogs.len() > 1
        && let Some(exprs) = &opts.expressions
    {
        let bbox = crs
            .wgs84_bounds(
                &full.pixel_to_crs,
                full.gcp_poly.as_deref(),
                full.width,
                full.height,
            )
            .to_unwrapped_bounds()
            .to_array();
        let mut out = serde_json::Map::new();
        let render = async |style: &RenderStyle| {
            render_bbox_with_request(
                engine,
                cogs,
                &BboxRenderRequest::new(
                    bbox,
                    out_w as u32,
                    out_h as u32,
                    style,
                    OutputFormat::RawF32,
                )
                .native_preview()
                .resample(opts.resample)
                .nodata(nodata_override)
                .return_mask(true)
                .unscale(unscale)
                .ortho(ortho),
            )
            .await
        };
        let valid = expression_grid_mask(
            &crate::ExprProgram::wrap_all(exprs),
            out_w * out_h,
            async |style| render(&style).await,
        )
        .await?;
        for (i, (desc, prog)) in exprs.iter().enumerate() {
            let style = RenderStyle::ExprVm {
                prog: crate::ExprProgram::from(prog.clone()),
                rescale: (0., 1.),
                colormap: ColormapName::Grayscale,
            };
            let expr_opts = StatsOptions {
                hist_dtype: opts.hist_dtype.or(Some(HistDtype::for_expression(
                    desc,
                    cogzilla_zonal::hist_dtype_for(full.sample_type, unscale),
                ))),
                ..opts.clone()
            };
            let stat = if valid.is_some() {
                let mut pixels = crate::bbox::mixed_grid::le_bytes_to_f32_vec(
                    &render(&style).await?,
                    out_w * out_h,
                );
                mask_grid_values(&mut pixels, valid.as_deref());
                compute_f32_band_stats_with_context(engine, &pixels, desc, &expr_opts)
            } else {
                crate::bbox::render_native_preview_stats_style(
                    engine,
                    cogs,
                    &BboxStatsRequest {
                        bbox,
                        width: out_w as u32,
                        height: out_h as u32,
                        poly_mask: None,
                        style: &style,
                        resample: opts.resample,
                        nodata_override,
                        unscale,
                        description: desc,
                        stats_opts: &expr_opts,
                        ortho,
                    },
                )
                .await?
            };
            out.insert(format!("b{}", i + 1), stat);
        }
        return Ok(serde_json::Value::Object(out));
    }
    let mut ifd_idx = 0usize;
    for (i, ifd) in cog.index.ifds.iter().enumerate() {
        if (ifd.width as usize) >= out_w && (ifd.height as usize) >= out_h {
            ifd_idx = i;
        }
    }
    let ifd = &cog.index.ifds[ifd_idx];
    let sample_dims = if (ifd.width as usize) == out_w && (ifd.height as usize) == out_h {
        None
    } else {
        Some((out_w, out_h))
    };
    if sample_dims.is_some() && opts.resample != ResampleMode::Nearest {
        return compute_resampled_statistics(
            engine,
            &ResampledStatsParams {
                cog,
                crs: &crs,
                out_w,
                out_h,
                unscale,
                nodata_override,
                opts,
            },
        )
        .await;
    }
    let step = 1usize;
    let total_pixels = out_w * out_h;
    let count = ifd.samples_per_pixel as usize;

    let n_tiles = (ifd.tiles_across as usize).saturating_mul(ifd.tiles_down as usize);
    let (sample_has_tx, sample_has_ty): (Option<Vec<bool>>, Option<Vec<bool>>) =
        if let Some((ow, oh)) = sample_dims {
            let mut has_tx = vec![false; ifd.tiles_across as usize];
            let mut has_ty = vec![false; ifd.tiles_down as usize];
            for px in 0..ow {
                let col = (((px as f64 + 0.5) * (ifd.width as f64) / (ow as f64)).floor() as u32)
                    .min(ifd.width - 1);
                let tx = (col / ifd.tile_width) as usize;
                if let Some(slot) = has_tx.get_mut(tx) {
                    *slot = true;
                }
            }
            for py in 0..oh {
                let row = (((py as f64 + 0.5) * (ifd.height as f64) / (oh as f64)).floor() as u32)
                    .min(ifd.height - 1);
                let ty = (row / ifd.tile_height) as usize;
                if let Some(slot) = has_ty.get_mut(ty) {
                    *slot = true;
                }
            }
            (Some(has_tx), Some(has_ty))
        } else {
            (None, None)
        };
    let tile_has_sample = |tx: u32, ty: u32| -> bool {
        if let (Some(has_tx), Some(has_ty)) = (&sample_has_tx, &sample_has_ty) {
            return has_tx.get(tx as usize).copied().unwrap_or(false)
                && has_ty.get(ty as usize).copied().unwrap_or(false);
        }
        true
    };

    let fetched = match ifd.planar_config {
        PlanarConfig::Chunky => {
            let mut indices = Vec::with_capacity(n_tiles.min(MAX_STATS_MASK_TILES));
            let mut active_blocks = 0usize;
            push_ifd_band_block_indices(
                ifd,
                0,
                MAX_STATS_BLOCKS,
                &mut indices,
                &mut active_blocks,
                &tile_has_sample,
            )?;
            let stats_lease = acquire_lease_checked(
                &engine.working_mem,
                WorkingMemorySite::StatisticsChunkyBlocks,
                ifd_decoded_blocks_bytes(ifd, active_blocks),
            )?;
            let tiles = engine.get_blocks(cog, ifd_idx, &indices).await?;
            crate::work::Admitted::with_lease(
                StatsTiles::Chunky {
                    tiles,
                    tile_masks: None,
                    mask_total_pixels: 0,
                },
                stats_lease,
            )
        }
        PlanarConfig::Planar => {
            // Only fetch and decode bands actually referenced by `?expression=` or `?bidx=`.
            let needed_bands: Vec<bool> = if let Some(ref exprs) = opts.expressions
                && !exprs.is_empty()
            {
                let mut mask = vec![false; count];
                for (_, prog) in exprs {
                    for b1 in crate::ExprProgram::used_bands_of(prog) {
                        if let Some(slot) = mask.get_mut((b1.saturating_sub(1)) as usize) {
                            *slot = true;
                        }
                    }
                }
                mask
            } else if let Some(ref bidx) = opts.bidx
                && !bidx.is_empty()
            {
                let mut mask = vec![false; count];
                for &b1 in bidx {
                    if let Some(slot) = mask.get_mut((b1.saturating_sub(1)) as usize) {
                        *slot = true;
                    }
                }
                mask
            } else {
                vec![true; count]
            };

            // Coalesce all `count * n_tiles` band-plane block indices into one concurrent
            // `get_blocks` batch instead of `count` sequential remote round trips.
            let mut all_indices =
                Vec::with_capacity(count.saturating_mul(n_tiles).min(MAX_STATS_MASK_TILES));
            let mut active_blocks = 0usize;
            for (b, &need_b) in needed_bands.iter().enumerate().take(count) {
                if !need_b {
                    all_indices.resize(all_indices.len() + n_tiles, None);
                    continue;
                }
                push_ifd_band_block_indices(
                    ifd,
                    b as u16,
                    MAX_STATS_BLOCKS,
                    &mut all_indices,
                    &mut active_blocks,
                    &tile_has_sample,
                )?;
            }
            let stats_lease = acquire_lease_checked(
                &engine.working_mem,
                WorkingMemorySite::StatisticsPlanarBlocks,
                ifd_decoded_blocks_bytes(ifd, active_blocks),
            )?;
            let mut flat = engine.get_blocks(cog, ifd_idx, &all_indices).await?;
            let mut band_tiles = Vec::with_capacity(count);
            for _ in 0..count {
                let tail = flat.split_off(n_tiles);
                band_tiles.push(flat);
                flat = tail;
            }
            crate::work::Admitted::with_lease(
                StatsTiles::Planar {
                    band_tiles,
                    tile_masks: None,
                    mask_total_pixels: 0,
                },
                stats_lease,
            )
        }
    };

    // Offload large (>256x256) statistics accumulation/Quickselect to bounded spawn_blocking so
    // heavy analytics requests never stall Tokio's async I/O reactor on mixed workloads.
    // The `WorkingMemoryLease` inside `fetched` stays held for the entire CPU computation (#1842).
    if total_pixels > 256 * 256 {
        let cog_owned = cog.clone();
        let pm_owned = poly_mask.cloned();
        let opts_owned = opts.clone();
        let gpu_owned = engine.gpu.clone();
        engine
            .run_heavy_cpu_owned(move |probe| {
                let (tiles, _stats_lease) = fetched.into_parts();
                compute_statistics_checked(
                    &CpuStatsParams {
                        cog: &cog_owned,
                        ifd_idx,
                        poly_mask: pm_owned.as_ref(),
                        unscale,
                        nodata_override,
                        step,
                        sample_dims,
                        opts: &opts_owned,
                        gpu: gpu_owned.as_deref(),
                    },
                    tiles,
                    probe,
                )
            })
            .await
    } else {
        let (tiles, _stats_lease) = fetched.into_parts();
        compute_statistics_checked(
            &CpuStatsParams {
                cog,
                ifd_idx,
                poly_mask,
                unscale,
                nodata_override,
                step,
                sample_dims,
                opts,
                gpu: engine.gpu.as_deref(),
            },
            tiles,
            &crate::work::current_cancel_probe(),
        )
    }
}

fn select_non_alpha_bands(bidx: &Option<Vec<u16>>, count: u16, extra_samples: &[u16]) -> Vec<u16> {
    let alpha_idx = cogzilla_codec::alpha_channel_index(count as usize, extra_samples);
    match bidx {
        Some(b) if !b.is_empty() => b.clone(),
        _ => (1..=count)
            .filter(|&b| Some((b - 1) as usize) != alpha_idx)
            .collect(),
    }
}

fn band_description(cog: &OpenedCog, b1: u16) -> String {
    cog.index
        .band_descriptions
        .get((b1 - 1) as usize)
        .map(String::as_str)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| format!("b{b1}"))
}

fn slice_raw_f32_band(raw: &[u8], band_idx: usize, n_px: usize, pad_nan: bool) -> Vec<f32> {
    let start = band_idx * n_px * 4;
    let end = (start + n_px * 4).min(raw.len());
    let slice = if start < end { &raw[start..end] } else { &[] };
    let expected = if pad_nan { n_px } else { slice.len() / 4 };
    crate::bbox::mixed_grid::le_bytes_to_f32_vec(slice, expected)
}

fn push_ifd_band_block_indices(
    ifd: &cogzilla_tiff::IfdMeta,
    band: u16,
    max_blocks: usize,
    out: &mut Vec<Option<u32>>,
    active_blocks: &mut usize,
    tile_has_sample: &impl Fn(u32, u32) -> bool,
) -> Result<(), TilerError> {
    for ty in 0..ifd.tiles_down {
        for tx in 0..ifd.tiles_across {
            if !tile_has_sample(tx, ty) {
                out.push(None);
                continue;
            }
            *active_blocks += 1;
            if *active_blocks > max_blocks {
                return Err(TilerError::BadRequest(format!(
                    "statistics request exceeds maximum block limit ({max_blocks})"
                )));
            }
            out.push(Some(ifd.tile_index(tx, ty, band) as u32));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
