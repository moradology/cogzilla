//! Core bbox/preview pixel rendering (GPU fast paths + CPU fallback).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColorFormula, CustomColormap, OutputFormat};
use cogzilla_zonal::{HistDtype, StatsOptions};

use crate::band_stats::gpu_band_stats_to_json;
use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::dispatch::{ExecutionReceipt, GpuDecision};
use crate::plan::RenderStyle;
use crate::error::TilerError;

use super::coord_map::BboxCoordMap;
use super::core::BboxRenderRequest;
use super::cpu_render::{render_cpu_raw_f32, render_cpu_rgba};
use crate::exact_f64::{decode_mask_for_ifd, fetch_blocks_for_mask_mode};
use super::geom::BboxGridGeom;
use super::gpu_dispatch::GpuBboxDispatcher;
use super::sampler::{BboxSampler, BboxSamplerParams};

pub(super) enum BboxRenderOutput {
    Bytes(Bytes, ExecutionReceipt),
    Stats(serde_json::Value),
}

fn visual_style<'a>(
    bands: &'a RenderStyle,
    cogs: &[Arc<OpenedCog>],
    format: OutputFormat,
    has_custom_lut: bool,
) -> std::borrow::Cow<'a, RenderStyle> {
    if let RenderStyle::SingleBand {
        band_1based,
        rescale,
        colormap,
    } = bands
    {
        let source_cog = if cogs.len() == 1 {
            Some(&cogs[0])
        } else {
            cogs.get(band_1based.saturating_sub(1) as usize)
        };
        let eff_rescale = source_cog.map_or(*rescale, |c| {
            crate::output::select::apply_miniswhite_visual_rescale(
                c,
                *rescale,
                *colormap,
                format,
                has_custom_lut,
            )
        });
        if eff_rescale != *rescale {
            return std::borrow::Cow::Owned(RenderStyle::SingleBand {
                band_1based: *band_1based,
                rescale: eff_rescale,
                colormap: *colormap,
            });
        }
    }
    std::borrow::Cow::Borrowed(bands)
}

fn encode_f32_float_sink(
    raw: Bytes,
    bands: usize,
    height: usize,
    width: usize,
    format: OutputFormat,
    continuous_alpha: Option<&[f32]>,
    return_mask: bool,
) -> Result<Bytes, TilerError> {
    let shape = crate::buffer::ChwShape::new(bands, height, width);
    let raw_chw = crate::buffer::RawChw::from_f32_bytes(shape, raw)?;
    match format {
        OutputFormat::RawF32 => Ok(raw_chw.into_bytes()),
        OutputFormat::Npy => Ok(cogzilla_kernel::wrap_raw_f32_as_npy_with_alpha_mask(
            raw_chw.into_bytes(),
            bands,
            height as u32,
            width as u32,
            continuous_alpha,
            return_mask,
        )),
        OutputFormat::RawF64 => Ok(raw_chw.widen_f32_to_f64()?.into_bytes()),
        OutputFormat::NpyF64 => raw_chw.encode_npy_f64_with_alpha_mask(continuous_alpha, return_mask),
        other => Err(TilerError::BadRequest(format!(
            "unexpected non-float format {other:?} in float sink"
        ))),
    }
}

fn validate_and_collect_planar_bands(
    bands: &RenderStyle,
    max_bands: u16,
    is_single_planar: bool,
) -> Result<Vec<u16>, TilerError> {
    if let RenderStyle::Pansharpen { band_count, .. } = bands
        && !matches!(band_count, 4 | 5)
    {
        return Err(TilerError::BadRequest(format!(
            "pansharpen requires 4 or 5 bands, got {band_count}"
        )));
    }
    let mut planar_bands = Vec::new();
    bands.op_view().try_visit_source_bands(|b_1based| {
        let b0 = crate::plan::stack::Band0::from_1based(b_1based, max_bands)?.as_u16();
        if is_single_planar && !planar_bands.contains(&b0) {
            planar_bands.push(b0);
        }
        Ok::<(), TilerError>(())
    })?;
    Ok(planar_bands)
}

pub(super) struct BboxResolvedRender {
    pub w: usize,
    pub h: usize,
    pub crs: cogzilla_proj::CrsModel,
    pub ifd_idx: usize,
    pub dlx: f64,
    pub dly: f64,
    pub geom: BboxGridGeom,
}

pub(super) async fn render_bbox_with_geom<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
    resolved: BboxResolvedRender,
    fused_stats: Option<(&StatsOptions, &str)>,
) -> Result<BboxRenderOutput, TilerError> {
    let BboxRenderRequest {
        bbox,
        dst_crs,
        native_preview,
        style: bands,
        resample,
        format,
        nodata_override,
        custom_lut,
        color_formula,
        return_mask,
        unscale,
        ..
    } = *req;
    let BboxResolvedRender {
        w,
        h,
        crs,
        ifd_idx,
        dlx,
        dly,
        geom,
    } = resolved;
    let BboxGridGeom {
        coord_map,
        footprint_sx,
        footprint_sy,
        oblique,
        widen_kernel,
        tx0,
        tx1,
        ty0,
        ty1,
        grid_w,
        grid_h,
    } = geom;
    let primary = &cogs[0];
    let ifd = &primary.index.ifds[ifd_idx];

    let grid_len = (grid_w * grid_h) as usize;
    let is_single_planar =
        cogs.len() == 1 && ifd.planar_config == cogzilla_tiff::PlanarConfig::Planar;
    let max_bands = if cogs.len() == 1 {
        ifd.samples_per_pixel
    } else {
        cogs.len() as u16
    };
    let mut planar_bands = validate_and_collect_planar_bands(bands, max_bands, is_single_planar)?;

    // Preserve continuous alpha on RGBA / Gray+Alpha visual and `.npy` outputs.
    let alpha_band_info: Option<(u16, f32)> = if return_mask
        && cogs.len() == 1
        && fused_stats.is_none()
        && matches!(
            format,
            OutputFormat::Png
                | OutputFormat::Webp { .. }
                | OutputFormat::RawRgba
                | OutputFormat::Npy
                | OutputFormat::NpyF64
        )
        && let Some(alpha_idx) =
            cogzilla_codec::alpha_channel_index(ifd.samples_per_pixel as usize, &ifd.extra_samples)
    {
        let alpha_b0 = alpha_idx as u16;
        if is_single_planar && !planar_bands.contains(&alpha_b0) {
            planar_bands.push(alpha_b0);
        }
        Some((alpha_b0 + 1, cogzilla_kernel::alpha_full_opaque(ifd.sample_type)))
    } else {
        None
    };

    let zero_band_expr = match bands {
        RenderStyle::ExprVm { prog, .. } => prog.used_bands.is_empty(),
        RenderStyle::ExprRgb { progs, .. } => progs.iter().all(|p| p.used_bands.is_empty()),
        RenderStyle::ExprMulti { progs } => progs.iter().all(|p| p.used_bands.is_empty()),
        _ => false,
    };

    let cog_tiles = if zero_band_expr {
        vec![Vec::new(); cogs.len()]
    } else if cogs.len() == 1 {
        let planned_blocks = grid_len
            .saturating_mul(if is_single_planar { planar_bands.len().max(1) } else { 1 });
        if planned_blocks > cogzilla_io::MAX_BLOCKS_PER_REQUEST {
            return Err(TilerError::BadRequest(format!(
                "bbox request spans {planned_blocks} source blocks, exceeding limit ({})",
                cogzilla_io::MAX_BLOCKS_PER_REQUEST
            )));
        }
        let mut indices = Vec::with_capacity(planned_blocks);
        if is_single_planar {
            for &band in &planar_bands {
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        indices.push(Some(ifd.tile_index(tx, ty, band) as u32));
                    }
                }
            }
        } else {
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    indices.push(Some(ifd.tile_index(tx, ty, 0) as u32));
                }
            }
        }
        vec![fetch_blocks_for_mask_mode(engine, &cogs[0], ifd_idx, &indices, return_mask).await?]
    } else {
        if grid_len > cogzilla_io::MAX_BLOCKS_PER_REQUEST {
            return Err(TilerError::BadRequest(format!(
                "bbox request spans {grid_len} source blocks per asset, exceeding limit ({})",
                cogzilla_io::MAX_BLOCKS_PER_REQUEST
            )));
        }
        let mut indices = Vec::with_capacity(grid_len);
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                indices.push(Some(ifd.tile_index(tx, ty, 0) as u32));
            }
        }
        futures_util::future::try_join_all(
            cogs.iter()
                .map(|c| fetch_blocks_for_mask_mode(engine, c, ifd_idx, &indices, return_mask)),
        )
        .await?
    };

    let ifd_width = ifd.width;
    let ifd_height = ifd.height;
    let ifd_tile_width = ifd.tile_width;
    let ifd_tile_height = ifd.tile_height;
    let num_cogs = cogs.len();
    let decode_mask = decode_mask_for_ifd(ifd, return_mask);
    let asset_decode_masks: Vec<crate::DecodeMask> = if num_cogs > 1 {
        cogs.iter()
            .map(|c| {
                c.index
                    .ifds
                    .get(ifd_idx)
                    .map_or(decode_mask, |asset_ifd| decode_mask_for_ifd(asset_ifd, return_mask))
            })
            .collect()
    } else {
        Vec::new()
    };
    let band_scale_offsets: Vec<(f32, f32)> = if num_cogs > 1 {
        cogs.iter()
            .map(|c| {
                (
                    c.index.scales.first().copied().unwrap_or(1.0),
                    c.index.offsets.first().copied().unwrap_or(0.0),
                )
            })
            .collect()
    } else {
        let n = primary.index.scales.len().max(primary.index.offsets.len());
        (0..n)
            .map(|i| {
                (
                    primary.index.scales.get(i).copied().unwrap_or(1.0),
                    primary.index.offsets.get(i).copied().unwrap_or(0.0),
                )
            })
            .collect()
    };

    let native_dem_dxy: Option<(f32, f32)> = if native_preview {
        let full = primary.index.full_res();
        let rx = full.pixel_to_crs.a.hypot(full.pixel_to_crs.d) * (full.width as f64) / (w as f64);
        let ry = full.pixel_to_crs.b.hypot(full.pixel_to_crs.e) * (full.height as f64) / (h as f64);
        Some((rx.max(1e-9) as f32, ry.max(1e-9) as f32))
    } else {
        None
    };
    let (ground_meters_scale, is_geographic_crs): (Option<(f64, f64)>, bool) = if native_preview {
        if (crs.is_geographic() || matches!(crs, cogzilla_proj::CrsModel::Epsg3857))
            && primary.index.is_georeferenced
        {
            let full = primary.index.full_res();
            let wb = crs.wgs84_bounds(
                &full.pixel_to_crs,
                full.gcp_poly.as_deref(),
                full.width,
                full.height,
            );
            let mid_lat = 0.5 * (wb[1] + wb[3]);
            if crs.is_geographic() {
                (
                    Some(cogzilla_proj::Ellipsoid::WGS84.meters_per_degree(mid_lat)),
                    true,
                )
            } else {
                let c = mid_lat.to_radians().cos().max(1e-6);
                (Some((c, c)), false)
            }
        } else {
            (None, false)
        }
    } else if dst_crs.is_geographic() {
        (
            Some(cogzilla_proj::Ellipsoid::WGS84.meters_per_degree(0.5 * (bbox[1] + bbox[3]))),
            true,
        )
    } else if matches!(dst_crs, cogzilla_proj::CrsModel::Epsg3857) {
        let c = cogzilla_proj::mercator_cos_lat(0.5 * (bbox[1] + bbox[3]));
        (Some((c, c)), false)
    } else {
        (None, false)
    };

    let gpu_ctx = engine.gpu.get().filter(|_| !widen_kernel && oblique.is_none()).map(|g| {
        let asset_ids: Vec<u64> = cogs.iter().map(|c| c.id).collect();
        (Arc::clone(g), Arc::clone(&engine.stats), primary.id, asset_ids)
    });
    let bulk_gpu_async_inputs = (w * h > 512 * 512 && fused_stats.is_none()).then(|| {
        gpu_ctx.as_ref().map(|g| {
            (
                g.clone(),
                planar_bands.clone(),
                band_scale_offsets.clone(),
                asset_decode_masks.clone(),
            )
        })
    }).flatten();

    let render_cpu = move |coord_map: BboxCoordMap,
                           cog_tiles: Vec<Vec<Option<Arc<cogzilla_codec::DecodedTile>>>>,
                           bands: &RenderStyle,
                           custom_lut: Option<&CustomColormap>,
                           color_formula: Option<&ColorFormula>,
                           fused_stats: Option<(&StatsOptions, &str)>,
                           prior_gpu_declined: bool|
          -> Result<BboxRenderOutput, TilerError> {
        let apply_source_unscale = unscale
            && (bands.needs_source_unscale(format)
                || custom_lut.is_some_and(CustomColormap::uses_direct_lookup));
        let sampler = BboxSampler::new(BboxSamplerParams {
            w,
            h,
            ifd_width,
            ifd_height,
            ifd_tile_width,
            ifd_tile_height,
            tx0,
            ty0,
            grid_w,
            grid_h,
            num_cogs,
            is_single_planar,
            planar_bands: &planar_bands,
            band_scale_offsets: &band_scale_offsets,
            apply_source_unscale,
            nodata_override,
            resample,
            footprint_sx,
            footprint_sy,
            oblique,
            widen_kernel,
            native_dem_dxy,
            dlx,
            dly,
            ground_meters_scale,
            is_geographic_crs,
            coord_map: &coord_map,
            cog_tiles: &cog_tiles,
        });
        let continuous_alpha = sampler.sample_continuous_alpha(alpha_band_info);
        let mut gpu_decision = if prior_gpu_declined {
            GpuDecision::Declined
        } else {
            GpuDecision::NotAttempted
        };

        if matches!(
            format,
            OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
        ) {
            let gpu_format = match format {
                OutputFormat::RawF64 => OutputFormat::RawF32,
                OutputFormat::NpyF64 => OutputFormat::Npy,
                other => other,
            };
            if !prior_gpu_declined
                && let Some((ref gpu, ref stats, primary_id, ref asset_ids)) = gpu_ctx
            {
                let dispatcher = GpuBboxDispatcher {
                    gpu,
                    sampler: &sampler,
                    coords: coord_map.as_gpu_source(w, h),
                    primary_id,
                    asset_ids,
                    asset_decode_masks: &asset_decode_masks,
                    ifd_idx,
                    decode_mask,
                    format: gpu_format,
                    return_mask,
                    custom_lut,
                    color_formula,
                    attempted: std::cell::Cell::new(false),
                };
                if matches!(format, OutputFormat::RawF32 | OutputFormat::RawF64)
                    && let Some((sopts, desc)) = fused_stats
                    && !sopts.categorical
                    && sopts.histogram_edges.is_none()
                {
                    let stats_out = crate::gpu::GpuBboxOutput::Stats {
                        resample,
                        num_bins: sopts.histogram_bins.clamp(1, 1000),
                        hist_range: sopts.histogram_range,
                        percentiles: &sopts.percentiles,
                    };
                    if let Some(gs) = dispatcher.try_stats(bands, &stats_out) {
                        stats.gpu_dispatches.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if let Some(json) = gpu_band_stats_to_json(
                            &gs, w * h, desc, sopts, sopts.hist_dtype.unwrap_or(HistDtype::Float32), None,
                        ) {
                            return Ok(BboxRenderOutput::Stats(json));
                        }
                    }
                }
                if let Some(raw) = dispatcher.try_f32(bands) {
                    stats
                        .gpu_dispatches
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return Ok(BboxRenderOutput::Bytes(
                        encode_f32_float_sink(
                            raw,
                            bands.output_bands(),
                            h,
                            w,
                            format,
                            continuous_alpha.as_deref(),
                            return_mask,
                        )?,
                        ExecutionReceipt::gpu(),
                    ));
                }
                gpu_decision = dispatcher.fallback_decision();
            }
            let raw = render_cpu_raw_f32(&sampler, bands, custom_lut);
            return Ok(BboxRenderOutput::Bytes(
                encode_f32_float_sink(
                    raw,
                    bands.output_bands(),
                    h,
                    w,
                    format,
                    continuous_alpha.as_deref(),
                    return_mask,
                )?,
                ExecutionReceipt::fused_cpu(gpu_decision),
            ));
        }

        let visual_bands = visual_style(bands, cogs, format, custom_lut.is_some());

        if !prior_gpu_declined
            && continuous_alpha.is_none()
            && matches!(
                format,
                OutputFormat::Png
                    | OutputFormat::Webp { .. }
                    | OutputFormat::Jpeg { .. }
                    | OutputFormat::RawRgba
            )
            && let Some((ref gpu, ref stats, primary_id, ref asset_ids)) = gpu_ctx
        {
            let dispatcher = GpuBboxDispatcher {
                gpu,
                sampler: &sampler,
                coords: coord_map.as_gpu_source(w, h),
                primary_id,
                asset_ids,
                asset_decode_masks: &asset_decode_masks,
                ifd_idx,
                decode_mask,
                format,
                return_mask,
                custom_lut,
                color_formula,
                attempted: std::cell::Cell::new(false),
            };
            if let Some(bytes) = dispatcher.try_rgba(&visual_bands) {
                stats
                    .gpu_dispatches
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(BboxRenderOutput::Bytes(bytes, ExecutionReceipt::gpu()));
            }
            gpu_decision = dispatcher.fallback_decision();
        }

        Ok(BboxRenderOutput::Bytes(
            render_cpu_rgba(
                &sampler,
                &visual_bands,
                format,
                return_mask,
                custom_lut,
                color_formula,
                continuous_alpha.as_deref(),
            ),
            ExecutionReceipt::fused_cpu(gpu_decision),
        ))
    };

    if w * h > 512 * 512 {
        let bands_owned = bands.clone();
        let lut_owned = custom_lut.cloned();
        let cf_owned = color_formula.cloned();
        let stats_owned = fused_stats.map(|(o, d)| (o.clone(), d.to_string()));
        if let Some((
            (gpu, stats, primary_id, asset_ids),
            planar_bands_async,
            band_scale_offsets_async,
            asset_decode_masks_p1,
        )) = bulk_gpu_async_inputs
        {
            let visual_bands_owned =
                visual_style(&bands_owned, cogs, format, lut_owned.is_some()).into_owned();
            let is_float_format = matches!(
                format,
                OutputFormat::RawF32
                    | OutputFormat::RawF64
                    | OutputFormat::Npy
                    | OutputFormat::NpyF64
            );
            let is_rgba_out = matches!(
                format,
                OutputFormat::Png
                    | OutputFormat::Webp { .. }
                    | OutputFormat::Jpeg { .. }
                    | OutputFormat::RawRgba
            );
            let planar_bands_p1 = planar_bands_async.clone();
            let band_scale_offsets_p1 = band_scale_offsets_async.clone();
            let gpu_p1 = Arc::clone(&gpu);
            let bands_p1 = bands_owned.clone();
            let visual_p1 = visual_bands_owned.clone();
            let lut_p1 = lut_owned.clone();
            let cf_p1 = cf_owned.clone();

            struct BulkGpuAwaitState {
                prepared: crate::gpu::PreparedGpuBboxJob,
                is_float: bool,
                coord_map: BboxCoordMap,
                cog_tiles: Vec<Vec<Option<Arc<cogzilla_codec::DecodedTile>>>>,
                continuous_alpha: Option<Vec<f32>>,
            }
            enum BulkGpuPhase1 {
                AwaitGpu(Box<BulkGpuAwaitState>),
                Done(Result<BboxRenderOutput, TilerError>),
            }

            let phase1 = engine
                .run_heavy_cpu(move || {
                    let apply_source_unscale = unscale
                        && (bands_p1.needs_source_unscale(format)
                            || lut_p1.as_ref().is_some_and(CustomColormap::uses_direct_lookup));
                    let continuous_alpha;
                    let (prepared_opt, prepare_declined) = {
                        let sampler = BboxSampler::new(BboxSamplerParams {
                            w,
                            h,
                            ifd_width,
                            ifd_height,
                            ifd_tile_width,
                            ifd_tile_height,
                            tx0,
                            ty0,
                            grid_w,
                            grid_h,
                            num_cogs,
                            is_single_planar,
                            planar_bands: &planar_bands_p1,
                            band_scale_offsets: &band_scale_offsets_p1,
                            apply_source_unscale,
                            nodata_override,
                            resample,
                            footprint_sx,
                            footprint_sy,
                            oblique,
                            widen_kernel,
                            native_dem_dxy,
                            dlx,
                            dly,
                            ground_meters_scale,
                            is_geographic_crs,
                            coord_map: &coord_map,
                            cog_tiles: &cog_tiles,
                        });
                        continuous_alpha = sampler.sample_continuous_alpha(alpha_band_info);
                        if is_float_format || (is_rgba_out && continuous_alpha.is_none()) {
                            let gpu_format = match format {
                                OutputFormat::RawF64 => OutputFormat::RawF32,
                                OutputFormat::NpyF64 => OutputFormat::Npy,
                                other => other,
                            };
                            let dispatcher = GpuBboxDispatcher {
                                gpu: &gpu_p1,
                                sampler: &sampler,
                                coords: coord_map.as_gpu_source(w, h),
                                primary_id,
                                asset_ids: &asset_ids,
                                asset_decode_masks: &asset_decode_masks_p1,
                                ifd_idx,
                                decode_mask,
                                format: gpu_format,
                                return_mask,
                                custom_lut: lut_p1.as_ref(),
                                color_formula: cf_p1.as_ref(),
                                attempted: std::cell::Cell::new(false),
                            };
                            let prepared = if is_float_format {
                                dispatcher.try_prepare_f32(&bands_p1)
                            } else {
                                dispatcher.try_prepare_rgba(&visual_p1)
                            };
                            let declined = prepared.is_none() && dispatcher.attempted.get();
                            (prepared, declined)
                        } else {
                            (None, false)
                        }
                    };
                    if let Some(prepared) = prepared_opt {
                        BulkGpuPhase1::AwaitGpu(Box::new(BulkGpuAwaitState {
                            prepared,
                            is_float: is_float_format,
                            coord_map,
                            cog_tiles,
                            continuous_alpha,
                        }))
                    } else {
                        BulkGpuPhase1::Done(render_cpu(
                            coord_map,
                            cog_tiles,
                            &bands_p1,
                            lut_p1.as_ref(),
                            cf_p1.as_ref(),
                            None,
                            prepare_declined,
                        ))
                    }
                })
                .await;

            match phase1 {
                BulkGpuPhase1::Done(res) => return res,
                BulkGpuPhase1::AwaitGpu(state) => {
                    let BulkGpuAwaitState {
                        prepared,
                        is_float,
                        coord_map,
                        cog_tiles,
                        continuous_alpha,
                    } = *state;
                    // Phase 2: await GPU completion with ZERO heavy_lane / cpu_render permits held.
                    let direct_npy_mask = (is_float
                        && format == OutputFormat::Npy
                        && continuous_alpha.is_none())
                    .then_some(return_mask);
                    let completed = gpu.await_prepared_bbox_job(prepared, direct_npy_mask).await;
                    // Phase 3: reacquire heavy_lane + cpu_render permits for encoding or CPU fallback.
                    let working_mem_p3 = Arc::clone(&engine.working_mem);
                    return engine
                        .run_heavy_cpu(move || {
                            if let Some(completed) = completed {
                                stats
                                    .gpu_dispatches
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let pre_encoded_npy = completed.is_pre_encoded_npy();
                                let raw = gpu.finish_prepared_bbox_job(completed, &working_mem_p3);
                                let bytes = if is_float && !pre_encoded_npy {
                                    encode_f32_float_sink(
                                        raw,
                                        bands_owned.output_bands(),
                                        h,
                                        w,
                                        format,
                                        continuous_alpha.as_deref(),
                                        return_mask,
                                    )?
                                } else {
                                    raw
                                };
                                return Ok(BboxRenderOutput::Bytes(
                                    bytes,
                                    ExecutionReceipt::gpu(),
                                ));
                            }
                            let apply_source_unscale = unscale
                                && (bands_owned.needs_source_unscale(format)
                                    || lut_owned
                                        .as_ref()
                                        .is_some_and(CustomColormap::uses_direct_lookup));
                            let sampler = BboxSampler::new(BboxSamplerParams {
                                w,
                                h,
                                ifd_width,
                                ifd_height,
                                ifd_tile_width,
                                ifd_tile_height,
                                tx0,
                                ty0,
                                grid_w,
                                grid_h,
                                num_cogs,
                                is_single_planar,
                                planar_bands: &planar_bands_async,
                                band_scale_offsets: &band_scale_offsets_async,
                                apply_source_unscale,
                                nodata_override,
                                resample,
                                footprint_sx,
                                footprint_sy,
                                oblique,
                                widen_kernel,
                                native_dem_dxy,
                                dlx,
                                dly,
                                ground_meters_scale,
                                is_geographic_crs,
                                coord_map: &coord_map,
                                cog_tiles: &cog_tiles,
                            });
                            if is_float {
                                let raw = render_cpu_raw_f32(
                                    &sampler,
                                    &bands_owned,
                                    lut_owned.as_ref(),
                                );
                                Ok(BboxRenderOutput::Bytes(
                                    encode_f32_float_sink(
                                        raw,
                                        bands_owned.output_bands(),
                                        h,
                                        w,
                                        format,
                                        continuous_alpha.as_deref(),
                                        return_mask,
                                    )?,
                                    ExecutionReceipt::fused_cpu(GpuDecision::Declined),
                                ))
                            } else {
                                Ok(BboxRenderOutput::Bytes(
                                    render_cpu_rgba(
                                        &sampler,
                                        &visual_bands_owned,
                                        format,
                                        return_mask,
                                        lut_owned.as_ref(),
                                        cf_owned.as_ref(),
                                        continuous_alpha.as_deref(),
                                    ),
                                    ExecutionReceipt::fused_cpu(GpuDecision::Declined),
                                ))
                            }
                        })
                        .await;
                }
            }
        }

        engine
            .run_heavy_cpu(move || {
                render_cpu(
                    coord_map,
                    cog_tiles,
                    &bands_owned,
                    lut_owned.as_ref(),
                    cf_owned.as_ref(),
                    stats_owned.as_ref().map(|(o, d)| (o, d.as_str())),
                    false,
                )
            })
            .await
    } else {
        render_cpu(
            coord_map,
            cog_tiles,
            bands,
            custom_lut,
            color_formula,
            fused_stats,
            false,
        )
    }
}

#[cfg(test)]
mod tests;
