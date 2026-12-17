//! Core bbox/preview pixel rendering (GPU fast paths + CPU fallback).

use std::sync::Arc;

use super::StatsOptions;
use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::dispatch::{ExecutionReceipt, GpuDecision};
use crate::error::TilerError;
use crate::plan::RenderStyle;
use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColorFormula, CustomColormapLookup, OutputFormat};

use super::coord_map::BboxCoordMap;
use super::core::BboxRenderRequest;
use super::cpu_render::{f32_slab_to_le_bytes, render_cpu_f32_slab, render_cpu_rgba};
use super::geom::BboxGridGeom;
use super::gpu_dispatch::GpuBboxDispatcher;
use super::resolved_grid::decode_mask_for_ifd;
use super::sampler::{BboxSampler, BboxSamplerParams};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BboxOutputTarget {
    Encoded,
    /// Unstyled f32 RGB planes followed by optional continuous opacity.
    MosaicRgb,
    F32Slab,
}

pub(super) enum BboxRenderOutput {
    Bytes(Bytes, ExecutionReceipt),
    F32Slab(cogzilla_codec::AlignedF32Slab, ExecutionReceipt),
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
        OutputFormat::NpyF64 => {
            raw_chw.encode_npy_f64_with_alpha_mask(continuous_alpha, return_mask)
        }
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
    bands.try_visit_source_bands(|b_1based| {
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
    admission: &super::core::BboxAdmission,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
    resolved: BboxResolvedRender,
    output_target: BboxOutputTarget,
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
        direct_grid,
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
        hole_cols,
        halo_ring,
    } = geom;
    let halo_ring = halo_ring.map(Arc::new);
    let primary = &cogs[0];
    let ifd = &primary.index.ifds[ifd_idx];

    let is_single_planar =
        cogs.len() == 1 && ifd.planar_config == cogzilla_tiff::PlanarConfig::Planar;
    let max_bands = if cogs.len() == 1 {
        ifd.samples_per_pixel
    } else {
        cogs.len() as u16
    };
    let mut planar_bands = validate_and_collect_planar_bands(bands, max_bands, is_single_planar)?;

    // Preserve continuous alpha on RGBA / Gray+Alpha visual and `.npy` outputs.
    let mosaic_rgb = output_target == BboxOutputTarget::MosaicRgb;
    let visual_format = if mosaic_rgb {
        OutputFormat::RawRgba
    } else {
        format
    };
    let straight_alpha = crate::cog::straight_rgb_alpha(ifd, bands, resample, visual_format);
    let alpha_band_info: Option<(u16, f32)> = if (return_mask || straight_alpha.is_some())
        && cogs.len() == 1
        && fused_stats.is_none()
        && (mosaic_rgb
            || straight_alpha.is_some()
            || matches!(
                format,
                OutputFormat::Png
                    | OutputFormat::Webp { .. }
                    | OutputFormat::Avif { .. }
                    | OutputFormat::Jxl { .. }
                    | OutputFormat::RawRgba
                    | OutputFormat::Npy
                    | OutputFormat::NpyF64
            ))
        && let Some((alpha_idx, _)) = ifd.alpha_channel()
    {
        let alpha_b0 = alpha_idx as u16;
        if is_single_planar && !planar_bands.contains(&alpha_b0) {
            planar_bands.push(alpha_b0);
        }
        Some((
            alpha_b0 + 1,
            cogzilla_kernel::alpha_full_opaque(ifd.sample_type),
        ))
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
    } else {
        super::resolved_grid::fetch_bbox_cog_tiles(
            engine,
            cogs,
            ifd_idx,
            (tx0, ty0, tx1, ty1),
            is_single_planar,
            &planar_bands,
            None,
            return_mask,
            hole_cols,
        )
        .await?
    };

    let ifd_width = ifd.width;
    let ifd_height = ifd.height;
    let ifd_tile_width = ifd.tile_width;
    let ifd_tile_height = ifd.tile_height;
    let num_cogs = cogs.len();
    let integer_source = cogs
        .iter()
        .all(|c| c.index.full_res().sample_type.storable_range().is_some());
    let decode_mask = decode_mask_for_ifd(ifd, return_mask);
    let asset_decode_masks: Vec<crate::DecodeMask> = if num_cogs > 1 {
        cogs.iter()
            .map(|c| {
                c.index.ifds.get(ifd_idx).map_or(decode_mask, |asset_ifd| {
                    decode_mask_for_ifd(asset_ifd, return_mask)
                })
            })
            .collect()
    } else {
        Vec::new()
    };
    let band_scale_offsets = super::resolved_grid::collect_band_scale_offsets(cogs, None);

    let native_dem_dxy: Option<(f32, f32)> = if native_preview {
        let full = primary.index.full_res();
        let rx = full.pixel_to_crs.a.hypot(full.pixel_to_crs.d) * (full.width as f64) / (w as f64);
        let ry = full.pixel_to_crs.b.hypot(full.pixel_to_crs.e) * (full.height as f64) / (h as f64);
        Some((rx.max(1e-9) as f32, ry.max(1e-9) as f32))
    } else {
        None
    };
    let (ground_meters_scale, is_geographic_crs): (Option<(f64, f64)>, bool) = if native_preview {
        if (crs.is_geographic() || crs == cogzilla_proj::CrsModel::WEB_MERCATOR)
            && primary.index.is_georeferenced()
        {
            let full = primary.index.full_res();
            let wb = crs
                .wgs84_bounds(
                    &full.pixel_to_crs,
                    full.gcp_poly.as_deref(),
                    full.width,
                    full.height,
                )
                .to_unwrapped_bounds()
                .to_array();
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
    } else if *dst_crs == cogzilla_proj::CrsModel::WEB_MERCATOR {
        let c = cogzilla_proj::mercator_cos_lat(0.5 * (bbox[1] + bbox[3]));
        (Some((c, c)), false)
    } else {
        (None, false)
    };

    let gpu_ctx = engine
        .gpu
        .get()
        .filter(|_| !widen_kernel && oblique.is_none())
        .map(|g| {
            let asset_ids: Vec<u64> = cogs.iter().map(|c| c.id).collect();
            (
                Arc::clone(g),
                Arc::clone(&engine.stats),
                primary.id,
                asset_ids,
            )
        });
    let bulk_gpu_async_inputs = (w * h > 512 * 512 && fused_stats.is_none())
        .then(|| {
            gpu_ctx.as_ref().map(|g| {
                (
                    g.clone(),
                    planar_bands.clone(),
                    band_scale_offsets.clone(),
                    asset_decode_masks.clone(),
                )
            })
        })
        .flatten();

    macro_rules! build_sampler {
        ($probe:expr, $planar:expr, $scale:expr, $unscale:expr, $coord:expr, $ring:expr, $tiles:expr $(,)?) => {{
            let mut sampler = BboxSampler::new(BboxSamplerParams {
                probe: $probe,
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
                planar_bands: $planar,
                band_scale_offsets: $scale,
                apply_source_unscale: $unscale,
                nodata_override,
                resample,
                direct_grid,
                integer_source,
                footprint_sx,
                footprint_sy,
                oblique,
                widen_kernel,
                native_dem_dxy,
                dlx,
                dly,
                ground_meters_scale,
                is_geographic_crs,
                coord_map: $coord,
                halo_ring: $ring,
                cog_tiles: $tiles,
            });
            sampler.straight_alpha = straight_alpha.and(alpha_band_info);
            sampler
        }};
    }
    let adjusted_style = match visual_style(bands, cogs, format, custom_lut.is_some()) {
        std::borrow::Cow::Owned(style) => Some(style),
        std::borrow::Cow::Borrowed(_) => None,
    };
    #[derive(Clone, Copy)]
    enum DispatchMode {
        Float(OutputFormat),
        Rgba,
    }
    let dispatch_mode = match format {
        OutputFormat::RawF32 | OutputFormat::RawF64 => DispatchMode::Float(OutputFormat::RawF32),
        OutputFormat::Npy | OutputFormat::NpyF64 => DispatchMode::Float(OutputFormat::Npy),
        OutputFormat::Png
        | OutputFormat::Webp { .. }
        | OutputFormat::Avif { .. }
        | OutputFormat::Jxl { .. }
        | OutputFormat::Jpeg { .. }
        | OutputFormat::RawRgba => DispatchMode::Rgba,
    };
    let ring_cpu = halo_ring.clone();
    let render_cpu = move |probe: &cogzilla_rt::work::CancelProbe,
                           coord_map: BboxCoordMap,
                           cog_tiles: Vec<Vec<Option<Arc<cogzilla_codec::DecodedTile>>>>,
                           bands: &RenderStyle,
                           custom_lut: Option<&CustomColormapLookup>,
                           color_formula: Option<&ColorFormula>,
                           prior_gpu_declined: bool|
          -> Result<BboxRenderOutput, TilerError> {
        let apply_source_unscale =
            should_apply_source_unscale(unscale, bands, format, custom_lut, &band_scale_offsets);
        let sampler = build_sampler!(
            probe.clone(),
            &planar_bands,
            &band_scale_offsets,
            apply_source_unscale,
            &coord_map,
            ring_cpu.as_deref(),
            &cog_tiles,
        );
        let continuous_alpha = sampler.sample_continuous_alpha(alpha_band_info);
        let mut gpu_decision = if prior_gpu_declined {
            GpuDecision::Declined
        } else {
            GpuDecision::NotAttempted
        };

        let make_dispatcher = |gpu, primary_id, asset_ids, gpu_format| GpuBboxDispatcher {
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

        if let DispatchMode::Float(gpu_format) = dispatch_mode {
            if !(mosaic_rgb && continuous_alpha.is_some())
                && !prior_gpu_declined
                && let Some((ref gpu, ref stats, primary_id, ref asset_ids)) = gpu_ctx
            {
                let dispatcher = make_dispatcher(gpu, primary_id, asset_ids, gpu_format);
                if let Some(raw) = dispatcher.try_f32(bands) {
                    stats
                        .gpu_dispatches
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return match output_target {
                        BboxOutputTarget::F32Slab => Ok(BboxRenderOutput::F32Slab(
                            crate::cog_reader::raw_f32_bytes_to_slab(
                                &raw,
                                bands.output_bands(),
                                w * h,
                            )?,
                            ExecutionReceipt::gpu(),
                        )),
                        BboxOutputTarget::Encoded | BboxOutputTarget::MosaicRgb => {
                            Ok(BboxRenderOutput::Bytes(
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
                            ))
                        }
                    };
                }
                gpu_decision = dispatcher.fallback_decision();
            }
            return render_cpu_fallback(
                &sampler,
                true,
                output_target,
                bands,
                bands,
                w,
                h,
                format,
                return_mask,
                custom_lut,
                color_formula,
                continuous_alpha.as_deref(),
                gpu_decision,
            );
        }

        let visual_bands = adjusted_style.as_ref().unwrap_or(bands);

        if !prior_gpu_declined
            && continuous_alpha.is_none()
            && matches!(dispatch_mode, DispatchMode::Rgba)
            && let Some((ref gpu, ref stats, primary_id, ref asset_ids)) = gpu_ctx
        {
            let dispatcher = make_dispatcher(gpu, primary_id, asset_ids, format);
            if let Some(bytes) = dispatcher.try_rgba(visual_bands) {
                stats
                    .gpu_dispatches
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(BboxRenderOutput::Bytes(bytes, ExecutionReceipt::gpu()));
            }
            gpu_decision = dispatcher.fallback_decision();
        }

        render_cpu_fallback(
            &sampler,
            false,
            output_target,
            bands,
            visual_bands,
            w,
            h,
            format,
            return_mask,
            custom_lut,
            color_formula,
            continuous_alpha.as_deref(),
            gpu_decision,
        )
    };

    if w * h > 512 * 512 {
        let bands_owned = bands.clone();
        let lut_owned = custom_lut.cloned();
        let cf_owned = color_formula.cloned();
        if let Some((
            (gpu, stats, primary_id, asset_ids),
            planar_bands_async,
            band_scale_offsets_async,
            asset_decode_masks_p1,
        )) = bulk_gpu_async_inputs
        {
            let visual_bands_owned =
                visual_style(&bands_owned, cogs, format, lut_owned.is_some()).into_owned();
            let planar_bands_p1 = planar_bands_async.clone();
            let band_scale_offsets_p1 = band_scale_offsets_async.clone();
            let gpu_p1 = Arc::clone(&gpu);
            let bands_p1 = bands_owned.clone();
            let visual_p1 = visual_bands_owned.clone();
            let lut_p1 = lut_owned.clone();
            let cf_p1 = cf_owned.clone();
            let ring_p1 = halo_ring.clone();

            struct BulkGpuAwaitState {
                prepared: crate::gpu::PreparedGpuBboxJob,
                coord_map: BboxCoordMap,
                cog_tiles: Vec<Vec<Option<Arc<cogzilla_codec::DecodedTile>>>>,
                continuous_alpha: Option<Vec<f32>>,
            }
            enum BulkGpuPhase1 {
                AwaitGpu(Box<BulkGpuAwaitState>),
                Done(Result<BboxRenderOutput, TilerError>),
            }

            let phase1 = admission
                .run(engine, move |probe| {
                    let apply_source_unscale = should_apply_source_unscale(
                        unscale,
                        &bands_p1,
                        format,
                        lut_p1.as_ref(),
                        &band_scale_offsets_p1,
                    );
                    let continuous_alpha;
                    let (prepared_opt, prepare_declined) = {
                        let sampler = build_sampler!(
                            probe.clone(),
                            &planar_bands_p1,
                            &band_scale_offsets_p1,
                            apply_source_unscale,
                            &coord_map,
                            ring_p1.as_deref(),
                            &cog_tiles,
                        );
                        continuous_alpha = sampler.sample_continuous_alpha(alpha_band_info);
                        let dispatcher = |gpu_format| GpuBboxDispatcher {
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
                        match dispatch_mode {
                            DispatchMode::Float(_) if mosaic_rgb && continuous_alpha.is_some() => {
                                (None, false)
                            }
                            DispatchMode::Float(gpu_format) => {
                                let dispatcher = dispatcher(gpu_format);
                                let prepared = dispatcher.try_prepare_f32(&bands_p1);
                                let declined = prepared.is_none() && dispatcher.attempted.get();
                                (prepared, declined)
                            }
                            DispatchMode::Rgba if continuous_alpha.is_none() => {
                                let dispatcher = dispatcher(format);
                                let prepared = dispatcher.try_prepare_rgba(&visual_p1);
                                let declined = prepared.is_none() && dispatcher.attempted.get();
                                (prepared, declined)
                            }
                            DispatchMode::Rgba => (None, false),
                        }
                    };
                    if let Some(prepared) = prepared_opt {
                        Ok(BulkGpuPhase1::AwaitGpu(Box::new(BulkGpuAwaitState {
                            prepared,
                            coord_map,
                            cog_tiles,
                            continuous_alpha,
                        })))
                    } else {
                        Ok(BulkGpuPhase1::Done(render_cpu(
                            probe,
                            coord_map,
                            cog_tiles,
                            &bands_p1,
                            lut_p1.as_ref(),
                            cf_p1.as_ref(),
                            prepare_declined,
                        )))
                    }
                })
                .await?;

            match phase1 {
                BulkGpuPhase1::Done(res) => return res,
                BulkGpuPhase1::AwaitGpu(state) => {
                    let BulkGpuAwaitState {
                        prepared,
                        coord_map,
                        cog_tiles,
                        continuous_alpha,
                    } = *state;
                    // Phase 2: await GPU completion with ZERO heavy_lane / cpu_render permits held.
                    let direct_npy_mask = (format == OutputFormat::Npy
                        && continuous_alpha.is_none())
                    .then_some(return_mask);
                    let completed = gpu
                        .await_prepared_bbox_job(
                            prepared,
                            direct_npy_mask,
                            admission.work_class(),
                            admission.guard(),
                        )
                        .await;
                    // Phase 3: reacquire heavy_lane + cpu_render permits for encoding or CPU fallback.
                    let working_mem_p3 = Arc::clone(&engine.working_mem);
                    let ring_p3 = halo_ring.clone();
                    return admission
                        .run(engine, move |probe| {
                            if let Some(completed) = completed {
                                stats
                                    .gpu_dispatches
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let pre_encoded_npy = completed.is_pre_encoded_npy();
                                let raw = gpu.finish_prepared_bbox_job(completed, &working_mem_p3);
                                if output_target == BboxOutputTarget::F32Slab
                                    && matches!(dispatch_mode, DispatchMode::Float(_))
                                    && !pre_encoded_npy
                                {
                                    return Ok(BboxRenderOutput::F32Slab(
                                        crate::cog_reader::raw_f32_bytes_to_slab(
                                            &raw,
                                            bands_owned.output_bands(),
                                            w * h,
                                        )?,
                                        ExecutionReceipt::gpu(),
                                    ));
                                }
                                let bytes = if matches!(dispatch_mode, DispatchMode::Float(_))
                                    && !pre_encoded_npy
                                {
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
                                return Ok(BboxRenderOutput::Bytes(bytes, ExecutionReceipt::gpu()));
                            }
                            let apply_source_unscale = should_apply_source_unscale(
                                unscale,
                                &bands_owned,
                                format,
                                lut_owned.as_ref(),
                                &band_scale_offsets_async,
                            );
                            let sampler = build_sampler!(
                                probe.clone(),
                                &planar_bands_async,
                                &band_scale_offsets_async,
                                apply_source_unscale,
                                &coord_map,
                                ring_p3.as_deref(),
                                &cog_tiles,
                            );
                            render_cpu_fallback(
                                &sampler,
                                matches!(dispatch_mode, DispatchMode::Float(_)),
                                output_target,
                                &bands_owned,
                                &visual_bands_owned,
                                w,
                                h,
                                format,
                                return_mask,
                                lut_owned.as_ref(),
                                cf_owned.as_ref(),
                                continuous_alpha.as_deref(),
                                GpuDecision::Declined,
                            )
                        })
                        .await;
                }
            }
        }

        admission
            .run(engine, move |probe| {
                render_cpu(
                    probe,
                    coord_map,
                    cog_tiles,
                    &bands_owned,
                    lut_owned.as_ref(),
                    cf_owned.as_ref(),
                    false,
                )
            })
            .await
    } else {
        render_cpu(
            &crate::work::current_cancel_probe(),
            coord_map,
            cog_tiles,
            bands,
            custom_lut,
            color_formula,
            false,
        )
    }
}

fn should_apply_source_unscale(
    unscale: bool,
    bands: &RenderStyle,
    format: OutputFormat,
    custom_lut: Option<&CustomColormapLookup>,
    band_scale_offsets: &[(f64, f64)],
) -> bool {
    unscale
        && (custom_lut.is_some_and(|l| l.keys() == cogzilla_kernel::ColormapKeys::Raw)
            || !bands.can_fold_unscale(format, |b1| {
                band_scale_offsets
                    .get(usize::from(b1.saturating_sub(1)))
                    .copied()
                    .unwrap_or((1.0, 0.0))
            }))
}

#[allow(clippy::too_many_arguments)]
fn render_cpu_fallback(
    sampler: &BboxSampler<'_>,
    is_float: bool,
    output_target: BboxOutputTarget,
    bands: &RenderStyle,
    visual_bands: &RenderStyle,
    w: usize,
    h: usize,
    format: OutputFormat,
    return_mask: bool,
    custom_lut: Option<&CustomColormapLookup>,
    color_formula: Option<&ColorFormula>,
    continuous_alpha: Option<&[f32]>,
    gpu_decision: GpuDecision,
) -> Result<BboxRenderOutput, TilerError> {
    let receipt = ExecutionReceipt::fused_cpu(gpu_decision);
    if is_float {
        if output_target == BboxOutputTarget::MosaicRgb
            && let Some(alpha) = continuous_alpha
            && let RenderStyle::Rgb {
                bands_1based,
                require_all_valid,
                ..
            } = bands
        {
            let mut values = Vec::with_capacity(4 * w * h);
            for &b in bands_1based {
                sampler.probe.check()?;
                let refs = sampler.band_refs(b);
                let src = sampler.make_src(&refs);
                let plane = if let Some(info) = sampler.straight_alpha {
                    sampler.sample_weighted_color(&src, info, alpha)
                } else {
                    sampler.sample_plane(&src)
                };
                values.extend(plane);
            }
            if *require_all_valid {
                super::mask_expression_outputs(&mut values, w * h);
            }
            values.extend_from_slice(alpha);
            return Ok(BboxRenderOutput::Bytes(
                crate::encode::f32_slice_to_le_bytes(&values),
                receipt,
            ));
        }
        let slab = render_cpu_f32_slab(sampler, bands, return_mask, custom_lut)?;
        if output_target == BboxOutputTarget::F32Slab {
            return Ok(BboxRenderOutput::F32Slab(slab, receipt));
        }
        let raw = f32_slab_to_le_bytes(&slab);
        let bytes = encode_f32_float_sink(
            raw,
            bands.output_bands(),
            h,
            w,
            format,
            continuous_alpha,
            return_mask,
        )?;
        return Ok(BboxRenderOutput::Bytes(bytes, receipt));
    }
    let bytes = render_cpu_rgba(
        sampler,
        visual_bands,
        format,
        return_mask,
        custom_lut,
        color_formula,
        continuous_alpha,
    )?;
    Ok(BboxRenderOutput::Bytes(bytes, receipt))
}

#[cfg(test)]
mod tests;
