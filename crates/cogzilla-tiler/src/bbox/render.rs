//! Core bbox/preview pixel rendering (GPU fast paths + CPU fallback).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColorFormula, CustomColormap, OutputFormat};
use cogzilla_zonal::{HistDtype, StatsOptions};

use crate::band_stats::gpu_band_stats_to_json;
use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::plan::RenderStyle;
use crate::error::TilerError;

use super::coord_map::BboxCoordMap;
use super::core::BboxRenderRequest;
use super::cpu_render::{render_cpu_raw_f32, render_cpu_rgba};
use crate::exact_f64::fetch_blocks_for_mask_mode;
use super::geom::BboxGridGeom;
use super::gpu_dispatch::GpuBboxDispatcher;
use super::sampler::{BboxSampler, BboxSamplerParams};

pub(super) enum BboxRenderOutput {
    Bytes(Bytes, crate::plan::RenderPath),
    Stats(serde_json::Value),
}

fn validate_and_collect_planar_bands(
    bands: &RenderStyle,
    max_bands: u16,
    is_single_planar: bool,
) -> Result<Vec<u16>, TilerError> {
    let mut planar_bands = Vec::new();
    let mut check_band = |b_1based: u16| -> Result<(), TilerError> {
        let b0 = b_1based.saturating_sub(1);
        if b_1based == 0 || b0 >= max_bands {
            return Err(TilerError::BadRequest(format!(
                "band {} out of range (dataset has {} bands)",
                b_1based, max_bands
            )));
        }
        if is_single_planar && !planar_bands.contains(&b0) {
            planar_bands.push(b0);
        }
        Ok(())
    };
    match bands {
        RenderStyle::Dem { math: Some(prog), .. } | RenderStyle::Terrain { math: Some(prog), .. } => {
            for &b in &prog.used_bands {
                check_band(b)?;
            }
        }
        RenderStyle::SingleBand { band_1based, .. }
        | RenderStyle::Terrain { band_1based, .. }
        | RenderStyle::Dem { band_1based, .. }
        | RenderStyle::Complex { band_1based, .. } => check_band(*band_1based)?,
        RenderStyle::Spectral { expr, bands_1based, .. } => {
            for &b in &bands_1based[..expr.required_bands()] {
                check_band(b)?;
            }
        }
        RenderStyle::SarRgb { bands_1based, .. }
        | RenderStyle::ComplexCoherence { bands_1based, .. } => {
            check_band(bands_1based[0])?;
            check_band(bands_1based[1])?;
        }
        RenderStyle::Rgb { bands_1based, .. } | RenderStyle::LuptonRgb { bands_1based, .. } => {
            for &b in bands_1based {
                check_band(b)?;
            }
        }
        RenderStyle::Pansharpen {
            bands_1based,
            band_count,
            ..
        } => {
            for &b in &bands_1based[..usize::from(*band_count)] {
                check_band(b)?;
            }
        }
        RenderStyle::ExprVm { prog, .. } => {
            for &b in &prog.used_bands {
                check_band(b)?;
            }
        }
        RenderStyle::ExprRgb { progs, .. } => {
            for prog in progs {
                for &b in &prog.used_bands {
                    check_band(b)?;
                }
            }
        }
        RenderStyle::ExprMulti { progs } => {
            for prog in progs {
                for &b in &prog.used_bands {
                    check_band(b)?;
                }
            }
        }
        RenderStyle::MultiBand { bands_1based } | RenderStyle::Speckle { bands_1based, .. } => {
            for &b in bands_1based {
                check_band(b)?;
            }
        }
        RenderStyle::Vector { band_1based, math, .. } => {
            if let Some(prog) = math {
                for &b in &prog.used_bands {
                    check_band(b)?;
                }
            } else {
                check_band(*band_1based)?;
            }
        }
    }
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
            OutputFormat::Png | OutputFormat::Webp { .. } | OutputFormat::RawRgba | OutputFormat::Npy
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
        let mut indices = Vec::with_capacity(
            grid_len * if is_single_planar { planar_bands.len().max(1) } else { 1 },
        );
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
    let gpu_ifd_idx = if !return_mask && cogzilla_io::ifd_has_alpha_or_mask(ifd) {
        ifd_idx | 0x8000
    } else {
        ifd_idx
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
    let ground_meters_scale: Option<(f64, f64)> = if native_preview {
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
                Some(cogzilla_proj::Ellipsoid::WGS84.meters_per_degree(mid_lat))
            } else {
                let c = mid_lat.to_radians().cos().max(1e-6);
                Some((c, c))
            }
        } else {
            None
        }
    } else if dst_crs.is_geographic() {
        Some(cogzilla_proj::Ellipsoid::WGS84.meters_per_degree(0.5 * (bbox[1] + bbox[3])))
    } else if matches!(dst_crs, cogzilla_proj::CrsModel::Epsg3857) {
        let c = cogzilla_proj::mercator_cos_lat(0.5 * (bbox[1] + bbox[3]));
        Some((c, c))
    } else {
        None
    };

    let gpu_ctx = engine.gpu.as_ref().filter(|_| !widen_kernel).map(|g| {
        let asset_ids: Vec<u64> = cogs.iter().map(|c| c.id).collect();
        (Arc::clone(g), Arc::clone(&engine.stats), primary.id, asset_ids)
    });

    let render_cpu = move |coord_map: BboxCoordMap,
                           cog_tiles: Vec<Vec<Option<Arc<cogzilla_codec::DecodedTile>>>>,
                           bands: &RenderStyle,
                           custom_lut: Option<&CustomColormap>,
                           color_formula: Option<&ColorFormula>,
                           fused_stats: Option<(&StatsOptions, &str)>|
          -> BboxRenderOutput {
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
            widen_kernel,
            native_dem_dxy,
            dlx,
            dly,
            ground_meters_scale,
            coord_map: &coord_map,
            cog_tiles: &cog_tiles,
        });
        let continuous_alpha = sampler.sample_continuous_alpha(alpha_band_info);

        if matches!(format, OutputFormat::RawF32 | OutputFormat::Npy) {
            if let Some((ref gpu, ref stats, primary_id, ref asset_ids)) = gpu_ctx {
                let dispatcher = GpuBboxDispatcher {
                    gpu,
                    sampler: &sampler,
                    coords: coord_map.as_gpu_source(w, h),
                    primary_id,
                    asset_ids,
                    ifd_idx,
                    gpu_ifd_idx,
                    format,
                    return_mask,
                    custom_lut,
                    color_formula,
                };
                if format == OutputFormat::RawF32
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
                        stats
                            .gpu_dispatches
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        return BboxRenderOutput::Stats(gpu_band_stats_to_json(
                            &gs,
                            w * h,
                            desc,
                            sopts,
                            sopts.hist_dtype.unwrap_or(HistDtype::Float32),
                            None,
                        ));
                    }
                }
                if let Some(raw) = dispatcher.try_f32(bands) {
                    stats
                        .gpu_dispatches
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return BboxRenderOutput::Bytes(
                        if format == OutputFormat::Npy {
                            cogzilla_kernel::wrap_raw_f32_as_npy_with_alpha_mask(
                                raw,
                                bands.output_bands(),
                                h as u32,
                                w as u32,
                                continuous_alpha.as_deref(),
                                return_mask,
                            )
                        } else {
                            raw
                        },
                        crate::plan::RenderPath::Gpu,
                    );
                }
            }
            let raw = render_cpu_raw_f32(&sampler, bands, custom_lut);
            return BboxRenderOutput::Bytes(
                if format == OutputFormat::Npy {
                    cogzilla_kernel::wrap_raw_f32_as_npy_with_alpha_mask(
                        raw,
                        bands.output_bands(),
                        h as u32,
                        w as u32,
                        continuous_alpha.as_deref(),
                        return_mask,
                    )
                } else {
                    raw
                },
                crate::plan::RenderPath::FusedCpu,
            );
        }

        let visual_bands: std::borrow::Cow<'_, RenderStyle> = match bands {
            RenderStyle::SingleBand {
                band_1based,
                rescale,
                colormap,
            } => {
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
                        custom_lut.is_some(),
                    )
                });
                if eff_rescale != *rescale {
                    std::borrow::Cow::Owned(RenderStyle::SingleBand {
                        band_1based: *band_1based,
                        rescale: eff_rescale,
                        colormap: *colormap,
                    })
                } else {
                    std::borrow::Cow::Borrowed(bands)
                }
            }
            _ => std::borrow::Cow::Borrowed(bands),
        };

        if continuous_alpha.is_none()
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
                ifd_idx,
                gpu_ifd_idx,
                format,
                return_mask,
                custom_lut,
                color_formula,
            };
            if let Some(bytes) = dispatcher.try_rgba(&visual_bands) {
                stats
                    .gpu_dispatches
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return BboxRenderOutput::Bytes(bytes, crate::plan::RenderPath::Gpu);
            }
        }

        BboxRenderOutput::Bytes(
            render_cpu_rgba(
                &sampler,
                &visual_bands,
                format,
                return_mask,
                custom_lut,
                color_formula,
                continuous_alpha.as_deref(),
            ),
            crate::plan::RenderPath::FusedCpu,
        )
    };

    if w * h > 512 * 512 {
        let bands_owned = bands.clone();
        let lut_owned = custom_lut.cloned();
        let cf_owned = color_formula.cloned();
        let stats_owned = fused_stats.map(|(o, d)| (o.clone(), d.to_string()));
        let out = engine
            .run_heavy_cpu(move || {
                render_cpu(
                    coord_map,
                    cog_tiles,
                    &bands_owned,
                    lut_owned.as_ref(),
                    cf_owned.as_ref(),
                    stats_owned.as_ref().map(|(o, d)| (o, d.as_str())),
                )
            })
            .await;
        Ok(out)
    } else {
        Ok(render_cpu(
            coord_map,
            cog_tiles,
            bands,
            custom_lut,
            color_formula,
            fused_stats,
        ))
    }
}
