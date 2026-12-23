//! Multi-asset pansharpening: GPU dual-grid fast path + CPU strip-streaming fallback (HPM/Brovey/IHS/etc.).

use std::sync::Arc;
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
use std::sync::atomic::Ordering;

use crate::PolygonMask;
use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColorFormula, ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
use futures_util::future::try_join;

use crate::bbox::core::{BboxRenderRequest, render_same_grid_bbox_preleased};
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
use crate::bbox::grid::cogs_share_base_grid;
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
use crate::bbox::resolved_grid::{ResolvedCogGrid, resolve_grid_with_ortho};
use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::encode::encode_rgba_output;
use crate::error::TilerError;
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
use crate::gpu::GpuBackend;
use crate::ortho::OrthoOptions;
use crate::plan::RenderStyle;

use super::{le_bytes_to_f32_vec, pad_bbox_for_halo, slot_band_at, wrap_raw_or_npy};

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
fn build_band_source<'a>(
    grid: &'a ResolvedCogGrid,
    refs: &'a [Option<&'a cogzilla_codec::DecodedBand>],
    sc: f64,
    off: f64,
    nodata_override: Option<f64>,
) -> cogzilla_kernel::BandSource<'a> {
    cogzilla_kernel::BandSource::new(
        grid.ifd_width,
        grid.ifd_height,
        grid.ifd_tile_width,
        grid.ifd_tile_height,
        grid.tx0,
        grid.ty0,
        grid.grid_w,
        grid.grid_h,
        refs,
    )
    .with_nodata_override(nodata_override)
    .with_scale_offset_f64(sc, off)
}

pub(crate) struct PansharpenStripParams<'a> {
    pub asset_bands: Option<&'a [u16]>,
    pub eff_bbox: [f64; 4],
    pub eff_crs: &'a CrsModel,
    pub w: usize,
    pub h: usize,
    pub poly_mask: Option<&'a PolygonMask>,
    pub bands_1based: &'a [u16; 5],
    pub band_count: u8,
    pub params: &'a cogzilla_kernel::PansharpenParams,
    pub ms_resample: ResampleMode,
    pub pan_resample: ResampleMode,
    pub rescale_min: [f32; 3],
    pub rescale_max: [f32; 3],
    pub format: OutputFormat,
    pub nodata_override: Option<f64>,
    pub color_formula: Option<&'a ColorFormula>,
    pub return_mask: bool,
    pub unscale: bool,
    pub ortho: &'a OrthoOptions,
}

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
async fn try_render_pansharpen_gpu<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    p: &PansharpenStripParams<'_>,
) -> Result<Option<Bytes>, TilerError> {
    let PansharpenStripParams {
        asset_bands,
        eff_bbox,
        eff_crs,
        w,
        h,
        poly_mask,
        bands_1based,
        band_count,
        params,
        ms_resample,
        pan_resample,
        rescale_min,
        rescale_max,
        format,
        nodata_override,
        color_formula,
        return_mask,
        unscale,
        ortho,
    } = *p;
    let Some(gpu) = ctx.gpu.as_deref() else {
        return Ok(None);
    };
    if !matches!(
        format,
        OutputFormat::RawF32
            | OutputFormat::RawF64
            | OutputFormat::Npy
            | OutputFormat::NpyF64
            | OutputFormat::Png
            | OutputFormat::Webp { .. }
            | OutputFormat::Avif { .. }
            | OutputFormat::Jxl { .. }
            | OutputFormat::Jpeg { .. }
            | OutputFormat::RawRgba
    ) {
        return Ok(None);
    }

    let count = usize::from(band_count);
    let ms_count = count.saturating_sub(1);
    let ms_slot_cogs: Vec<Arc<OpenedCog>> = bands_1based[..ms_count]
        .iter()
        .map(|&b1| cogs[(b1 - 1) as usize].clone())
        .collect();
    let ms_src_bands: Vec<u16> = bands_1based[..ms_count]
        .iter()
        .map(|&b1| slot_band_at(asset_bands, b1))
        .collect();
    let ms_cogs: Vec<Arc<OpenedCog>> = if ms_slot_cogs
        .iter()
        .all(|c| Arc::ptr_eq(c, &ms_slot_cogs[0]))
    {
        vec![ms_slot_cogs[0].clone()]
    } else if cogs_share_base_grid(&ms_slot_cogs) {
        ms_slot_cogs
    } else {
        return Ok(None);
    };

    let pan_b1 = bands_1based[count - 1];
    let pan_cogs = [cogs[(pan_b1 - 1) as usize].clone()];
    let pan_src_band = [slot_band_at(asset_bands, pan_b1)];

    let affine = OrthoOptions::default();
    let (ms_grid_opt, pan_grid_opt) = try_join(
        resolve_grid_with_ortho(
            ctx,
            &ms_cogs,
            &ms_src_bands,
            &crate::bbox::resolved_grid::ResolveCogGridRequest {
                bbox: eff_bbox,
                dst_crs: eff_crs,
                w,
                h,
                poly_mask,
                resample: ms_resample,
                return_mask,
            },
            if ms_cogs[0].index.rpc.is_some() {
                ortho
            } else {
                &affine
            },
        ),
        resolve_grid_with_ortho(
            ctx,
            &pan_cogs,
            &pan_src_band,
            &crate::bbox::resolved_grid::ResolveCogGridRequest {
                bbox: eff_bbox,
                dst_crs: eff_crs,
                w,
                h,
                poly_mask,
                resample: pan_resample,
                return_mask,
            },
            if pan_cogs[0].index.rpc.is_some() {
                ortho
            } else {
                &affine
            },
        ),
    )
    .await?;
    let (Some(ms_grid), Some(pan_grid)) = (ms_grid_opt, pan_grid_opt) else {
        return Ok(None);
    };
    if ms_grid.widen_kernel
        || pan_grid.widen_kernel
        || ms_grid.coord_map.widens_on_gpu(ms_resample, w, h)
        || pan_grid.coord_map.widens_on_gpu(pan_resample, w, h)
    {
        return Ok(None);
    }

    let ms_refs: Vec<_> = (0..ms_count)
        .map(|slot| ms_grid.band_source_refs(slot, nodata_override, unscale))
        .collect();
    let ms_srcs: Vec<_> = ms_refs
        .iter()
        .map(|(refs, sc, off)| build_band_source(&ms_grid, refs, *sc, *off, nodata_override))
        .collect();
    let (pan_refs, pan_sc, pan_off) = pan_grid.band_source_refs(0, nodata_override, unscale);
    let pan_src = build_band_source(&pan_grid, &pan_refs, pan_sc, pan_off, nodata_override);

    let ms_cache_key = ms_grid
        .bound_planes
        .single_cog
        .then(|| {
            GpuBackend::multiband_key(
                ms_grid.primary_id,
                ms_grid.ifd_idx,
                ms_grid.decode_mask,
                &ms_src_bands,
                &ms_srcs,
            )
        })
        .flatten();

    let work_class = crate::gpu_types::GpuWorkClass::for_render(w.saturating_mul(h), false);
    crate::work::current_cancel_probe().check()?;
    let gpu_out = gpu
        .try_render_pansharpen_dual_async(
            &crate::gpu_types::PansharpenDualRequest {
                ms_cache_key,
                ms_coords: ms_grid.coord_map.as_gpu_source(w, h),
                ms_srcs: &ms_srcs,
                pan_cog_id: pan_grid.primary_id,
                pan_ifd_idx: pan_grid.ifd_idx,
                pan_decode_mask: pan_grid.decode_mask,
                pan_band0: pan_src_band[0].saturating_sub(1),
                pan_coords: pan_grid.coord_map.as_gpu_source(w, h),
                pan_src: &pan_src,
                params,
                ms_resample,
                pan_resample,
                rescale_min,
                rescale_max,
                format,
                color_formula,
                return_mask,
            },
            work_class,
            &ctx.working_mem,
        )
        .await;
    crate::work::current_cancel_probe().check()?;
    let Some(bytes) = gpu_out else {
        return Ok(None);
    };

    ctx.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
    Ok(Some(wrap_raw_or_npy(bytes, 3, w, h, format, return_mask)?))
}

fn write_pan_rgb_chunk(
    is_float: bool,
    out_planes: &mut [Vec<f32>; 3],
    rgba: &mut [u8],
    dst_off: usize,
    rgb: [&[f32]; 3],
    ramps: [cogzilla_raster::RescaleSpec; 3],
) {
    let [r, g, b] = rgb;
    let len = r.len();
    if is_float {
        out_planes[0][dst_off..dst_off + len].copy_from_slice(r);
        out_planes[1][dst_off..dst_off + len].copy_from_slice(g);
        out_planes[2][dst_off..dst_off + len].copy_from_slice(b);
    } else {
        for i in 0..len {
            let (ro, go, bo) = (r[i], g[i], b[i]);
            if ro.is_finite() && go.is_finite() && bo.is_finite() {
                let px = (dst_off + i) * 4;
                rgba[px] = ramps[0].apply_u8(ro);
                rgba[px + 1] = ramps[1].apply_u8(go);
                rgba[px + 2] = ramps[2].apply_u8(bo);
                rgba[px + 3] = 255;
            }
        }
    }
}

#[cfg(test)]
pub(crate) async fn render_pansharpen_strips<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    p: &PansharpenStripParams<'_>,
) -> Result<Bytes, TilerError> {
    Ok(render_pansharpen_strips_with_receipt(ctx, cogs, p).await?.0)
}

pub(crate) async fn render_pansharpen_strips_with_receipt<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    p: &PansharpenStripParams<'_>,
) -> Result<(Bytes, crate::dispatch::ExecutionReceipt), TilerError> {
    let PansharpenStripParams {
        asset_bands,
        eff_bbox,
        eff_crs,
        w,
        h,
        poly_mask,
        bands_1based,
        band_count,
        params,
        ms_resample,
        pan_resample,
        rescale_min,
        rescale_max,
        format,
        nodata_override,
        color_formula,
        return_mask,
        unscale,
        ortho,
    } = *p;

    let count = usize::from(band_count);
    let mut eff_params = *params;
    if eff_params.method == cogzilla_kernel::PansharpenMethod::Hpm
        && eff_params.hpm_ratio < 1.0
        && cogs.len() >= count
    {
        let ms_cog = &cogs[usize::from(bands_1based[0].saturating_sub(1)).min(cogs.len() - 1)];
        let pan_cog =
            &cogs[usize::from(bands_1based[count - 1].saturating_sub(1)).min(cogs.len() - 1)];
        if (
            ms_cog.index.geo_keys.projected_cs_type,
            ms_cog.index.geo_keys.geographic_type,
        ) == (
            pan_cog.index.geo_keys.projected_cs_type,
            pan_cog.index.geo_keys.geographic_type,
        ) {
            let (ms_rx, ms_ry) = ms_cog.index.full_res().pixel_resolution();
            let (pan_rx, pan_ry) = pan_cog.index.full_res().pixel_resolution();
            let (ms_g, pan_g) = (0.5 * (ms_rx + ms_ry), 0.5 * (pan_rx + pan_ry));
            if ms_g.is_finite() && pan_g.is_finite() && pan_g > 0.0 && ms_g >= pan_g {
                eff_params = eff_params.with_hpm_ratio((ms_g / pan_g) as f32);
            }
        }
    }
    let halo = eff_params.hpm_halo();
    let strip_h = if w.saturating_mul(h) > 512 * 512 {
        256
    } else {
        h
    };
    let dly = (eff_bbox[3] - eff_bbox[1]) / (h.max(1) as f64);
    let is_float = matches!(
        format,
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
    );
    let ramps = cogzilla_raster::RescaleSpec::rgb(rescale_min, rescale_max);

    let npix = w * h;
    // Admit both backends once for the full output plus one strip. Float outputs peak at
    // 2× full RGB planes during encode (`out_planes` -> flattened/NPY buffer, plus optional
    // NPY mask plane; #3397).
    let out_bytes_per_px: usize = if is_float {
        if matches!(format, OutputFormat::Npy | OutputFormat::NpyF64) && return_mask {
            28
        } else {
            24
        }
    } else {
        4
    };
    let out_bytes =
        cogzilla_rt::checked_working_bytes(&[npix, out_bytes_per_px]).ok_or_else(|| {
            TilerError::Work(
                ctx.working_mem
                    .reject_too_large_at(cogzilla_rt::WorkingMemorySite::Pansharpen, u64::MAX),
            )
        })?;
    let strip_bytes =
        cogzilla_rt::checked_working_bytes(&[w, strip_h, count, 4, 2]).ok_or_else(|| {
            TilerError::Work(
                ctx.working_mem
                    .reject_too_large_at(cogzilla_rt::WorkingMemorySite::Pansharpen, u64::MAX),
            )
        })?;
    let pan_est_bytes = out_bytes.checked_add(strip_bytes).ok_or_else(|| {
        TilerError::Work(
            ctx.working_mem
                .reject_too_large_at(cogzilla_rt::WorkingMemorySite::Pansharpen, u64::MAX),
        )
    })?;
    let _pan_lease = if pan_est_bytes > crate::context::WORKING_MEM_RESERVE_THRESHOLD {
        ctx.working_mem.try_acquire_at(
            cogzilla_rt::WorkingMemorySite::Pansharpen,
            crate::bbox::core::uncovered_scene_bytes(pan_est_bytes),
        )?
    } else {
        cogzilla_rt::WorkingMemoryLease::inert()
    };

    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    let gpu_decision = if ctx.gpu.is_some() {
        if let Some(bytes) = try_render_pansharpen_gpu(ctx, cogs, p).await? {
            return Ok((bytes, crate::dispatch::ExecutionReceipt::gpu()));
        }
        crate::dispatch::GpuDecision::Declined
    } else {
        crate::dispatch::GpuDecision::NotAttempted
    };
    #[cfg(not(all(feature = "gpu", not(target_arch = "wasm32"))))]
    let gpu_decision = crate::dispatch::GpuDecision::NotAttempted;
    let receipt = crate::dispatch::ExecutionReceipt::fused_cpu(gpu_decision);

    let mut out_planes = if is_float {
        [vec![0.0f32; npix], vec![0.0f32; npix], vec![0.0f32; npix]]
    } else {
        [Vec::new(), Vec::new(), Vec::new()]
    };
    let mut rgba = if is_float {
        Vec::new()
    } else {
        vec![0u8; npix * 4]
    };
    let (mut row_r, mut row_g, mut row_b) = (vec![0.0f32; w], vec![0.0f32; w], vec![0.0f32; w]);
    let (mut hpm_r, mut hpm_g, mut hpm_b) = (Vec::new(), Vec::new(), Vec::new());

    let probe = crate::work::current_cancel_probe();
    for row0 in (0..h).step_by(strip_h) {
        probe.check()?;
        let sh = (h - row0).min(strip_h);
        let strip_px = w * sh;
        let sub_ymax = eff_bbox[3] - (row0 as f64) * dly;
        let sub_ymin = if row0 + sh == h {
            eff_bbox[1]
        } else {
            eff_bbox[3] - ((row0 + sh) as f64) * dly
        };
        let sub_bbox = [eff_bbox[0], sub_ymin, eff_bbox[2], sub_ymax];

        let mut band_strips: Vec<Vec<f32>> = Vec::with_capacity(count);
        for (slot_idx, &b1) in bands_1based[..count].iter().enumerate() {
            let single_cog = [cogs[(b1 - 1) as usize].clone()];
            let single_band = RenderStyle::SingleBand {
                band_1based: slot_band_at(asset_bands, b1),
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
            };
            let is_pan = slot_idx + 1 == count;
            let slot_resample = if is_pan { pan_resample } else { ms_resample };
            let (slot_bbox, slot_w, slot_h, slot_poly) = if is_pan && halo > 0 {
                let (pad_bbox, pw, ph) = pad_bbox_for_halo(sub_bbox, w, sh, halo);
                (pad_bbox, pw, ph, None)
            } else {
                (sub_bbox, w, sh, poly_mask)
            };
            let affine = OrthoOptions::default();
            let raw = Box::pin(render_same_grid_bbox_preleased(
                ctx,
                &single_cog,
                &BboxRenderRequest {
                    dst_crs: eff_crs,
                    poly_mask: slot_poly,
                    resample: slot_resample,
                    nodata_override,
                    return_mask,
                    unscale,
                    fractional_average: true,
                    ortho: if single_cog[0].index.rpc.is_some() {
                        ortho
                    } else {
                        &affine
                    },
                    ..BboxRenderRequest::new(
                        slot_bbox,
                        slot_w as u32,
                        slot_h as u32,
                        &single_band,
                        OutputFormat::RawF32,
                    )
                },
                None,
            ))
            .await?;
            let expected_bytes = slot_w * slot_h * 4;
            if raw.len() != expected_bytes {
                return Err(TilerError::Internal(format!(
                    "pansharpen child strip returned {} bytes, expected {} ({slot_w}x{slot_h} f32)",
                    raw.len(),
                    expected_bytes,
                )));
            }
            band_strips.push(le_bytes_to_f32_vec(&raw, slot_w * slot_h));
        }

        let nir_strip = (count == 5).then(|| band_strips[3].as_slice());
        let pan_strip = band_strips[count - 1].as_slice();
        if eff_params.method == cogzilla_kernel::PansharpenMethod::Hpm {
            hpm_r.resize(strip_px, 0.0);
            hpm_g.resize(strip_px, 0.0);
            hpm_b.resize(strip_px, 0.0);
            cogzilla_kernel::pansharpen_hpm_strip(
                [&band_strips[0], &band_strips[1], &band_strips[2]],
                nir_strip,
                pan_strip,
                (w, sh, halo),
                &eff_params,
                [
                    &mut hpm_r[..strip_px],
                    &mut hpm_g[..strip_px],
                    &mut hpm_b[..strip_px],
                ],
            );
            write_pan_rgb_chunk(
                is_float,
                &mut out_planes,
                &mut rgba,
                row0 * w,
                [&hpm_r[..strip_px], &hpm_g[..strip_px], &hpm_b[..strip_px]],
                ramps,
            );
        } else {
            for sy in 0..sh {
                let s_off = sy * w;
                cogzilla_kernel::pansharpen_scanline(
                    [
                        &band_strips[0][s_off..s_off + w],
                        &band_strips[1][s_off..s_off + w],
                        &band_strips[2][s_off..s_off + w],
                    ],
                    nir_strip.map(|n| &n[s_off..s_off + w]),
                    &pan_strip[s_off..s_off + w],
                    &eff_params,
                    [&mut row_r, &mut row_g, &mut row_b],
                );
                write_pan_rgb_chunk(
                    is_float,
                    &mut out_planes,
                    &mut rgba,
                    (row0 + sy) * w,
                    [&row_r, &row_g, &row_b],
                    ramps,
                );
            }
        }
    }

    if is_float {
        let mut out = BytesMut::with_capacity(npix * 12);
        for plane in &out_planes {
            for &v in plane {
                out.put_slice(&v.to_le_bytes());
            }
        }
        // Release the 3× f32 planes (192 MiB at 4096²) BEFORE allocating the final NPY/masked
        // buffer so all three full-frame buffers never coexist simultaneously (#3397).
        drop(out_planes);
        return Ok((
            wrap_raw_or_npy(out.freeze(), 3, w, h, format, return_mask)?,
            receipt,
        ));
    }

    if let Some(cf) = color_formula {
        cf.apply_rgba(
            rgba.as_chunks_mut::<4>().0,
            cogzilla_kernel::color_formula::Transparent::Skip,
        );
    }
    Ok((
        encode_rgba_output(w, h, &rgba, format, return_mask),
        receipt,
    ))
}

#[cfg(test)]
mod tests;
