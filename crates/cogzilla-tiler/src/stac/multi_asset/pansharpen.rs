//! Multi-asset pansharpening: GPU dual-grid fast path + CPU strip-streaming fallback (HPM/Brovey/IHS/etc.).

use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColorFormula, ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_zonal::PolygonMask;
use futures_util::future::try_join;

use crate::bbox::{render_bbox_impl_with_ortho, resolve_cog_grid_for_bbox};
use crate::block_store::CogBlockStore;
use crate::cog::{BandRequest, TilerContext};
use crate::encode::encode_rgba_output;
use crate::error::TilerError;
use crate::gpu::GpuBackend;
use crate::multi_cog::cogs_share_base_grid;
use crate::ortho::OrthoOptions;

#[allow(clippy::too_many_arguments)]
async fn try_render_pansharpen_gpu<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    asset_bands: Option<&[u16]>,
    eff_bbox: [f64; 4],
    eff_crs: &CrsModel,
    w: usize,
    h: usize,
    poly_mask: Option<&PolygonMask>,
    bands_1based: &[u16; 5],
    band_count: u8,
    params: &cogzilla_kernel::PansharpenParams,
    ms_resample: ResampleMode,
    pan_resample: ResampleMode,
    rescale_min: [f32; 3],
    rescale_max: [f32; 3],
    format: OutputFormat,
    nodata_override: Option<f32>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
) -> Result<Option<Bytes>, TilerError> {
    let Some(gpu) = ctx.gpu.as_deref() else {
        return Ok(None);
    };
    let is_float = matches!(format, OutputFormat::RawF32 | OutputFormat::Npy);
    if !is_float
        && !matches!(
            format,
            OutputFormat::Png
                | OutputFormat::Webp { .. }
                | OutputFormat::Jpeg { .. }
                | OutputFormat::RawRgba
        )
    {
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
        .map(|&b1| {
            asset_bands
                .and_then(|ab| ab.get((b1 - 1) as usize).copied())
                .unwrap_or(1)
        })
        .collect();
    let all_ms_same_cog = ms_slot_cogs
        .iter()
        .all(|c| Arc::ptr_eq(c, &ms_slot_cogs[0]));
    let ms_cogs: Vec<Arc<OpenedCog>> = if all_ms_same_cog {
        vec![ms_slot_cogs[0].clone()]
    } else if cogs_share_base_grid(&ms_slot_cogs) {
        ms_slot_cogs
    } else {
        return Ok(None);
    };

    let pan_b1 = bands_1based[count - 1];
    let pan_cogs = [cogs[(pan_b1 - 1) as usize].clone()];
    let pan_src_band = [asset_bands
        .and_then(|ab| ab.get((pan_b1 - 1) as usize).copied())
        .unwrap_or(1)];

    let (ms_grid_opt, pan_grid_opt) = try_join(
        resolve_cog_grid_for_bbox(
            ctx,
            &ms_cogs,
            &ms_src_bands,
            eff_bbox,
            eff_crs,
            w,
            h,
            poly_mask,
            ms_resample,
            return_mask,
        ),
        resolve_cog_grid_for_bbox(
            ctx,
            &pan_cogs,
            &pan_src_band,
            eff_bbox,
            eff_crs,
            w,
            h,
            poly_mask,
            pan_resample,
            return_mask,
        ),
    )
    .await?;
    let (Some(ms_grid), Some(pan_grid)) = (ms_grid_opt, pan_grid_opt) else {
        return Ok(None);
    };
    if ms_grid.widen_kernel || pan_grid.widen_kernel {
        return Ok(None);
    }

    let ms_refs: Vec<_> = (0..ms_count)
        .map(|slot| ms_grid.band_source_refs(slot, nodata_override, unscale))
        .collect();
    let ms_srcs: Vec<cogzilla_kernel::BandSource<'_>> = ms_refs
        .iter()
        .map(|(refs, sc, off)| {
            cogzilla_kernel::BandSource::new(
                ms_grid.ifd_width,
                ms_grid.ifd_height,
                ms_grid.ifd_tile_width,
                ms_grid.ifd_tile_height,
                ms_grid.tx0,
                ms_grid.ty0,
                ms_grid.grid_w,
                ms_grid.grid_h,
                refs,
            )
            .with_nodata_override(nodata_override)
            .with_scale_offset(*sc, *off)
        })
        .collect();
    let (pan_refs, pan_sc, pan_off) = pan_grid.band_source_refs(0, nodata_override, unscale);
    let pan_src = cogzilla_kernel::BandSource::new(
        pan_grid.ifd_width,
        pan_grid.ifd_height,
        pan_grid.ifd_tile_width,
        pan_grid.ifd_tile_height,
        pan_grid.tx0,
        pan_grid.ty0,
        pan_grid.grid_w,
        pan_grid.grid_h,
        &pan_refs,
    )
    .with_nodata_override(nodata_override)
    .with_scale_offset(pan_sc, pan_off);

    let ms_cache_key = if ms_grid.single_cog {
        GpuBackend::multiband_key(
            ms_grid.primary_id,
            ms_grid.gpu_ifd_idx,
            &ms_src_bands,
            &ms_srcs,
        )
    } else {
        None
    };

    let Some(bytes) = gpu.try_render_pansharpen_dual(
        ms_cache_key,
        ms_grid.coord_map.as_gpu_source(w, h),
        &ms_srcs,
        pan_grid.primary_id,
        pan_grid.gpu_ifd_idx,
        pan_src_band[0].saturating_sub(1),
        pan_grid.coord_map.as_gpu_source(w, h),
        &pan_src,
        params,
        ms_resample,
        pan_resample,
        rescale_min,
        rescale_max,
        format,
        color_formula,
        return_mask,
    ) else {
        return Ok(None);
    };

    ctx.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
    if format == OutputFormat::Npy {
        return Ok(Some(cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(
            bytes,
            3,
            h as u32,
            w as u32,
            return_mask,
        )));
    }
    Ok(Some(bytes))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn render_pansharpen_strips<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    asset_bands: Option<&[u16]>,
    eff_bbox: [f64; 4],
    eff_crs: &CrsModel,
    w: usize,
    h: usize,
    poly_mask: Option<&PolygonMask>,
    bands_1based: &[u16; 5],
    band_count: u8,
    params: &cogzilla_kernel::PansharpenParams,
    ms_resample: ResampleMode,
    pan_resample: ResampleMode,
    rescale_min: [f32; 3],
    rescale_max: [f32; 3],
    format: OutputFormat,
    nodata_override: Option<f32>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
) -> Result<Bytes, TilerError> {
    if let Some(bytes) = try_render_pansharpen_gpu(
        ctx,
        cogs,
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
    )
    .await?
    {
        return Ok(bytes);
    }

    let count = usize::from(band_count);
    let mut eff_params = *params;
    if eff_params.method == cogzilla_kernel::PansharpenMethod::Hpm
        && eff_params.hpm_ratio < 1.0
        && cogs.len() >= count
    {
        let ms_cog = &cogs[usize::from(bands_1based[0].saturating_sub(1)).min(cogs.len() - 1)];
        let pan_cog =
            &cogs[usize::from(bands_1based[count - 1].saturating_sub(1)).min(cogs.len() - 1)];
        let ms_ifd = ms_cog.index.full_res();
        let pan_ifd = pan_cog.index.full_res();
        if (
            ms_cog.index.geo_keys.projected_cs_type,
            ms_cog.index.geo_keys.geographic_type,
        ) == (
            pan_cog.index.geo_keys.projected_cs_type,
            pan_cog.index.geo_keys.geographic_type,
        ) {
            let (ms_rx, ms_ry) = ms_ifd.pixel_resolution();
            let (pan_rx, pan_ry) = pan_ifd.pixel_resolution();
            let ms_g = 0.5 * (ms_rx + ms_ry);
            let pan_g = 0.5 * (pan_rx + pan_ry);
            if ms_g.is_finite() && pan_g.is_finite() && pan_g > 0.0 && ms_g >= pan_g {
                eff_params = eff_params.with_hpm_ratio((ms_g / pan_g) as f32);
            }
        }
    }
    let halo = eff_params.hpm_halo();
    let strip_h = if w.saturating_mul(h) > 512 * 512 { 256 } else { h };
    let dlx = (eff_bbox[2] - eff_bbox[0]) / (w.max(1) as f64);
    let dly = (eff_bbox[3] - eff_bbox[1]) / (h.max(1) as f64);
    let is_float = matches!(format, OutputFormat::RawF32 | OutputFormat::Npy);
    let inv = [
        255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]),
        255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]),
        255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]),
    ];

    let npix = w * h;
    let mut out_r_plane = if is_float { vec![0.0f32; npix] } else { Vec::new() };
    let mut out_g_plane = if is_float { vec![0.0f32; npix] } else { Vec::new() };
    let mut out_b_plane = if is_float { vec![0.0f32; npix] } else { Vec::new() };
    let mut rgba = if is_float { Vec::new() } else { vec![0u8; npix * 4] };

    let mut row_r = vec![0.0f32; w];
    let mut row_g = vec![0.0f32; w];
    let mut row_b = vec![0.0f32; w];
    let mut hpm_r_strip = Vec::new();
    let mut hpm_g_strip = Vec::new();
    let mut hpm_b_strip = Vec::new();

    let bytes_to_f32s = |raw: &[u8], expected: usize| -> Vec<f32> {
        let mut vals = vec![f32::NAN; expected];
        for (dst, chunk) in vals.iter_mut().zip(raw.chunks_exact(4)) {
            *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        vals
    };

    for row0 in (0..h).step_by(strip_h) {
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
            let src_band = asset_bands
                .and_then(|ab| ab.get((b1 - 1) as usize).copied())
                .unwrap_or(1);
            let single_band = BandRequest::Single {
                band_1based: src_band,
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
            };
            let is_pan = slot_idx + 1 == count;
            let slot_resample = if is_pan { pan_resample } else { ms_resample };
            let (slot_bbox, slot_w, slot_h, slot_poly) = if is_pan && halo > 0 {
                let pad_bbox = [
                    sub_bbox[0] - (halo as f64) * dlx,
                    sub_bbox[1] - (halo as f64) * dly,
                    sub_bbox[2] + (halo as f64) * dlx,
                    sub_bbox[3] + (halo as f64) * dly,
                ];
                (pad_bbox, w + 2 * halo, sh + 2 * halo, None)
            } else {
                (sub_bbox, w, sh, poly_mask)
            };
            let raw = Box::pin(render_bbox_impl_with_ortho(
                ctx,
                &single_cog,
                slot_bbox,
                eff_crs,
                false,
                slot_w as u32,
                slot_h as u32,
                slot_poly,
                &single_band,
                slot_resample,
                OutputFormat::RawF32,
                nodata_override,
                None,
                None,
                return_mask,
                unscale,
                &OrthoOptions::default(),
            ))
            .await?;
            band_strips.push(bytes_to_f32s(&raw, slot_w * slot_h));
        }

        let nir_strip = (count == 5).then(|| band_strips[3].as_slice());
        let pan_strip = band_strips[count - 1].as_slice();
        if eff_params.method == cogzilla_kernel::PansharpenMethod::Hpm {
            hpm_r_strip.resize(strip_px, 0.0);
            hpm_g_strip.resize(strip_px, 0.0);
            hpm_b_strip.resize(strip_px, 0.0);
            cogzilla_kernel::pansharpen_hpm_strip(
                &band_strips[0],
                &band_strips[1],
                &band_strips[2],
                nir_strip,
                pan_strip,
                w,
                sh,
                halo,
                &eff_params,
                &mut hpm_r_strip[..strip_px],
                &mut hpm_g_strip[..strip_px],
                &mut hpm_b_strip[..strip_px],
            );
            if is_float {
                let dst_off = row0 * w;
                out_r_plane[dst_off..dst_off + strip_px].copy_from_slice(&hpm_r_strip[..strip_px]);
                out_g_plane[dst_off..dst_off + strip_px].copy_from_slice(&hpm_g_strip[..strip_px]);
                out_b_plane[dst_off..dst_off + strip_px].copy_from_slice(&hpm_b_strip[..strip_px]);
            } else {
                let dst_off = row0 * w;
                for i in 0..strip_px {
                    let (ro, go, bo) = (hpm_r_strip[i], hpm_g_strip[i], hpm_b_strip[i]);
                    if !(ro.is_nan() || go.is_nan() || bo.is_nan()) {
                        let px = (dst_off + i) * 4;
                        rgba[px] = ((ro - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                        rgba[px + 1] = ((go - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                        rgba[px + 2] = ((bo - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                        rgba[px + 3] = 255;
                    }
                }
            }
        } else {
            for sy in 0..sh {
                let s_off = sy * w;
                let dst_off = (row0 + sy) * w;
                cogzilla_kernel::pansharpen_scanline(
                    &band_strips[0][s_off..s_off + w],
                    &band_strips[1][s_off..s_off + w],
                    &band_strips[2][s_off..s_off + w],
                    nir_strip.map(|n| &n[s_off..s_off + w]),
                    &pan_strip[s_off..s_off + w],
                    &eff_params,
                    &mut row_r,
                    &mut row_g,
                    &mut row_b,
                );
                if is_float {
                    out_r_plane[dst_off..dst_off + w].copy_from_slice(&row_r);
                    out_g_plane[dst_off..dst_off + w].copy_from_slice(&row_g);
                    out_b_plane[dst_off..dst_off + w].copy_from_slice(&row_b);
                } else {
                    for x in 0..w {
                        let (ro, go, bo) = (row_r[x], row_g[x], row_b[x]);
                        if !(ro.is_nan() || go.is_nan() || bo.is_nan()) {
                            let px = (dst_off + x) * 4;
                            rgba[px] = ((ro - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                            rgba[px + 1] = ((go - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                            rgba[px + 2] = ((bo - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                            rgba[px + 3] = 255;
                        }
                    }
                }
            }
        }
    }

    if is_float {
        let mut out = BytesMut::with_capacity(npix * 12);
        for &v in &out_r_plane {
            out.put_slice(&v.to_le_bytes());
        }
        for &v in &out_g_plane {
            out.put_slice(&v.to_le_bytes());
        }
        for &v in &out_b_plane {
            out.put_slice(&v.to_le_bytes());
        }
        let raw = out.freeze();
        if format == OutputFormat::Npy {
            return Ok(cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(
                raw,
                3,
                h as u32,
                w as u32,
                return_mask,
            ));
        }
        return Ok(raw);
    }

    if let Some(cf) = color_formula {
        cf.apply_buffer_in_place(&mut rgba, 4);
    }
    Ok(encode_rgba_output(w, h, &rgba, format, return_mask))
}
