//! Multi-asset pansharpening: GPU dual-grid fast path + CPU strip-streaming fallback (HPM/Brovey/IHS/etc.).

use std::sync::Arc;
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
use std::sync::atomic::Ordering;

use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColorFormula, ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_zonal::PolygonMask;
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
use futures_util::future::try_join;

use crate::bbox::core::{BboxRenderRequest, render_same_grid_bbox_preleased};
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
use crate::bbox::grid::cogs_share_base_grid;
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
use crate::bbox::resolved_grid::{ResolvedCogGrid, resolve_grid_with_ortho};
use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::plan::RenderStyle;
use crate::encode::encode_rgba_output;
use crate::error::TilerError;
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
use crate::gpu::GpuBackend;
use crate::ortho::OrthoOptions;

use super::{inv3, le_bytes_to_f32_vec, pad_bbox_for_halo, slot_band_at, wrap_raw_or_npy};

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
fn build_band_source<'a>(
    grid: &'a ResolvedCogGrid,
    refs: &'a [Option<&'a cogzilla_codec::DecodedBand>],
    sc: f32,
    off: f32,
    nodata_override: Option<f64>,
) -> cogzilla_kernel::BandSource<'a> {
    cogzilla_kernel::BandSource::new(
        grid.ifd_width, grid.ifd_height, grid.ifd_tile_width, grid.ifd_tile_height,
        grid.tx0, grid.ty0, grid.grid_w, grid.grid_h, refs,
    )
    .with_nodata_override(nodata_override)
    .with_scale_offset(sc, off)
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
    let ms_cogs: Vec<Arc<OpenedCog>> = if ms_slot_cogs.iter().all(|c| Arc::ptr_eq(c, &ms_slot_cogs[0])) {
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
            if ms_cogs[0].index.rpc.is_some() { ortho } else { &affine },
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
            if pan_cogs[0].index.rpc.is_some() { ortho } else { &affine },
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
    let ms_srcs: Vec<_> = ms_refs
        .iter()
        .map(|(refs, sc, off)| build_band_source(&ms_grid, refs, *sc, *off, nodata_override))
        .collect();
    let (pan_refs, pan_sc, pan_off) = pan_grid.band_source_refs(0, nodata_override, unscale);
    let pan_src = build_band_source(&pan_grid, &pan_refs, pan_sc, pan_off, nodata_override);

    let ms_cache_key = ms_grid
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

    let Some(bytes) = gpu.try_render_pansharpen_dual(&crate::gpu_types::PansharpenDualRequest {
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
    }) else {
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
    rescale_min: [f32; 3],
    inv: [f32; 3],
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
            if !(ro.is_nan() || go.is_nan() || bo.is_nan()) {
                let px = (dst_off + i) * 4;
                rgba[px] = ((ro - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                rgba[px + 1] = ((go - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                rgba[px + 2] = ((bo - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                rgba[px + 3] = 255;
            }
        }
    }
}

pub(crate) async fn render_pansharpen_strips<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    p: &PansharpenStripParams<'_>,
) -> Result<Bytes, TilerError> {
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    if let Some(bytes) = try_render_pansharpen_gpu(ctx, cogs, p).await? {
        return Ok(bytes);
    }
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
        let pan_cog = &cogs[usize::from(bands_1based[count - 1].saturating_sub(1)).min(cogs.len() - 1)];
        if (ms_cog.index.geo_keys.projected_cs_type, ms_cog.index.geo_keys.geographic_type)
            == (pan_cog.index.geo_keys.projected_cs_type, pan_cog.index.geo_keys.geographic_type)
        {
            let (ms_rx, ms_ry) = ms_cog.index.full_res().pixel_resolution();
            let (pan_rx, pan_ry) = pan_cog.index.full_res().pixel_resolution();
            let (ms_g, pan_g) = (0.5 * (ms_rx + ms_ry), 0.5 * (pan_rx + pan_ry));
            if ms_g.is_finite() && pan_g.is_finite() && pan_g > 0.0 && ms_g >= pan_g {
                eff_params = eff_params.with_hpm_ratio((ms_g / pan_g) as f32);
            }
        }
    }
    let halo = eff_params.hpm_halo();
    let strip_h = if w.saturating_mul(h) > 512 * 512 { 256 } else { h };
    let dly = (eff_bbox[3] - eff_bbox[1]) / (h.max(1) as f64);
    let is_float = matches!(
        format,
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
    );
    let inv = inv3(rescale_min, rescale_max);

    let npix = w * h;
    // Reserve aggregate working memory once at the request level (full output + one strip of
    // `count` bands) so per-strip sub-renders do not self-contend (#1759).
    let out_bytes = cogzilla_raster::checked_working_bytes(&[npix, if is_float { 12 } else { 4 }])
        .ok_or_else(|| {
            TilerError::Work(ctx.working_mem.reject_too_large_at(
                cogzilla_raster::WorkingMemorySite::Pansharpen,
                u64::MAX,
            ))
        })?;
    let strip_bytes = cogzilla_raster::checked_working_bytes(&[w, strip_h, count, 4, 2])
        .ok_or_else(|| {
            TilerError::Work(ctx.working_mem.reject_too_large_at(
                cogzilla_raster::WorkingMemorySite::Pansharpen,
                u64::MAX,
            ))
        })?;
    let pan_est_bytes = out_bytes.checked_add(strip_bytes).ok_or_else(|| {
        TilerError::Work(ctx.working_mem.reject_too_large_at(
            cogzilla_raster::WorkingMemorySite::Pansharpen,
            u64::MAX,
        ))
    })?;
    let _pan_lease = if pan_est_bytes > crate::context::WORKING_MEM_RESERVE_THRESHOLD {
        ctx.working_mem
            .try_acquire_at(cogzilla_raster::WorkingMemorySite::Pansharpen, pan_est_bytes)?
    } else {
        cogzilla_raster::WorkingMemoryLease::inert()
    };

    let mut out_planes = if is_float {
        [vec![0.0f32; npix], vec![0.0f32; npix], vec![0.0f32; npix]]
    } else {
        [Vec::new(), Vec::new(), Vec::new()]
    };
    let mut rgba = if is_float { Vec::new() } else { vec![0u8; npix * 4] };
    let (mut row_r, mut row_g, mut row_b) = (vec![0.0f32; w], vec![0.0f32; w], vec![0.0f32; w]);
    let (mut hpm_r, mut hpm_g, mut hpm_b) = (Vec::new(), Vec::new(), Vec::new());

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
                    bbox: slot_bbox,
                    dst_crs: eff_crs,
                    native_preview: false,
                    width: slot_w as u32,
                    height: slot_h as u32,
                    poly_mask: slot_poly,
                    style: &single_band,
                    resample: slot_resample,
                    format: OutputFormat::RawF32,
                    nodata_override,
                    custom_lut: None,
                    color_formula: None,
                    return_mask,
                    unscale,
                    ortho: if single_cog[0].index.rpc.is_some() { ortho } else { &affine },
                },
                None,
            ))
            .await?;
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
                [&mut hpm_r[..strip_px], &mut hpm_g[..strip_px], &mut hpm_b[..strip_px]],
            );
            write_pan_rgb_chunk(
                is_float, &mut out_planes, &mut rgba, row0 * w,
                [&hpm_r[..strip_px], &hpm_g[..strip_px], &hpm_b[..strip_px]], rescale_min, inv,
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
                    is_float, &mut out_planes, &mut rgba, (row0 + sy) * w,
                    [&row_r, &row_g, &row_b], rescale_min, inv,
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
        return wrap_raw_or_npy(out.freeze(), 3, w, h, format, return_mask);
    }

    if let Some(cf) = color_formula {
        cf.apply_buffer_in_place(&mut rgba, 4);
    }
    Ok(encode_rgba_output(w, h, &rgba, format, return_mask))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::{PansharpenMethod, PansharpenParams};
    use cogzilla_raster::SampleType;
    use cogzilla_tiff::geotiff::{
        GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
    };

    fn make_f32_cog_bytes(
        w: u32,
        h: u32,
        bbox: [f64; 4],
        epsg: u16,
        planes: &[Vec<f32>],
    ) -> Vec<u8> {
        let mut raw = Vec::with_capacity(planes.len() * (w * h * 4) as usize);
        for plane in planes {
            assert_eq!(plane.len(), (w * h) as usize);
            for &v in plane {
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        write_geotiff_typed_f32_chw_with_options(
            &raw,
            SampleType::Float32,
            None,
            None,
            |v| v,
            GeoTiffGridSpec {
                width: w,
                height: h,
                bbox,
                epsg,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        )
        .to_vec()
    }

    fn make_const_cog_bytes(w: u32, h: u32, bbox: [f64; 4], epsg: u16, val: f32) -> Vec<u8> {
        make_f32_cog_bytes(w, h, bbox, epsg, &[vec![val; (w * h) as usize]])
    }

    fn unpack_f32_planes(raw: &[u8], w: usize, h: usize) -> [Vec<f32>; 3] {
        let npix = w * h;
        assert_eq!(raw.len(), 3 * npix * 4);
        let all = le_bytes_to_f32_vec(raw, 3 * npix);
        [
            all[..npix].to_vec(),
            all[npix..2 * npix].to_vec(),
            all[2 * npix..].to_vec(),
        ]
    }

    static DEFAULT_ORTHO: std::sync::LazyLock<OrthoOptions> = std::sync::LazyLock::new(OrthoOptions::default);

    fn base_strip_params<'a>(
        eff_crs: &'a CrsModel,
        params: &'a PansharpenParams,
        bands_1based: &'a [u16; 5],
        band_count: u8,
        format: OutputFormat,
    ) -> PansharpenStripParams<'a> {
        PansharpenStripParams {
            asset_bands: None,
            eff_bbox: [0.0, 0.0, 8.0, 8.0],
            eff_crs,
            w: 8,
            h: 8,
            poly_mask: None,
            bands_1based,
            band_count,
            params,
            ms_resample: ResampleMode::Nearest,
            pan_resample: ResampleMode::Nearest,
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
            format,
            nodata_override: None,
            color_formula: None,
            return_mask: false,
            unscale: false,
            ortho: &DEFAULT_ORTHO,
        }
    }

    #[test]
    fn write_pan_rgb_chunk_float_and_rgba_clamping_nan_and_offsets() {
        // 1. Float mode: preserves exact values (negative, >255, NaN), honors dst_off, leaves rgba empty.
        let mut out_planes = [vec![-1.0f32; 4], vec![-1.0f32; 4], vec![-1.0f32; 4]];
        let mut empty_rgba = Vec::new();
        let inv = inv3([0.0, 10.0, 20.0], [100.0, 110.0, 220.0]);
        write_pan_rgb_chunk(
            true,
            &mut out_planes,
            &mut empty_rgba,
            1,
            [&[-5.0, f32::NAN], &[300.5, 42.0], &[0.0, 12.25]],
            [0.0, 10.0, 20.0],
            inv,
        );
        assert_eq!(out_planes[0][0], -1.0);
        assert_eq!(out_planes[0][1], -5.0);
        assert!(out_planes[0][2].is_nan());
        assert_eq!(out_planes[0][3], -1.0);
        assert_eq!(out_planes[1][1..3], [300.5, 42.0]);
        assert_eq!(out_planes[2][1..3], [0.0, 12.25]);
        assert!(empty_rgba.is_empty());

        // Empty slice is a no-op in both modes.
        write_pan_rgb_chunk(true, &mut out_planes, &mut empty_rgba, 0, [&[], &[], &[]], [0.0; 3], inv);

        // 2. RGBA mode: per-channel scaling, [0, 255] clamping, NaN in any channel leaves pixel untouched.
        let mut rgba = vec![0u8; 6 * 4];
        let mut unused_planes = [Vec::new(), Vec::new(), Vec::new()];
        let rmin = [0.0, 10.0, 20.0];
        let rmax = [100.0, 110.0, 220.0];
        let inv = inv3(rmin, rmax);
        // Pixels written at dst_off = 1 (slots 1..=4):
        //   slot 1: valid mid-range -> R=50 -> 127, G=60 -> 127, B=120 -> 127, A=255
        //   slot 2: out-of-range clamp -> R=-10 -> 0, G=500 -> 255, B=20 -> 0, A=255
        //   slot 3: R is NaN -> skipped (remains [0,0,0,0])
        //   slot 4: G is NaN -> skipped (remains [0,0,0,0])
        //   slot 5 (written in second call): B is NaN -> skipped
        write_pan_rgb_chunk(
            false,
            &mut unused_planes,
            &mut rgba,
            1,
            [
                &[50.0, -10.0, f32::NAN, 50.0],
                &[60.0, 500.0, 60.0, f32::NAN],
                &[120.0, 20.0, 120.0, 120.0],
            ],
            rmin,
            inv,
        );
        write_pan_rgb_chunk(
            false,
            &mut unused_planes,
            &mut rgba,
            5,
            [&[50.0], &[60.0], &[f32::NAN]],
            rmin,
            inv,
        );

        assert_eq!(&rgba[0..4], &[0, 0, 0, 0]);
        assert_eq!(&rgba[4..8], &[127, 127, 127, 255]);
        assert_eq!(&rgba[8..12], &[0, 255, 0, 255]);
        assert_eq!(&rgba[12..16], &[0, 0, 0, 0]);
        assert_eq!(&rgba[16..20], &[0, 0, 0, 0]);
        assert_eq!(&rgba[20..24], &[0, 0, 0, 0]);

        // 3. Degenerate zero-span rescale_min == rescale_max via inv3 remains finite and clamped.
        let mut deg_rgba = vec![0u8; 4];
        let deg_inv = inv3([50.0; 3], [50.0; 3]);
        write_pan_rgb_chunk(
            false,
            &mut unused_planes,
            &mut deg_rgba,
            0,
            [&[50.0], &[60.0], &[40.0]],
            [50.0; 3],
            deg_inv,
        );
        assert_eq!(deg_rgba[0], 0);
        assert_eq!(deg_rgba[1], 255);
        assert_eq!(deg_rgba[2], 0);
        assert_eq!(deg_rgba[3], 255);
    }

    #[tokio::test]
    async fn render_pansharpen_strips_brovey_weighted_and_ihs_math_4band_and_5band_nir() {
        let bbox = [0.0, 0.0, 8.0, 8.0];
        let store = MemoryByteStore::new();
        // MS at 4x4 (coarser), PAN at 8x8 (finer)
        store.insert("mem://pan_r.tif", make_const_cog_bytes(4, 4, bbox, 4326, 20.0));
        store.insert("mem://pan_g.tif", make_const_cog_bytes(4, 4, bbox, 4326, 40.0));
        store.insert("mem://pan_b.tif", make_const_cog_bytes(4, 4, bbox, 4326, 60.0));
        store.insert("mem://pan_nir.tif", make_const_cog_bytes(4, 4, bbox, 4326, 80.0));
        store.insert("mem://pan_hi.tif", make_const_cog_bytes(8, 8, bbox, 4326, 80.0));
        store.insert("mem://pan_100.tif", make_const_cog_bytes(8, 8, bbox, 4326, 100.0));
        store.insert("mem://pan_dark.tif", make_const_cog_bytes(8, 8, bbox, 4326, 5.0));

        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let r = ctx.open_cog("mem://pan_r.tif").await.unwrap();
        let g = ctx.open_cog("mem://pan_g.tif").await.unwrap();
        let b = ctx.open_cog("mem://pan_b.tif").await.unwrap();
        let nir = ctx.open_cog("mem://pan_nir.tif").await.unwrap();
        let pan80 = ctx.open_cog("mem://pan_hi.tif").await.unwrap();
        let pan100 = ctx.open_cog("mem://pan_100.tif").await.unwrap();
        let pan_dark = ctx.open_cog("mem://pan_dark.tif").await.unwrap();

        let crs = CrsModel::Geographic;

        // 1. 4-band Brovey: pseudo_pan = (20+40+60)/3 = 40, gain = 80/40 = 2.0 -> [40, 80, 120]
        let brovey4 = PansharpenParams::default();
        let b4 = [1, 2, 3, 4, 0];
        let raw = render_pansharpen_strips(
            &ctx,
            &[r.clone(), g.clone(), b.clone(), pan80.clone()],
            &base_strip_params(&crs, &brovey4, &b4, 4, OutputFormat::RawF32),
        )
        .await
        .unwrap();
        let [or, og, ob] = unpack_f32_planes(&raw, 8, 8);
        assert!(or.iter().all(|&v| (v - 40.0).abs() < 1e-4));
        assert!(og.iter().all(|&v| (v - 80.0).abs() < 1e-4));
        assert!(ob.iter().all(|&v| (v - 120.0).abs() < 1e-4));

        // 2. 5-band Brovey with NIR: pseudo_pan = (20+40+60+80)/4 = 50, gain = 100/50 = 2.0 -> [40, 80, 120]
        let brovey5 = PansharpenParams::from_weights(PansharpenMethod::Brovey, None, true).unwrap();
        let b5 = [1, 2, 3, 4, 5];
        let raw5 = render_pansharpen_strips(
            &ctx,
            &[r.clone(), g.clone(), b.clone(), nir.clone(), pan100],
            &base_strip_params(&crs, &brovey5, &b5, 5, OutputFormat::RawF32),
        )
        .await
        .unwrap();
        let [or5, og5, ob5] = unpack_f32_planes(&raw5, 8, 8);
        assert!(or5.iter().all(|&v| (v - 40.0).abs() < 1e-4));
        assert!(og5.iter().all(|&v| (v - 80.0).abs() < 1e-4));
        assert!(ob5.iter().all(|&v| (v - 120.0).abs() < 1e-4));

        // 3. 4-band Weighted with custom weights [0.5, 0.25, 0.25]:
        //    pseudo_pan = 0.5*20 + 0.25*40 + 0.25*60 = 35, gain = 80/35
        let weighted = PansharpenParams::from_weights(
            PansharpenMethod::Weighted,
            Some(&[0.5, 0.25, 0.25]),
            false,
        )
        .unwrap();
        let raw_w = render_pansharpen_strips(
            &ctx,
            &[r.clone(), g.clone(), b.clone(), pan80.clone()],
            &base_strip_params(&crs, &weighted, &b4, 4, OutputFormat::RawF32),
        )
        .await
        .unwrap();
        let [wr, wg, wb] = unpack_f32_planes(&raw_w, 8, 8);
        let gain = 80.0f32 / 35.0;
        assert!(wr.iter().all(|&v| (v - 20.0 * gain).abs() < 1e-3));
        assert!(wg.iter().all(|&v| (v - 40.0 * gain).abs() < 1e-3));
        assert!(wb.iter().all(|&v| (v - 60.0 * gain).abs() < 1e-3));

        // 4. 4-band IHS: delta = 80 - 40 = 40 -> [60, 80, 100]
        let ihs = PansharpenParams::from_weights(PansharpenMethod::Ihs, None, false).unwrap();
        let raw_ihs = render_pansharpen_strips(
            &ctx,
            &[r.clone(), g.clone(), b.clone(), pan80],
            &base_strip_params(&crs, &ihs, &b4, 4, OutputFormat::RawF32),
        )
        .await
        .unwrap();
        let [ir, ig, ib] = unpack_f32_planes(&raw_ihs, 8, 8);
        assert!(ir.iter().all(|&v| (v - 60.0).abs() < 1e-4));
        assert!(ig.iter().all(|&v| (v - 80.0).abs() < 1e-4));
        assert!(ib.iter().all(|&v| (v - 100.0).abs() < 1e-4));

        // 5. IHS with dark PAN=5: delta = 5 - 40 = -35 -> R clamped at 0, G=5, B=25
        let raw_ihs_dark = render_pansharpen_strips(
            &ctx,
            &[r, g, b, pan_dark],
            &base_strip_params(&crs, &ihs, &b4, 4, OutputFormat::RawF32),
        )
        .await
        .unwrap();
        let [dr, dg, db] = unpack_f32_planes(&raw_ihs_dark, 8, 8);
        assert!(dr.iter().all(|&v| v.abs() < 1e-4));
        assert!(dg.iter().all(|&v| (v - 5.0).abs() < 1e-4));
        assert!(db.iter().all(|&v| (v - 25.0).abs() < 1e-4));
    }

    #[tokio::test]
    async fn render_pansharpen_strips_hpm_auto_ratio_halo_modulation_and_crs_mismatch() {
        let bbox = [0.0, 0.0, 8.0, 8.0];
        let store = MemoryByteStore::new();
        // MS at 4x4 (2.0 deg/px) vs PAN at 16x16 (0.5 deg/px) => GSD ratio = 4.0 => halo = 2
        store.insert("mem://hpm_r.tif", make_const_cog_bytes(4, 4, bbox, 4326, 20.0));
        store.insert("mem://hpm_g.tif", make_const_cog_bytes(4, 4, bbox, 4326, 40.0));
        store.insert("mem://hpm_b.tif", make_const_cog_bytes(4, 4, bbox, 4326, 60.0));

        // Spatially varying 16x16 PAN: left half = 20.0, right half = 80.0
        let mut pan_step = vec![0.0f32; 16 * 16];
        for y in 0..16 {
            for x in 0..16 {
                pan_step[y * 16 + x] = if x < 8 { 20.0 } else { 80.0 };
            }
        }
        store.insert(
            "mem://hpm_pan_step.tif",
            make_f32_cog_bytes(16, 16, bbox, 4326, &[pan_step]),
        );

        // NIR with NaN in bottom half for 5-band HPM nodata propagation
        let mut nir_half_nan = vec![50.0f32; 4 * 4];
        for v in &mut nir_half_nan[8..] {
            *v = f32::NAN;
        }
        store.insert(
            "mem://hpm_nir_nan.tif",
            make_f32_cog_bytes(4, 4, bbox, 4326, &[nir_half_nan]),
        );

        // PAN in EPSG:3857 covering [0, 0, 8, 8] in degrees (~[0, 0, 890555.9, 893463.7] m)
        let merc_bbox = [0.0, 0.0, 890_555.926, 893_463.751];
        store.insert(
            "mem://hpm_pan_3857.tif",
            make_const_cog_bytes(16, 16, merc_bbox, 3857, 60.0),
        );

        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let r = ctx.open_cog("mem://hpm_r.tif").await.unwrap();
        let g = ctx.open_cog("mem://hpm_g.tif").await.unwrap();
        let b = ctx.open_cog("mem://hpm_b.tif").await.unwrap();
        let pan_step_cog = ctx.open_cog("mem://hpm_pan_step.tif").await.unwrap();
        let nir_nan = ctx.open_cog("mem://hpm_nir_nan.tif").await.unwrap();
        let pan_3857 = ctx.open_cog("mem://hpm_pan_3857.tif").await.unwrap();

        let crs = CrsModel::Geographic;
        let b4 = [1, 2, 3, 4, 0];

        // 1. HPM with hpm_ratio = 0.0 triggers auto-ratio inference (ms_g/pan_g = 4.0 -> halo = 2).
        let hpm_auto = PansharpenParams {
            method: PansharpenMethod::Hpm,
            weights: [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0],
            has_nir: false,
            hpm_ratio: 0.0,
        };
        let mut p = base_strip_params(&crs, &hpm_auto, &b4, 4, OutputFormat::RawF32);
        p.w = 16;
        p.h = 16;
        let raw_auto = render_pansharpen_strips(
            &ctx,
            &[r.clone(), g.clone(), b.clone(), pan_step_cog.clone()],
            &p,
        )
        .await
        .unwrap();
        let [ar, ag, ab] = unpack_f32_planes(&raw_auto, 16, 16);

        // Far from step (col 2 and col 13): local mean == pv => gain == 1.0 => [20, 40, 60]
        let left_interior = 8 * 16 + 2;
        let right_interior = 8 * 16 + 13;
        assert!((ar[left_interior] - 20.0).abs() < 1e-4);
        assert!((ag[left_interior] - 40.0).abs() < 1e-4);
        assert!((ab[left_interior] - 60.0).abs() < 1e-4);
        assert!((ar[right_interior] - 20.0).abs() < 1e-4);

        // Adjacent to step: col 7 (pv=20 < lp) is darkened; col 8 (pv=80 > lp) is brightened.
        let left_edge = 8 * 16 + 7;
        let right_edge = 8 * 16 + 8;
        assert!(ar[left_edge] < 20.0, "dark side of edge should darken: {}", ar[left_edge]);
        assert!(ar[right_edge] > 20.0, "bright side of edge should brighten: {}", ar[right_edge]);

        // Col 6 is distance 2 from step: with auto-inferred halo=2 (5x5 box), col 6 sees col 8 (80.0),
        // so lp > 20 and ar[8*16 + 6] < 20.0. With explicit hpm_ratio=2.0 (halo=1, 3x3 box), col 6
        // only sees cols 5..=7 (all 20.0), so ar[8*16 + 6] == 20.0. This proves auto-ratio ran!
        let hpm_r2 = hpm_auto.with_hpm_ratio(2.0);
        let mut p_r2 = p;
        p_r2.params = &hpm_r2;
        let raw_r2 = render_pansharpen_strips(
            &ctx,
            &[r.clone(), g.clone(), b.clone(), pan_step_cog.clone()],
            &p_r2,
        )
        .await
        .unwrap();
        let [r2_r, _, _] = unpack_f32_planes(&raw_r2, 16, 16);
        assert!(
            ar[8 * 16 + 6] < 19.5,
            "auto-inferred ratio 4.0 (radius 2) must modulate col 6, got {}",
            ar[8 * 16 + 6]
        );
        assert!(
            (r2_r[8 * 16 + 6] - 20.0).abs() < 1e-4,
            "explicit ratio 2.0 (radius 1) must keep col 6 unmodulated, got {}",
            r2_r[8 * 16 + 6]
        );

        // 2. 5-band HPM with NIR NaN in bottom half propagates NaN to all 3 output planes.
        let hpm_nir = PansharpenParams {
            method: PansharpenMethod::Hpm,
            weights: [0.25; 4],
            has_nir: true,
            hpm_ratio: 2.0,
        };
        let b5 = [1, 2, 3, 4, 5];
        let mut p5 = base_strip_params(&crs, &hpm_nir, &b5, 5, OutputFormat::RawF32);
        p5.w = 8;
        p5.h = 8;
        let raw_hpm5 = render_pansharpen_strips(
            &ctx,
            &[r.clone(), g.clone(), b.clone(), nir_nan, pan_step_cog],
            &p5,
        )
        .await
        .unwrap();
        let [hr5, hg5, hb5] = unpack_f32_planes(&raw_hpm5, 8, 8);
        assert!(hr5[..32].iter().all(|v| v.is_finite()));
        assert!(hr5[32..].iter().all(|v| v.is_nan()));
        assert!(hg5[32..].iter().all(|v| v.is_nan()));
        assert!(hb5[32..].iter().all(|v| v.is_nan()));

        // 3. HPM with differing MS/PAN CRS (4326 vs 3857) and hpm_ratio=0.0 skips auto-ratio safely.
        let mut p_crs = base_strip_params(&crs, &hpm_auto, &b4, 4, OutputFormat::RawF32);
        p_crs.w = 8;
        p_crs.h = 8;
        let raw_crs = render_pansharpen_strips(&ctx, &[r, g, b, pan_3857], &p_crs)
            .await
            .unwrap();
        let [cr, cg, cb] = unpack_f32_planes(&raw_crs, 8, 8);
        assert!(cr.iter().all(|&v| (v - 20.0).abs() < 1e-3));
        assert!(cg.iter().all(|&v| (v - 40.0).abs() < 1e-3));
        assert!(cb.iter().all(|&v| (v - 60.0).abs() < 1e-3));
    }

    #[tokio::test]
    async fn render_pansharpen_strips_nodata_override_partial_nan_and_polygon_mask_propagation() {
        let bbox = [0.0, 0.0, 8.0, 8.0];
        let store = MemoryByteStore::new();
        store.insert("mem://nd_r.tif", make_const_cog_bytes(4, 4, bbox, 4326, 20.0));
        // G has NaN in top half (rows 0..2), valid 40.0 in bottom half (rows 2..4)
        let mut g_plane = vec![40.0f32; 4 * 4];
        for v in &mut g_plane[..8] {
            *v = f32::NAN;
        }
        store.insert("mem://nd_g.tif", make_f32_cog_bytes(4, 4, bbox, 4326, &[g_plane]));
        store.insert("mem://nd_g_valid.tif", make_const_cog_bytes(4, 4, bbox, 4326, 40.0));
        store.insert("mem://nd_b.tif", make_const_cog_bytes(4, 4, bbox, 4326, 60.0));
        store.insert("mem://nd_pan.tif", make_const_cog_bytes(8, 8, bbox, 4326, 80.0));

        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let r = ctx.open_cog("mem://nd_r.tif").await.unwrap();
        let g_nan = ctx.open_cog("mem://nd_g.tif").await.unwrap();
        let g_ok = ctx.open_cog("mem://nd_g_valid.tif").await.unwrap();
        let b = ctx.open_cog("mem://nd_b.tif").await.unwrap();
        let pan = ctx.open_cog("mem://nd_pan.tif").await.unwrap();

        let crs = CrsModel::Geographic;
        let b4 = [1, 2, 3, 4, 0];
        let brovey = PansharpenParams::default();

        // 1. Partial NaN in G propagates conjunctively to all 3 bands (RawF32) and alpha=0 (RawRgba).
        let raw = render_pansharpen_strips(
            &ctx,
            &[r.clone(), g_nan.clone(), b.clone(), pan.clone()],
            &base_strip_params(&crs, &brovey, &b4, 4, OutputFormat::RawF32),
        )
        .await
        .unwrap();
        let [or, og, ob] = unpack_f32_planes(&raw, 8, 8);
        // Top 4 rows (32 px) NaN; bottom 4 rows (32 px) finite [40, 80, 120]
        assert!(or[..32].iter().all(|v| v.is_nan()));
        assert!(og[..32].iter().all(|v| v.is_nan()));
        assert!(ob[..32].iter().all(|v| v.is_nan()));
        assert!(or[32..].iter().all(|&v| (v - 40.0).abs() < 1e-4));
        assert!(og[32..].iter().all(|&v| (v - 80.0).abs() < 1e-4));
        assert!(ob[32..].iter().all(|&v| (v - 120.0).abs() < 1e-4));

        let rgba = render_pansharpen_strips(
            &ctx,
            &[r.clone(), g_nan, b.clone(), pan.clone()],
            &base_strip_params(&crs, &brovey, &b4, 4, OutputFormat::RawRgba),
        )
        .await
        .unwrap();
        assert_eq!(rgba.len(), 8 * 8 * 4);
        for px in rgba[..32 * 4].chunks_exact(4) {
            assert_eq!(px, [0, 0, 0, 0]);
        }
        for px in rgba[32 * 4..].chunks_exact(4) {
            assert_eq!(px, [40, 80, 120, 255]);
        }

        // 2. nodata_override matching PAN value masks entire output to NaN / transparent.
        let mut p_nd = base_strip_params(&crs, &brovey, &b4, 4, OutputFormat::RawRgba);
        p_nd.nodata_override = Some(80.0);
        let rgba_nd = render_pansharpen_strips(
            &ctx,
            &[r.clone(), g_ok.clone(), b.clone(), pan.clone()],
            &p_nd,
        )
        .await
        .unwrap();
        assert!(rgba_nd.iter().all(|&byte| byte == 0));

        // 3. Polygon mask covering bottom-left quadrant [0, 0, 4, 4] masks both Brovey and HPM
        //    (HPM passes slot_poly=None for the halo-padded PAN slot, relying on MS masking).
        let (poly_mask, _) = PolygonMask::from_geojson(&serde_json::json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 0.0]]]
        }))
        .expect("valid polygon mask");

        for params in [
            PansharpenParams::default(),
            PansharpenParams::from_weights(PansharpenMethod::Hpm, None, false).unwrap(),
        ] {
            let mut p_poly = base_strip_params(&crs, &params, &b4, 4, OutputFormat::RawRgba);
            p_poly.poly_mask = Some(&poly_mask);
            let out = render_pansharpen_strips(
                &ctx,
                &[r.clone(), g_ok.clone(), b.clone(), pan.clone()],
                &p_poly,
            )
            .await
            .unwrap();
            // Row 0 is y in [7, 8] (outside polygon); row 6, col 1 is x in [1,2], y in [1,2] (inside).
            let outside_px = &out[6 * 4..6 * 4 + 4];
            let inside_px = &out[(6 * 8 + 1) * 4..(6 * 8 + 1) * 4 + 4];
            assert_eq!(outside_px[3], 0, "outside polygon must be transparent for {:?}", params.method);
            assert_eq!(inside_px[3], 255, "inside polygon must be opaque for {:?}", params.method);
        }
    }

    #[tokio::test]
    async fn render_pansharpen_strips_formats_rescale_color_formula_and_asset_bands() {
        let bbox = [0.0, 0.0, 8.0, 8.0];
        let store = MemoryByteStore::new();
        // Single 3-band MS COG (R=20, G=40, B=60) + separate higher-res 1-band PAN COG (80)
        store.insert(
            "mem://fmt_ms3.tif",
            make_f32_cog_bytes(
                4,
                4,
                bbox,
                4326,
                &[vec![20.0; 16], vec![40.0; 16], vec![60.0; 16]],
            ),
        );
        store.insert("mem://fmt_pan.tif", make_const_cog_bytes(8, 8, bbox, 4326, 80.0));

        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let ms3 = ctx.open_cog("mem://fmt_ms3.tif").await.unwrap();
        let pan = ctx.open_cog("mem://fmt_pan.tif").await.unwrap();
        let cogs = [ms3.clone(), ms3.clone(), ms3, pan];
        let asset_bands = [1u16, 2, 3, 1];
        let b4 = [1, 2, 3, 4, 0];
        let crs = CrsModel::Geographic;
        let brovey = PansharpenParams::default();

        // 1. RawF64 via asset_bands remapping: Brovey produces [40, 80, 120] widened to f64.
        let mut p_f64 = base_strip_params(&crs, &brovey, &b4, 4, OutputFormat::RawF64);
        p_f64.asset_bands = Some(&asset_bands);
        p_f64.w = 4;
        p_f64.h = 4;
        let raw_f64 = render_pansharpen_strips(&ctx, &cogs, &p_f64).await.unwrap();
        assert_eq!(raw_f64.len(), 3 * 16 * 8);
        let vals_f64: Vec<f64> = raw_f64
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c))
            .collect();
        assert!(vals_f64[..16].iter().all(|&v| (v - 40.0).abs() < 1e-4));
        assert!(vals_f64[16..32].iter().all(|&v| (v - 80.0).abs() < 1e-4));
        assert!(vals_f64[32..].iter().all(|&v| (v - 120.0).abs() < 1e-4));

        // 2. Npy (with and without return_mask) and NpyF64
        for (fmt, ret_mask) in [
            (OutputFormat::Npy, false),
            (OutputFormat::Npy, true),
            (OutputFormat::NpyF64, false),
        ] {
            let mut p_npy = base_strip_params(&crs, &brovey, &b4, 4, fmt);
            p_npy.asset_bands = Some(&asset_bands);
            p_npy.w = 4;
            p_npy.h = 4;
            p_npy.return_mask = ret_mask;
            let npy = render_pansharpen_strips(&ctx, &cogs, &p_npy).await.unwrap();
            assert!(npy.starts_with(b"\x93NUMPY"), "expected NPY header for {fmt:?}");
        }

        // 3. RawRgba with clamping (rescale_min=[50, 0, 0], rescale_max=[100, 100, 100]):
        //    R=40 < 50 -> 0; G=80 -> (80/100)*255 = 204; B=120 > 100 -> 255
        let mut p_rgba = base_strip_params(&crs, &brovey, &b4, 4, OutputFormat::RawRgba);
        p_rgba.asset_bands = Some(&asset_bands);
        p_rgba.w = 4;
        p_rgba.h = 4;
        p_rgba.rescale_min = [50.0, 0.0, 0.0];
        p_rgba.rescale_max = [100.0, 100.0, 100.0];
        let rgba = render_pansharpen_strips(&ctx, &cogs, &p_rgba).await.unwrap();
        assert_eq!(rgba.len(), 16 * 4);
        assert_eq!(&rgba[0..4], &[0, 204, 255, 255]);

        // 4. ColorFormula modifies RGBA channels in place while keeping alpha=255
        //    (rio-color `gamma RGB 2.0` applies x^(1/2.0), brightening mid-tone G: 204 -> ~228).
        let cf = ColorFormula::parse("gamma RGB 2.0").unwrap();
        let mut p_cf = p_rgba;
        p_cf.color_formula = Some(&cf);
        let rgba_cf = render_pansharpen_strips(&ctx, &cogs, &p_cf).await.unwrap();
        assert_eq!(rgba_cf[0], 0);
        assert!(
            rgba_cf[1] > 204 && rgba_cf[1] < 255,
            "gamma 2.0 should brighten mid-tone G: {}",
            rgba_cf[1]
        );
        assert_eq!(rgba_cf[2], 255);
        assert_eq!(rgba_cf[3], 255);

        // 5. PNG output format
        let mut p_png = base_strip_params(&crs, &brovey, &b4, 4, OutputFormat::Png);
        p_png.asset_bands = Some(&asset_bands);
        p_png.w = 4;
        p_png.h = 4;
        let png = render_pansharpen_strips(&ctx, &cogs, &p_png).await.unwrap();
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
    }

    #[tokio::test]
    async fn render_pansharpen_strips_multi_strip_streaming_and_working_memory_budget() {
        let bbox = [0.0, 0.0, 8.0, 8.0];
        let store = MemoryByteStore::new();
        store.insert("mem://ms_r.tif", make_const_cog_bytes(4, 4, bbox, 4326, 20.0));
        store.insert("mem://ms_g.tif", make_const_cog_bytes(4, 4, bbox, 4326, 40.0));
        store.insert("mem://ms_b.tif", make_const_cog_bytes(4, 4, bbox, 4326, 60.0));
        store.insert("mem://ms_pan.tif", make_const_cog_bytes(8, 8, bbox, 4326, 80.0));

        let budget = Arc::new(cogzilla_raster::WorkingMemoryBudget::new(32 * 1024 * 1024));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024).with_working_mem(Arc::clone(&budget));
        let r = ctx.open_cog("mem://ms_r.tif").await.unwrap();
        let g = ctx.open_cog("mem://ms_g.tif").await.unwrap();
        let b = ctx.open_cog("mem://ms_b.tif").await.unwrap();
        let pan = ctx.open_cog("mem://ms_pan.tif").await.unwrap();
        let cogs = [r, g, b, pan];
        let b4 = [1, 2, 3, 4, 0];
        let crs = CrsModel::Geographic;

        // 1. Multi-strip path: 1024 * 260 = 266,240 > 512 * 512 => strip_h = 256 (2 strips: 256 + 4 rows).
        //    Test both Brovey (scanline) and HPM (strip with halo) across the strip boundary.
        for (params, expected_rgb) in [
            (PansharpenParams::default(), [40u8, 80, 120, 255]),
            (
                PansharpenParams::from_weights(PansharpenMethod::Hpm, None, false).unwrap(),
                [20u8, 40, 60, 255],
            ),
        ] {
            let mut p = base_strip_params(&crs, &params, &b4, 4, OutputFormat::RawRgba);
            p.w = 1024;
            p.h = 260;
            let rgba = render_pansharpen_strips(&ctx, &cogs, &p).await.unwrap();
            assert_eq!(rgba.len(), 1024 * 260 * 4);
            for row in [0usize, 255, 256, 259] {
                let off = (row * 1024 + 512) * 4;
                assert_eq!(
                    &rgba[off..off + 4],
                    &expected_rgb,
                    "mismatch at row {row} for {:?}",
                    params.method
                );
            }
            assert_eq!(budget.live_bytes(), 0);
        }

        // 2. Request exceeding working memory budget fails fast with WorkError::TooLarge.
        //    2048 * 2048 RawF32 => out_bytes = 48 MiB > 32 MiB budget.
        let brovey = PansharpenParams::default();
        let mut p_big = base_strip_params(&crs, &brovey, &b4, 4, OutputFormat::RawF32);
        p_big.w = 2048;
        p_big.h = 2048;
        let err = render_pansharpen_strips(&ctx, &cogs, &p_big)
            .await
            .expect_err("request exceeding working-memory budget must fail");
        assert!(
            matches!(err, TilerError::Work(cogzilla_raster::WorkError::TooLarge { .. })),
            "expected WorkError::TooLarge, got {err:?}"
        );
        assert_eq!(budget.live_bytes(), 0);
        assert!(budget.snapshot().rejected_too_large >= 1);
    }

    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn try_render_pansharpen_gpu_returns_none_without_gpu() {
        let bbox = [0.0, 0.0, 8.0, 8.0];
        let store = MemoryByteStore::new();
        store.insert("mem://gpu_c.tif", make_const_cog_bytes(4, 4, bbox, 4326, 10.0));
        let ctx = TilerContext::new(store, 1024 * 1024);
        let c = ctx.open_cog("mem://gpu_c.tif").await.unwrap();
        let crs = CrsModel::Geographic;
        let b4 = [1, 2, 3, 4, 0];
        let brovey = PansharpenParams::default();
        let p = base_strip_params(&crs, &brovey, &b4, 4, OutputFormat::RawF32);
        let res = try_render_pansharpen_gpu(&ctx, &[c.clone(), c.clone(), c.clone(), c], &p)
            .await
            .unwrap();
        assert!(res.is_none());
    }
}
