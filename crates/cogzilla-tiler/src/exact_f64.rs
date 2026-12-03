//! Exact f64 array extraction over bounding boxes with optional orthorectification.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;
use cogzilla_proj::LonDomain;
use cogzilla_tiff::PlanarConfig;
use cogzilla_zonal::PolygonMask;

use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;

#[inline]
pub(crate) fn decode_mask_for_ifd(
    ifd: &cogzilla_tiff::IfdMeta,
    return_mask: bool,
) -> cogzilla_raster::DecodeMask {
    cogzilla_raster::DecodeMask::from_mask_mode(
        cogzilla_io::ifd_has_alpha_or_mask(ifd),
        return_mask,
    )
}

pub(crate) async fn fetch_blocks_for_mask_mode<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cog: &cogzilla_io::OpenedCog,
    ifd_idx: usize,
    indices: &[Option<u32>],
    return_mask: bool,
) -> Result<Vec<Option<Arc<cogzilla_codec::DecodedTile>>>, cogzilla_io::IoError> {
    if decode_mask_for_ifd(&cog.index.ifds[ifd_idx], return_mask)
        == cogzilla_raster::DecodeMask::Bypass
    {
        ctx.get_blocks_unmasked(cog, ifd_idx, indices).await
    } else {
        ctx.get_blocks(cog, ifd_idx, indices).await
    }
}

/// Borrowed parameter bundle for [`render_exact_f64_array_with_ortho`].
#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(feature = "server-compat"), allow(unreachable_pub))]
pub struct ExactF64RenderRequest<'a> {
    /// Target bounding box in `dst_crs` (or native pixel space when `native_preview` is `true`).
    pub bbox: [f64; 4],
    /// Destination coordinate reference system.
    pub dst_crs: &'a cogzilla_proj::CrsModel,
    /// When `true`, render directly in native pixel space without CRS reprojection.
    pub native_preview: bool,
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Optional polygon/line/point mask in `dst_crs`.
    pub poly_mask: Option<&'a PolygonMask>,
    /// 1-based band indices to extract.
    pub bands_1based: &'a [u16],
    /// Resampling kernel.
    pub resample: ResampleMode,
    /// Optional nodata override.
    pub nodata_override: Option<f64>,
    /// Whether to apply scale/offset unscaling.
    pub unscale: bool,
    /// Output sample type used when encoding `.npy` output.
    pub out_kind: cogzilla_raster::SampleType,
    /// Whether to apply embedded alpha/mask bands.
    pub return_mask: bool,
    /// When `true`, emit raw little-endian `f64` planes; otherwise emit `.npy`.
    pub as_raw_f64: bool,
    /// When `true`, return an all-nodata buffer instead of `Empty` if no pixels intersect.
    pub allow_empty: bool,
    /// Orthorectification / RPC options.
    pub ortho: &'a crate::ortho::OrthoOptions,
}

/// Full-precision `f64` data-array renderer for wide TIFF sample types (`Uint32`, `Int32`,
/// `Uint64`, `Int64`, `Float64`) on unstyled `.npy` and `.tif` routes (`/cog/preview`,
/// `/cog/bbox`, `/cog/feature`, `/cog/tiles`), bypassing `f32` quantization while leaving the
/// hot 8-bit/f32 render path untouched.
#[cfg_attr(not(feature = "server-compat"), allow(unreachable_pub))]
pub async fn render_exact_f64_array_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    req: &ExactF64RenderRequest<'_>,
) -> Result<Bytes, TilerError> {
    let ExactF64RenderRequest {
        mut bbox,
        dst_crs,
        native_preview,
        width,
        height,
        poly_mask,
        bands_1based,
        resample,
        nodata_override,
        unscale,
        out_kind,
        return_mask,
        as_raw_f64,
        allow_empty,
        ortho,
    } = *req;
    if !native_preview {
        bbox = crate::geo::normalize_render_bbox(bbox, dst_crs)?;
    }
    let w = width.clamp(1, 4096) as usize;
    let h = height.clamp(1, 4096) as usize;
    let crs = if native_preview && !cog.index.is_georeferenced {
        cogzilla_proj::CrsModel::Geographic
    } else {
        engine.get_or_build_crs(cog)?
    };
    let dlx = (bbox[2] - bbox[0]) / (w as f64);
    let dly = (bbox[3] - bbox[1]) / (h as f64);
    let rpc_ctx = if !native_preview {
        crate::ortho::resolve_cog_rpc(cog, ortho)?
    } else {
        None
    };
    let mut target_res: Option<(f64, f64)> = None;
    let ifd_idx = if native_preview {
        let full = cog.index.full_res();
        let rx0 = full.pixel_to_crs.a.hypot(full.pixel_to_crs.d);
        let ry0 = full.pixel_to_crs.b.hypot(full.pixel_to_crs.e);
        cog.index
            .select_ifd(rx0 * (full.width as f64) / (w as f64), ry0 * (full.height as f64) / (h as f64))
    } else if let Some(ref resolved) = rpc_ctx {
        let (rx, ry) = crate::ortho::target_deg_res_for_bbox(dst_crs, bbox, w, h);
        target_res = Some((rx, ry));
        crate::ortho::select_rpc_ifd(&cog.index, &resolved.model, rx, ry)
    } else {
        let cx = 0.5 * (bbox[0] + bbox[2]);
        let cy = 0.5 * (bbox[1] + bbox[3]);
        let (s0x, s0y) = crate::geo::dst_to_src_crs(dst_crs, &crs, LonDomain::NONE, cx, cy);
        let (s1x, s1y) = crate::geo::dst_to_src_crs(dst_crs, &crs, LonDomain::NONE, cx + dlx, cy);
        let (s2x, s2y) = crate::geo::dst_to_src_crs(dst_crs, &crs, LonDomain::NONE, cx, cy + dly);
        let rx = (s1x - s0x).hypot(s1y - s0y);
        let ry = (s2x - s0x).hypot(s2y - s0y);
        if rx.is_finite() && ry.is_finite() && rx > 0.0 && ry > 0.0 {
            target_res = Some((rx, ry));
            cog.index.select_ifd(rx, ry)
        } else {
            0
        }
    };
    let ifd = &cog.index.ifds[ifd_idx];
    // Source-pixel footprint of one output pixel, for widened kernels and footprint modes.
    let (scale_x_f64, scale_y_f64) = if native_preview {
        (ifd.width as f64 / w as f64, ifd.height as f64 / h as f64)
    } else if let Some((rx, ry)) = target_res {
        let ifd_rx = ifd.pixel_to_crs.a.hypot(ifd.pixel_to_crs.d);
        let ifd_ry = ifd.pixel_to_crs.b.hypot(ifd.pixel_to_crs.e);
        (
            if ifd_rx > 0.0 { rx / ifd_rx } else { 1.0 },
            if ifd_ry > 0.0 { ry / ifd_ry } else { 1.0 },
        )
    } else {
        (1.0, 1.0)
    };
    let (scale_x, scale_y) = (scale_x_f64 as f32, scale_y_f64 as f32);
    let widen_kernel = resample != ResampleMode::Nearest
        && cogzilla_kernel::kernel_widens(resample, scale_x, scale_y);
    let n_bands = bands_1based.len();
    for &b in bands_1based {
        if b == 0 || b > ifd.samples_per_pixel {
            return Err(TilerError::BadRequest(format!(
                "bidx {b} out of range (dataset has {} bands)",
                ifd.samples_per_pixel
            )));
        }
    }

    let mut us = vec![f64::NAN; w * h];
    let mut vs = vec![f64::NAN; w * h];
    let mut min_u = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;

    if native_preview {
        let sx = (ifd.width as f64) / (w as f64);
        let sy = (ifd.height as f64) / (h as f64);
        for py in 0..h {
            let v = (py as f64 + 0.5) * sy - 0.5;
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            for px in 0..w {
                let u = (px as f64 + 0.5) * sx - 0.5;
                min_u = min_u.min(u);
                max_u = max_u.max(u);
                us[py * w + px] = u;
                vs[py * w + px] = v;
            }
        }
    } else {
        if let Some(pm) = poly_mask {
            pm.check_work_budget(w * h)?;
        }
        let touched_mask: Option<Vec<bool>> =
            poly_mask.map(|pm| pm.rasterize_all_touched(w, h, bbox, dst_crs));
        let full = cog.index.full_res();
        let rpc_scale_x = (full.width as f64) / (ifd.width.max(1) as f64);
        let rpc_scale_y = (full.height as f64) / (ifd.height.max(1) as f64);
        let dem = if rpc_ctx.is_some()
            && let Some(ref dem_url) = ortho.dem_url
        {
            let wgs_b = crate::ortho::wgs84_bounds_for_dst_bbox(dst_crs, bbox);
            let tres = target_res.unwrap_or((1e-5, 1e-5));
            Some(
                crate::ortho::prefetch_dem_for_wgs84_bounds(
                    engine,
                    dem_url,
                    wgs_b,
                    tres,
                    ortho.rpc_height_offset,
                )
                .await?,
            )
        } else {
            None
        };
        let lon_domain = crs.lon_domain(&ifd.pixel_to_crs, ifd.width);
        let uv_ctx = crate::geo::DstToIfdUvContext {
            dst_crs,
            src_crs: &crs,
            lon_domain,
            crs_to_pixel: &ifd.crs_to_pixel,
            gcp_poly: ifd.gcp_poly.as_deref(),
            rpc_ctx: rpc_ctx.as_ref(),
            dem: dem.as_ref(),
            rpc_scale_x,
            rpc_scale_y,
        };
        for py in 0..h {
            let y = bbox[3] - (py as f64 + 0.5) * dly;
            for px in 0..w {
                if touched_mask.as_ref().is_some_and(|mask| !mask[py * w + px]) {
                    continue;
                }
                let x = bbox[0] + (px as f64 + 0.5) * dlx;
                let (u, v) = crate::geo::project_dst_to_ifd_uv(&uv_ctx, x, y);
                if u.is_finite() && v.is_finite() {
                    us[py * w + px] = u;
                    vs[py * w + px] = v;
                    if u >= -1.0 && v >= -1.0 && u <= ifd.width as f64 && v <= ifd.height as f64 {
                        min_u = min_u.min(u);
                        max_u = max_u.max(u);
                        min_v = min_v.min(v);
                        max_v = max_v.max(v);
                    }
                }
            }
        }
    }

    let pixels = w * h;
    if !native_preview && !allow_empty && (!min_u.is_finite() || !min_v.is_finite()) {
        let full = cog.index.full_res();
        let outside = if let Some(ref resolved) = rpc_ctx {
            let [cw, cs, ce, cn] = resolved
                .model
                .wgs84_bounds(full.width, full.height, resolved.base_height);
            let [bw, bs, be, bn] = crate::ortho::wgs84_bounds_for_dst_bbox(dst_crs, bbox);
            be < cw || bw > ce || bn < cs || bs > cn
        } else {
            !crate::geo::tile_box_intersects_cog(&crs, full, dst_crs, bbox)
        };
        if outside {
            return Err(TilerError::NotFound(format!(
                "bbox [{}, {}, {}, {}] is outside dataset bounds",
                bbox[0], bbox[1], bbox[2], bbox[3]
            )));
        }
    }
    let exact_int64_kind = (!as_raw_f64
        && !unscale
        && resample == ResampleMode::Nearest
        && ifd.sample_type == out_kind
        && matches!(
            out_kind,
            cogzilla_raster::SampleType::Int64 | cogzilla_raster::SampleType::Uint64
        ))
    .then_some(out_kind);

    if let Some(exact_kind) = exact_int64_kind {
        let mut out_i64 = if exact_kind == cogzilla_raster::SampleType::Int64 {
            vec![None; n_bands * pixels]
        } else {
            Vec::new()
        };
        let mut out_u64 = if exact_kind == cogzilla_raster::SampleType::Uint64 {
            vec![None; n_bands * pixels]
        } else {
            Vec::new()
        };
        if min_u.is_finite() && min_v.is_finite() {
            let max_c = (ifd.width as i32 - 1).max(0);
            let max_r = (ifd.height as i32 - 1).max(0);
            let c0 = (min_u.floor() as i32).saturating_sub(1).clamp(0, max_c) as u32;
            let c1 = (max_u.ceil() as i32).saturating_add(1).clamp(0, max_c) as u32;
            let r0 = (min_v.floor() as i32).saturating_sub(1).clamp(0, max_r) as u32;
            let r1 = (max_v.ceil() as i32).saturating_add(1).clamp(0, max_r) as u32;
            let tx0 = c0 / ifd.tile_width;
            let tx1 = c1 / ifd.tile_width;
            let ty0 = r0 / ifd.tile_height;
            let ty1 = r1 / ifd.tile_height;
            let gw = tx1 - tx0 + 1;
            let gh = ty1 - ty0 + 1;

            let sample_band = |src: &cogzilla_kernel::BandSource<'_>,
                               bi: usize,
                               out_i64: &mut [Option<i64>],
                               out_u64: &mut [Option<u64>]| {
                match exact_kind {
                    cogzilla_raster::SampleType::Int64 => {
                        let dst = &mut out_i64[bi * pixels..(bi + 1) * pixels];
                        for i in 0..pixels {
                            let (u, v) = (us[i], vs[i]);
                            if u.is_finite() && v.is_finite() && src.contains_sample_f64(u, v) {
                                let ix = (u + 0.5).floor() as i32;
                                let iy = (v + 0.5).floor() as i32;
                                dst[i] = src.sample_i64_checked(ix, iy);
                            }
                        }
                    }
                    cogzilla_raster::SampleType::Uint64 => {
                        let dst = &mut out_u64[bi * pixels..(bi + 1) * pixels];
                        for i in 0..pixels {
                            let (u, v) = (us[i], vs[i]);
                            if u.is_finite() && v.is_finite() && src.contains_sample_f64(u, v) {
                                let ix = (u + 0.5).floor() as i32;
                                let iy = (v + 0.5).floor() as i32;
                                dst[i] = src.sample_u64_checked(ix, iy);
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            };

            match ifd.planar_config {
                PlanarConfig::Chunky => {
                    let mut indices = Vec::with_capacity((gw * gh) as usize);
                    for ty in ty0..=ty1 {
                        for tx in tx0..=tx1 {
                            indices.push(Some(ifd.tile_index(tx, ty, 0) as u32));
                        }
                    }
                    let tiles = fetch_blocks_for_mask_mode(engine, cog, ifd_idx, &indices, return_mask).await?;
                    for (bi, &b1) in bands_1based.iter().enumerate() {
                        let b0 = (b1 - 1) as usize;
                        let band_refs: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles
                            .iter()
                            .map(|t| t.as_ref().and_then(|dt| dt.bands.get(b0)))
                            .collect();
                        let src = cogzilla_kernel::BandSource::new(
                            ifd.width, ifd.height, ifd.tile_width, ifd.tile_height,
                            tx0, ty0, gw, gh, &band_refs,
                        )
                        .with_nodata_override(nodata_override);
                        sample_band(&src, bi, &mut out_i64, &mut out_u64);
                    }
                }
                PlanarConfig::Planar => {
                    for (bi, &b1) in bands_1based.iter().enumerate() {
                        let b0 = (b1 - 1) as usize;
                        let mut indices = Vec::with_capacity((gw * gh) as usize);
                        for ty in ty0..=ty1 {
                            for tx in tx0..=tx1 {
                                indices.push(Some(ifd.tile_index(tx, ty, b0 as u16) as u32));
                            }
                        }
                        let tiles = fetch_blocks_for_mask_mode(engine, cog, ifd_idx, &indices, return_mask).await?;
                        let band_refs: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles
                            .iter()
                            .map(|t| t.as_ref().and_then(|dt| dt.bands.first()))
                            .collect();
                        let src = cogzilla_kernel::BandSource::new(
                            ifd.width, ifd.height, ifd.tile_width, ifd.tile_height,
                            tx0, ty0, gw, gh, &band_refs,
                        )
                        .with_nodata_override(nodata_override);
                        sample_band(&src, bi, &mut out_i64, &mut out_u64);
                    }
                }
            }
        }
        return Ok(match exact_kind {
            cogzilla_raster::SampleType::Int64 => {
                let absent = (!return_mask)
                    .then(|| match nodata_override {
                        Some(nd) => cogzilla_raster::exact_i64_from_f64(nd),
                        None => cog.index.nodata_i64.or_else(|| {
                            cog.index
                                .nodata_f64
                                .and_then(cogzilla_raster::exact_i64_from_f64)
                        }),
                    })
                    .flatten();
                cogzilla_kernel::encode_npy_exact_i64(&out_i64, n_bands, h, w, absent, return_mask)
            }
            cogzilla_raster::SampleType::Uint64 => {
                let absent = (!return_mask)
                    .then(|| match nodata_override {
                        Some(nd) => cogzilla_raster::exact_u64_from_f64(nd),
                        None => cog.index.nodata_u64.or_else(|| {
                            cog.index
                                .nodata_f64
                                .and_then(cogzilla_raster::exact_u64_from_f64)
                        }),
                    })
                    .flatten();
                cogzilla_kernel::encode_npy_exact_u64(&out_u64, n_bands, h, w, absent, return_mask)
            }
            _ => unreachable!(),
        });
    }

    let mut out_f64 = vec![f64::NAN; n_bands * pixels];
    if min_u.is_finite() && min_v.is_finite() {
        let is_footprint_mode = matches!(
            resample,
            ResampleMode::Average
                | ResampleMode::Mode
                | ResampleMode::Rms
                | ResampleMode::Min
                | ResampleMode::Max
                | ResampleMode::Med
                | ResampleMode::Q1
                | ResampleMode::Q3
                | ResampleMode::Sum
        );
        let max_c = (ifd.width as i32 - 1).max(0);
        let max_r = (ifd.height as i32 - 1).max(0);
        let (c0, c1, r0, r1) = if widen_kernel {
            let mx = cogzilla_kernel::widened_kernel_radius(resample, scale_x).ceil() as i32 + 1;
            let my = cogzilla_kernel::widened_kernel_radius(resample, scale_y).ceil() as i32 + 1;
            (
                (min_u.floor() as i32).saturating_sub(mx).clamp(0, max_c) as u32,
                (max_u.ceil() as i32).saturating_add(mx).clamp(0, max_c) as u32,
                (min_v.floor() as i32).saturating_sub(my).clamp(0, max_r) as u32,
                (max_v.ceil() as i32).saturating_add(my).clamp(0, max_r) as u32,
            )
        } else if is_footprint_mode {
            let hx = 0.5 * scale_x_f64.abs();
            let hy = 0.5 * scale_y_f64.abs();
            let c0 = ((min_u + 0.5 - hx).floor() as i32).clamp(0, max_c) as u32;
            let c1 = ((((max_u + 0.5 + hx).ceil() as i32) - 1).clamp(0, max_c) as u32).max(c0);
            let r0 = ((min_v + 0.5 - hy).floor() as i32).clamp(0, max_r) as u32;
            let r1 = ((((max_v + 0.5 + hy).ceil() as i32) - 1).clamp(0, max_r) as u32).max(r0);
            (c0, c1, r0, r1)
        } else {
            let pad: i32 = match resample {
                ResampleMode::Lanczos => 3,
                ResampleMode::Cubic | ResampleMode::CubicSpline | ResampleMode::Gauss => 2,
                _ => 1,
            };
            (
                (min_u.floor() as i32).saturating_sub(pad).clamp(0, max_c) as u32,
                (max_u.ceil() as i32).saturating_add(pad).clamp(0, max_c) as u32,
                (min_v.floor() as i32).saturating_sub(pad).clamp(0, max_r) as u32,
                (max_v.ceil() as i32).saturating_add(pad).clamp(0, max_r) as u32,
            )
        };
        let tx0 = c0 / ifd.tile_width;
        let tx1 = c1 / ifd.tile_width;
        let ty0 = r0 / ifd.tile_height;
        let ty1 = r1 / ifd.tile_height;
        let gw = tx1 - tx0 + 1;
        let gh = ty1 - ty0 + 1;

        match ifd.planar_config {
            PlanarConfig::Chunky => {
                let mut indices = Vec::with_capacity((gw * gh) as usize);
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        indices.push(Some(ifd.tile_index(tx, ty, 0) as u32));
                    }
                }
                let tiles = fetch_blocks_for_mask_mode(engine, cog, ifd_idx, &indices, return_mask).await?;
                for (bi, &b1) in bands_1based.iter().enumerate() {
                    let b0 = (b1 - 1) as usize;
                    let band_refs: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles
                        .iter()
                        .map(|t| t.as_ref().and_then(|dt| dt.bands.get(b0)))
                        .collect();
                    let mut src = cogzilla_kernel::BandSource::new(
                        ifd.width, ifd.height, ifd.tile_width, ifd.tile_height,
                        tx0, ty0, gw, gh, &band_refs,
                    )
                    .with_nodata_override(nodata_override);
                    if unscale {
                        let sc = cog.index.band_scale_f64(b0);
                        let off = cog.index.band_offset_f64(b0);
                        src = src.with_scale_offset_f64(sc, off);
                    }
                    let dst = &mut out_f64[bi * pixels..(bi + 1) * pixels];
                    for i in 0..pixels {
                        dst[i] = if widen_kernel {
                            cogzilla_kernel::sample_f64_kernel_widened(&src, us[i], vs[i], scale_x, scale_y, resample)
                        } else {
                            cogzilla_kernel::sample_f64_scaled(&src, us[i], vs[i], scale_x_f64, scale_y_f64, resample)
                        };
                    }
                }
            }
            PlanarConfig::Planar => {
                for (bi, &b1) in bands_1based.iter().enumerate() {
                    let b0 = (b1 - 1) as usize;
                    let mut indices = Vec::with_capacity((gw * gh) as usize);
                    for ty in ty0..=ty1 {
                        for tx in tx0..=tx1 {
                            indices.push(Some(ifd.tile_index(tx, ty, b0 as u16) as u32));
                        }
                    }
                    let tiles = fetch_blocks_for_mask_mode(engine, cog, ifd_idx, &indices, return_mask).await?;
                    let band_refs: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles
                        .iter()
                        .map(|t| t.as_ref().and_then(|dt| dt.bands.first()))
                        .collect();
                    let mut src = cogzilla_kernel::BandSource::new(
                        ifd.width, ifd.height, ifd.tile_width, ifd.tile_height,
                        tx0, ty0, gw, gh, &band_refs,
                    )
                    .with_nodata_override(nodata_override);
                    if unscale {
                        let sc = cog.index.band_scale_f64(b0);
                        let off = cog.index.band_offset_f64(b0);
                        src = src.with_scale_offset_f64(sc, off);
                    }
                    let dst = &mut out_f64[bi * pixels..(bi + 1) * pixels];
                    for i in 0..pixels {
                        dst[i] = if widen_kernel {
                            cogzilla_kernel::sample_f64_kernel_widened(&src, us[i], vs[i], scale_x, scale_y, resample)
                        } else {
                            cogzilla_kernel::sample_f64_scaled(&src, us[i], vs[i], scale_x_f64, scale_y_f64, resample)
                        };
                    }
                }
            }
        }
    }

    let bytes = if as_raw_f64 {
        let mut raw = Vec::with_capacity(out_f64.len() * 8);
        for &v in &out_f64 {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        Bytes::from(raw)
    } else {
        let absent = crate::output::select::npy_absent_fill(
            unscale,
            return_mask,
            nodata_override
                .or(cog.index.nodata_f64)
                .or_else(|| cog.index.nodata.map(f64::from)),
        );
        let round = crate::array_type::ArrayRule::Data {
            unscale,
            resampled: resample != ResampleMode::Nearest,
        }
        .rounding(out_kind);
        cogzilla_kernel::encode_npy_typed_f64_with(
            &out_f64,
            n_bands,
            h,
            w,
            out_kind,
            absent,
            return_mask,
            |v| round.map_or(v, |f| f(v)),
        )
    };
    Ok(bytes)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::ortho::OrthoOptions;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_proj::CrsModel;
    use cogzilla_raster::SampleType;
    use cogzilla_tiff::geotiff::{
        GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, GeoTiffWriteOptions,
        write_geotiff_with_options,
    };

    fn parse_npy(bytes: &[u8]) -> (&str, &[u8]) {
        assert!(bytes.len() >= 10);
        assert_eq!(&bytes[..6], b"\x93NUMPY");
        let hlen = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        let header = std::str::from_utf8(&bytes[10..10 + hlen]).expect("utf8 npy header");
        (header, &bytes[10 + hlen..])
    }

    fn decode_raw_f64(bytes: &[u8]) -> Vec<f64> {
        assert_eq!(bytes.len() % 8, 0);
        bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn make_tif(
        width: u32,
        height: u32,
        bands: u16,
        sample: GeoTiffSample,
        layout: GeoTiffLayout,
        extra_samples: &[u16],
        nodata: Option<&str>,
        bbox: [f64; 4],
        raw: &[u8],
    ) -> Bytes {
        let spec = GeoTiffSpec {
            width,
            height,
            bands,
            sample,
            sample_format_tag: true,
            layout,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples,
            nodata,
            bbox,
            epsg: 4326,
        };
        let opts = GeoTiffWriteOptions {
            tile_size: Some(16),
            ..GeoTiffWriteOptions::default()
        };
        write_geotiff_with_options(&spec, opts, |buf| buf.extend_from_slice(raw))
    }

    #[tokio::test]
    async fn f64_exact_raw_and_npy_preserve_precision_nodata_override_and_unscale() {
        let store = MemoryByteStore::new();
        // 4x4 Float64 COG over [0, 0, 4, 4] (1 deg/pixel).
        let base = 1_000_000_000.125_f64; // loses precision in f32
        let mut vals = [base; 16];
        vals[0] = -9999.0; // file nodata
        vals[1] = 42.0; // will be overridden as nodata in second check
        vals[5] = -9_007_199_254_740_991.0; // exact 53-bit integer
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        store.insert(
            "mem://f64.tif",
            make_tif(
                4,
                4,
                1,
                GeoTiffSample::F64,
                GeoTiffLayout::Chunky,
                &[],
                Some("-9999"),
                [0.0, 0.0, 4.0, 4.0],
                &raw,
            ),
        );

        let ctx = TilerContext::new(store, 1024 * 1024);
        let cog = ctx.open_cog("mem://f64.tif").await.unwrap();
        let ortho = OrthoOptions::default();

        // 1. Raw f64 preserves bit-exact values and maps file nodata (-9999) to NaN.
        let req = ExactF64RenderRequest {
            bbox: [0.0, 0.0, 4.0, 4.0],
            dst_crs: &CrsModel::Geographic,
            native_preview: false,
            width: 4,
            height: 4,
            poly_mask: None,
            bands_1based: &[1],
            resample: ResampleMode::Nearest,
            nodata_override: None,
            unscale: false,
            out_kind: SampleType::Float64,
            return_mask: true,
            as_raw_f64: true,
            allow_empty: false,
            ortho: &ortho,
        };
        let out_raw = render_exact_f64_array_with_ortho(&ctx, &cog, &req).await.unwrap();
        let decoded = decode_raw_f64(&out_raw);
        assert_eq!(decoded.len(), 16);
        assert!(decoded[0].is_nan());
        assert_eq!(decoded[1], 42.0);
        assert_eq!(decoded[2], base);
        assert_eq!(decoded[5], -9_007_199_254_740_991.0);

        // 2. nodata_override masks value 42.0 to NaN.
        let req_nd = ExactF64RenderRequest {
            nodata_override: Some(42.0),
            ..req
        };
        let decoded_nd = decode_raw_f64(
            &render_exact_f64_array_with_ortho(&ctx, &cog, &req_nd)
                .await
                .unwrap(),
        );
        assert!(decoded_nd[1].is_nan());
        assert_eq!(decoded_nd[2], base);

        // 3. Unscale applies scale and offset from cog.index.
        let mut scaled_index = (*cog.index).clone();
        scaled_index.scales = vec![2.0];
        scaled_index.offsets = vec![10.0];
        scaled_index.scales_f64 = vec![2.0];
        scaled_index.offsets_f64 = vec![10.0];
        let scaled_cog = OpenedCog::from_index(501, cog.uri.clone(), scaled_index);
        let req_unscale = ExactF64RenderRequest {
            unscale: true,
            ..req
        };
        let decoded_scaled = decode_raw_f64(
            &render_exact_f64_array_with_ortho(&ctx, &scaled_cog, &req_unscale)
                .await
                .unwrap(),
        );
        assert!(decoded_scaled[0].is_nan());
        assert_eq!(decoded_scaled[1], 42.0 * 2.0 + 10.0);

        // 4. NPY encoding emits valid Float64 .npy payload.
        let req_npy = ExactF64RenderRequest {
            as_raw_f64: false,
            return_mask: false,
            ..req
        };
        let npy_bytes = render_exact_f64_array_with_ortho(&ctx, &cog, &req_npy)
            .await
            .unwrap();
        let (header, payload) = parse_npy(&npy_bytes);
        assert!(header.contains("<f8"), "unexpected header: {header}");
        assert_eq!(payload.len(), 16 * 8);
        let npy_vals = decode_raw_f64(payload);
        assert_eq!(npy_vals[2], base);
        assert_eq!(npy_vals[5], -9_007_199_254_740_991.0);
    }

    #[tokio::test]
    async fn exact_int64_and_uint64_npy_fast_paths_preserve_64bit_values_chunky_and_planar() {
        let store = MemoryByteStore::new();
        // 2x2, 2-band Int64 Chunky with values beyond f64 53-bit exact range.
        let i64_b1 = [i64::MAX - 5, i64::MIN + 7, 0, -1];
        let i64_b2 = [1_000_000_000_000_000_123_i64, -1_000_000_000_000_000_456_i64, 42, 99];
        let mut i64_chunky = Vec::with_capacity(4 * 2 * 8);
        for i in 0..4 {
            i64_chunky.extend_from_slice(&i64_b1[i].to_le_bytes());
            i64_chunky.extend_from_slice(&i64_b2[i].to_le_bytes());
        }
        store.insert(
            "mem://i64_chunky.tif",
            make_tif(
                2,
                2,
                2,
                GeoTiffSample::I64,
                GeoTiffLayout::Chunky,
                &[0],
                None,
                [0.0, 0.0, 2.0, 2.0],
                &i64_chunky,
            ),
        );

        // 2x2, 2-band Uint64 Planar with values beyond f64 53-bit exact range.
        let u64_b1 = [u64::MAX - 3, 1u64 << 60, 0, 7];
        let u64_b2 = [u64::MAX - 11, (1u64 << 61) + 9, 123, 456];
        let mut u64_planar = Vec::with_capacity(4 * 2 * 8);
        for &v in &u64_b1 {
            u64_planar.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &u64_b2 {
            u64_planar.extend_from_slice(&v.to_le_bytes());
        }
        store.insert(
            "mem://u64_planar.tif",
            make_tif(
                2,
                2,
                2,
                GeoTiffSample::U64,
                GeoTiffLayout::Planar,
                &[0],
                None,
                [0.0, 0.0, 2.0, 2.0],
                &u64_planar,
            ),
        );

        let ctx = TilerContext::new(store, 1024 * 1024);
        let ortho = OrthoOptions::default();

        // Int64 chunky exact .npy
        let cog_i64 = ctx.open_cog("mem://i64_chunky.tif").await.unwrap();
        let req_i64 = ExactF64RenderRequest {
            bbox: [0.0, 0.0, 2.0, 2.0],
            dst_crs: &CrsModel::Geographic,
            native_preview: false,
            width: 2,
            height: 2,
            poly_mask: None,
            bands_1based: &[1, 2],
            resample: ResampleMode::Nearest,
            nodata_override: None,
            unscale: false,
            out_kind: SampleType::Int64,
            return_mask: false,
            as_raw_f64: false,
            allow_empty: false,
            ortho: &ortho,
        };
        let npy_i64 = render_exact_f64_array_with_ortho(&ctx, &cog_i64, &req_i64)
            .await
            .unwrap();
        let (hdr_i64, pay_i64) = parse_npy(&npy_i64);
        assert!(hdr_i64.contains("<i8"), "unexpected header: {hdr_i64}");
        let got_i64: Vec<i64> = pay_i64
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(&got_i64[0..4], &i64_b1);
        assert_eq!(&got_i64[4..8], &i64_b2);

        // Uint64 planar exact .npy
        let cog_u64 = ctx.open_cog("mem://u64_planar.tif").await.unwrap();
        let req_u64 = ExactF64RenderRequest {
            out_kind: SampleType::Uint64,
            ..req_i64
        };
        let npy_u64 = render_exact_f64_array_with_ortho(&ctx, &cog_u64, &req_u64)
            .await
            .unwrap();
        let (hdr_u64, pay_u64) = parse_npy(&npy_u64);
        assert!(hdr_u64.contains("<u8"), "unexpected header: {hdr_u64}");
        let got_u64: Vec<u64> = pay_u64
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(&got_u64[0..4], &u64_b1);
        assert_eq!(&got_u64[4..8], &u64_b2);
    }

    #[tokio::test]
    async fn int64_and_uint64_nodata_override_fill_and_unrepresentable_fallback() {
        let store = MemoryByteStore::new();
        // 2x2 Int64 with file GDAL_NODATA = -9999; pixel 0 is file nodata, pixel 1 is 42,
        // pixels 2..4 are > 2^53.
        let i64_vals = [-9999_i64, 42, (1_i64 << 53) + 5, (1_i64 << 53) + 7];
        let i64_raw: Vec<u8> = i64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        store.insert(
            "mem://i64_nd.tif",
            make_tif(
                2,
                2,
                1,
                GeoTiffSample::I64,
                GeoTiffLayout::Chunky,
                &[],
                Some("-9999"),
                [0.0, 0.0, 2.0, 2.0],
                &i64_raw,
            ),
        );

        // 2x2 Uint64 with file GDAL_NODATA = 9999; pixel 0 is file nodata, pixel 1 is 42,
        // pixels 2..4 are > 2^53.
        let u64_vals = [9999_u64, 42, (1_u64 << 53) + 5, (1_u64 << 53) + 7];
        let u64_raw: Vec<u8> = u64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        store.insert(
            "mem://u64_nd.tif",
            make_tif(
                2,
                2,
                1,
                GeoTiffSample::U64,
                GeoTiffLayout::Chunky,
                &[],
                Some("9999"),
                [0.0, 0.0, 2.0, 2.0],
                &u64_raw,
            ),
        );

        let ctx = TilerContext::new(store, 1024 * 1024);
        let ortho = OrthoOptions::default();
        let cog_i64 = ctx.open_cog("mem://i64_nd.tif").await.unwrap();
        let cog_u64 = ctx.open_cog("mem://u64_nd.tif").await.unwrap();

        let base_i64 = ExactF64RenderRequest {
            bbox: [0.0, 0.0, 2.0, 2.0],
            dst_crs: &CrsModel::Geographic,
            native_preview: false,
            width: 2,
            height: 2,
            poly_mask: None,
            bands_1based: &[1],
            resample: ResampleMode::Nearest,
            nodata_override: None,
            unscale: false,
            out_kind: SampleType::Int64,
            return_mask: false,
            as_raw_f64: false,
            allow_empty: false,
            ortho: &ortho,
        };

        // 1. Int64 with nodata_override=42 (differs from file's -9999):
        //    both masked pixels (file nodata and override=42) must fill with 42, not -9999.
        let npy_i64_ovr = render_exact_f64_array_with_ortho(
            &ctx,
            &cog_i64,
            &ExactF64RenderRequest {
                nodata_override: Some(42.0),
                ..base_i64
            },
        )
        .await
        .unwrap();
        let (_, pay) = parse_npy(&npy_i64_ovr);
        let got_i64_ovr: Vec<i64> = pay
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got_i64_ovr, vec![42, 42, (1_i64 << 53) + 5, (1_i64 << 53) + 7]);

        // 2. Int64 with unrepresentable nodata_override=1e30:
        //    must NOT saturate to i64::MAX and must NOT fall back to file's -9999; fills with 0.
        let npy_i64_big = render_exact_f64_array_with_ortho(
            &ctx,
            &cog_i64,
            &ExactF64RenderRequest {
                nodata_override: Some(1e30),
                ..base_i64
            },
        )
        .await
        .unwrap();
        let (_, pay) = parse_npy(&npy_i64_big);
        let got_i64_big: Vec<i64> = pay
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got_i64_big, vec![0, 42, (1_i64 << 53) + 5, (1_i64 << 53) + 7]);

        let base_u64 = ExactF64RenderRequest {
            out_kind: SampleType::Uint64,
            ..base_i64
        };

        // 3. Uint64 with nodata_override=42 (differs from file's 9999): fills with 42.
        let npy_u64_ovr = render_exact_f64_array_with_ortho(
            &ctx,
            &cog_u64,
            &ExactF64RenderRequest {
                nodata_override: Some(42.0),
                ..base_u64
            },
        )
        .await
        .unwrap();
        let (_, pay) = parse_npy(&npy_u64_ovr);
        let got_u64_ovr: Vec<u64> = pay
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got_u64_ovr, vec![42, 42, (1_u64 << 53) + 5, (1_u64 << 53) + 7]);

        // 4. Uint64 with unrepresentable nodata_override=1e30 (and negative -1.0):
        //    must NOT saturate to u64::MAX and must NOT fall back to 9999; fills with 0.
        for bad_nd in [1e30_f64, -1.0_f64] {
            let npy_u64_bad = render_exact_f64_array_with_ortho(
                &ctx,
                &cog_u64,
                &ExactF64RenderRequest {
                    nodata_override: Some(bad_nd),
                    ..base_u64
                },
            )
            .await
            .unwrap();
            let (_, pay) = parse_npy(&npy_u64_bad);
            let got_u64_bad: Vec<u64> = pay
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(
                got_u64_bad,
                vec![0, 42, (1_u64 << 53) + 5, (1_u64 << 53) + 7],
                "failed for bad_nd={bad_nd}"
            );
        }
    }

    #[tokio::test]
    async fn resampling_modes_native_preview_bounds_errors_and_polygon_mask() {
        let store = MemoryByteStore::new();
        // 4x4 Float64 ramp: values 1.0..=16.0
        let vals: Vec<f64> = (1..=16).map(|v| v as f64).collect();
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        store.insert(
            "mem://ramp.tif",
            make_tif(
                4,
                4,
                1,
                GeoTiffSample::F64,
                GeoTiffLayout::Chunky,
                &[],
                None,
                [0.0, 0.0, 4.0, 4.0],
                &raw,
            ),
        );

        let ctx = TilerContext::new(store, 1024 * 1024);
        let cog = ctx.open_cog("mem://ramp.tif").await.unwrap();
        let ortho = OrthoOptions::default();

        // 1. Invalid band indices -> BadRequest.
        let bad_band = ExactF64RenderRequest {
            bbox: [0.0, 0.0, 4.0, 4.0],
            dst_crs: &CrsModel::Geographic,
            native_preview: false,
            width: 2,
            height: 2,
            poly_mask: None,
            bands_1based: &[0],
            resample: ResampleMode::Nearest,
            nodata_override: None,
            unscale: false,
            out_kind: SampleType::Float64,
            return_mask: true,
            as_raw_f64: true,
            allow_empty: false,
            ortho: &ortho,
        };
        assert!(matches!(
            render_exact_f64_array_with_ortho(&ctx, &cog, &bad_band).await,
            Err(TilerError::BadRequest(_))
        ));
        let bad_band_hi = ExactF64RenderRequest {
            bands_1based: &[2],
            ..bad_band
        };
        assert!(matches!(
            render_exact_f64_array_with_ortho(&ctx, &cog, &bad_band_hi).await,
            Err(TilerError::BadRequest(_))
        ));

        // 2. Outside dataset bounds -> NotFound when allow_empty=false, all-NaN when allow_empty=true.
        let outside_req = ExactF64RenderRequest {
            bbox: [50.0, 50.0, 54.0, 54.0],
            bands_1based: &[1],
            ..bad_band
        };
        assert!(matches!(
            render_exact_f64_array_with_ortho(&ctx, &cog, &outside_req).await,
            Err(TilerError::NotFound(_))
        ));
        let allow_empty_req = ExactF64RenderRequest {
            allow_empty: true,
            ..outside_req
        };
        let empty_vals = decode_raw_f64(
            &render_exact_f64_array_with_ortho(&ctx, &cog, &allow_empty_req)
                .await
                .unwrap(),
        );
        assert_eq!(empty_vals.len(), 4);
        assert!(empty_vals.iter().all(|v| v.is_nan()));

        // 3. Footprint resampling (Average) downsampling 4x4 -> 1x1 yields mean of 1..=16 = 8.5.
        let avg_req = ExactF64RenderRequest {
            bbox: [0.0, 0.0, 4.0, 4.0],
            width: 1,
            height: 1,
            bands_1based: &[1],
            resample: ResampleMode::Average,
            ..bad_band
        };
        let avg_vals = decode_raw_f64(
            &render_exact_f64_array_with_ortho(&ctx, &cog, &avg_req)
                .await
                .unwrap(),
        );
        assert_eq!(avg_vals.len(), 1);
        assert!((avg_vals[0] - 8.5).abs() < 1e-9, "got {}", avg_vals[0]);

        // 4. Widened Bilinear downsampling 4x4 -> 1x1 on symmetric linear ramp 1..=16
        // centered at (u=1.5, v=1.5) yields exact analytical value 8.5.
        let bilin_req = ExactF64RenderRequest {
            resample: ResampleMode::Bilinear,
            ..avg_req
        };
        let bilin_vals = decode_raw_f64(
            &render_exact_f64_array_with_ortho(&ctx, &cog, &bilin_req)
                .await
                .unwrap(),
        );
        assert_eq!(bilin_vals.len(), 1);
        assert!((bilin_vals[0] - 8.5).abs() < 1e-9, "got {}", bilin_vals[0]);

        // 5. Native preview works on a non-georeferenced COG.
        let mut ungeo_index = (*cog.index).clone();
        ungeo_index.is_georeferenced = false;
        let ungeo_cog = OpenedCog::from_index(502, cog.uri.clone(), ungeo_index);
        let native_req = ExactF64RenderRequest {
            native_preview: true,
            width: 4,
            height: 4,
            bands_1based: &[1],
            resample: ResampleMode::Nearest,
            ..bad_band
        };
        let native_vals = decode_raw_f64(
            &render_exact_f64_array_with_ortho(&ctx, &ungeo_cog, &native_req)
                .await
                .unwrap(),
        );
        assert_eq!(native_vals, vals);

        // 6. PolygonMask restricts sampling to pixels intersecting the polygon (left half [0..2, 0..4]).
        let gj = serde_json::json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 4.0], [0.0, 4.0], [0.0, 0.0]]]
        });
        let (poly_mask, _) = PolygonMask::from_geojson(&gj).expect("polygon mask");
        let masked_req = ExactF64RenderRequest {
            bbox: [0.0, 0.0, 4.0, 4.0],
            width: 4,
            height: 4,
            poly_mask: Some(&poly_mask),
            bands_1based: &[1],
            resample: ResampleMode::Nearest,
            ..bad_band
        };
        let masked_vals = decode_raw_f64(
            &render_exact_f64_array_with_ortho(&ctx, &cog, &masked_req)
                .await
                .unwrap(),
        );
        // Col 0 is inside polygon; col 3 is strictly outside.
        assert!(masked_vals[0].is_finite());
        assert!(masked_vals[3].is_nan());
    }

    #[tokio::test]
    async fn fetch_blocks_for_mask_mode_respects_return_mask_on_alpha_cog() {
        let store = MemoryByteStore::new();
        let mut pixels = vec![0u8; 16 * 16 * 2];
        for i in 0..(16 * 16) {
            pixels[i * 2] = 77;
            pixels[i * 2 + 1] = if i == 0 { 0 } else { 255 };
        }
        store.insert(
            "mem://alpha_f64.tif",
            make_tif(
                16,
                16,
                2,
                GeoTiffSample::U8,
                GeoTiffLayout::Chunky,
                &[2],
                None,
                [0.0, 0.0, 16.0, 16.0],
                &pixels,
            ),
        );
        let ctx = TilerContext::new(store, 1024 * 1024);
        let cog = ctx.open_cog("mem://alpha_f64.tif").await.unwrap();

        let masked = fetch_blocks_for_mask_mode(&ctx, &cog, 0, &[Some(0)], true)
            .await
            .unwrap();
        assert!(masked[0].as_ref().unwrap().bands[0].data.get_f64(0).is_nan());

        let unmasked = fetch_blocks_for_mask_mode(&ctx, &cog, 0, &[Some(0)], false)
            .await
            .unwrap();
        assert_eq!(unmasked[0].as_ref().unwrap().bands[0].data.get_f64(0), 77.0);
    }

    #[tokio::test]
    async fn parsed_tiff_f64_scale_precision_preserved_in_exact_f64_and_pgstac_warp_1698() {
        use cogzilla_tiff::tags::*;

        // >24 bits of mantissa precision so f32 rounding diverges from f64.
        let scale_f64 = 1.000_000_123_456_789_f64;
        let offset_f64 = 0.000_000_012_345_678_9_f64;
        assert_ne!(f64::from(scale_f64 as f32), scale_f64);
        let raw_val = 1000.0_f64;
        let expected = raw_val * scale_f64 + offset_f64;
        let lossy_f32_result = raw_val * f64::from(scale_f64 as f32) + f64::from(offset_f64 as f32);
        assert!((expected - lossy_f32_result).abs() > 1e-6);

        let xml = format!(
            "<GDALMetadata>\
             <Item name=\"SCALE\" sample=\"0\">{scale_f64:.17}</Item>\
             <Item name=\"OFFSET\" sample=\"0\">{offset_f64:.17}</Item>\
             </GDALMetadata>\0"
        );
        let raw_bytes: Vec<u8> = vec![raw_val; 4 * 4]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect();

        // Build a minimal georeferenced 4x4 Float64 TIFF (EPSG:4326, [0,0,4,4]) with GDAL_METADATA.
        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II");
        tiff.extend_from_slice(&42u16.to_le_bytes());
        tiff.extend_from_slice(&8u32.to_le_bytes());
        let n_entries: u16 = 15;
        let ifd_end = 8 + 2 + (n_entries as usize) * 12 + 4;
        let mut extra = Vec::new();
        let data_off = (ifd_end + extra.len()) as u32;
        extra.extend_from_slice(&raw_bytes);
        let scale_off = (ifd_end + extra.len()) as u32;
        for v in [1.0f64, 1.0, 0.0] {
            extra.extend_from_slice(&v.to_le_bytes());
        }
        let tie_off = (ifd_end + extra.len()) as u32;
        for v in [0.0f64, 0.0, 0.0, 0.0, 4.0, 0.0] {
            extra.extend_from_slice(&v.to_le_bytes());
        }
        let gkd_off = (ifd_end + extra.len()) as u32;
        for v in [1u16, 1, 0, 2, 1024, 0, 1, 2, 2048, 0, 1, 4326] {
            extra.extend_from_slice(&v.to_le_bytes());
        }
        let xml_off = (ifd_end + extra.len()) as u32;
        extra.extend_from_slice(xml.as_bytes());

        let mut entries: Vec<(u16, u16, u32, u32)> = vec![
            (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 4),
            (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 4),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 64),
            (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
            (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1),
            (TAG_STRIP_OFFSETS, TYPE_LONG, 1, data_off),
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1),
            (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 4),
            (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 1, raw_bytes.len() as u32),
            (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 1),
            (TAG_SAMPLE_FORMAT, TYPE_SHORT, 1, 3), // IEEE float
            (TAG_MODEL_PIXEL_SCALE, TYPE_DOUBLE, 3, scale_off),
            (TAG_MODEL_TIEPOINT, TYPE_DOUBLE, 6, tie_off),
            (TAG_GEO_KEY_DIRECTORY, TYPE_SHORT, 12, gkd_off),
            (TAG_GDAL_METADATA, TYPE_ASCII, xml.len() as u32, xml_off),
        ];
        entries.sort_by_key(|e| e.0);
        tiff.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, typ, cnt, val) in entries {
            tiff.extend_from_slice(&tag.to_le_bytes());
            tiff.extend_from_slice(&typ.to_le_bytes());
            tiff.extend_from_slice(&cnt.to_le_bytes());
            tiff.extend_from_slice(&val.to_le_bytes());
        }
        tiff.extend_from_slice(&0u32.to_le_bytes());
        tiff.extend_from_slice(&extra);

        let store = MemoryByteStore::new();
        store.insert("mem://f64_scale_1698.tif", tiff);
        let ctx = TilerContext::new(store, 1024 * 1024);
        let cog = ctx.open_cog("mem://f64_scale_1698.tif").await.unwrap();
        assert_eq!(cog.index.scales_f64[0], scale_f64);
        assert_eq!(cog.index.offsets_f64[0], offset_f64);

        // 1. exact_f64 path preserves full f64 scale/offset precision.
        let ortho = crate::ortho::OrthoOptions::default();
        let req = ExactF64RenderRequest {
            bbox: [0.0, 0.0, 4.0, 4.0],
            dst_crs: &CrsModel::Geographic,
            native_preview: false,
            width: 4,
            height: 4,
            poly_mask: None,
            bands_1based: &[1],
            resample: ResampleMode::Nearest,
            nodata_override: None,
            unscale: true,
            out_kind: SampleType::Float64,
            return_mask: true,
            as_raw_f64: true,
            allow_empty: false,
            ortho: &ortho,
        };
        let out_raw = render_exact_f64_array_with_ortho(&ctx, &cog, &req)
            .await
            .unwrap();
        let vals = decode_raw_f64(&out_raw);
        assert_eq!(vals[0], expected);

        // 2. pgstac_ops::warp_io::warp_nearest_f64 preserves full f64 scale/offset precision
        //    both without post_nodata and with post_nodata.
        #[cfg(all(feature = "mosaic", feature = "native-io"))]
        {
            let p_no_nd = crate::pgstac_ops::warp_io::WarpNearestParams {
                cog: &cog,
                crs: &CrsModel::Geographic,
                bounds: [0.0, 0.0, 4.0, 4.0],
                mercator: false,
                size: (4, 4),
                native: (4, 4),
                path: crate::pgstac_ops::WarpPath::Direct,
                unscale: true,
                pool: false,
                only: &[1],
                every_pixel: true,
                nodata: None,
            };
            let planes1 = crate::pgstac_ops::warp_io::warp_nearest_f64(&ctx, &p_no_nd)
                .await
                .unwrap();
            assert_eq!(planes1[0][0], expected);

            let p_with_nd = crate::pgstac_ops::warp_io::WarpNearestParams {
                nodata: Some(-9999.0),
                ..p_no_nd
            };
            let planes2 = crate::pgstac_ops::warp_io::warp_nearest_f64(&ctx, &p_with_nd)
                .await
                .unwrap();
            assert_eq!(planes2[0][0], expected);
        }
    }

    fn decode_i64_le(bytes: &[u8]) -> Vec<i64> {
        assert_eq!(bytes.len() % 8, 0);
        bytes
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn decode_u64_le(bytes: &[u8]) -> Vec<u64> {
        assert_eq!(bytes.len() % 8, 0);
        bytes
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn decode_i32_le(bytes: &[u8]) -> Vec<i32> {
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn decode_u32_le(bytes: &[u8]) -> Vec<u32> {
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[tokio::test]
    async fn int64_and_uint64_nodata_gt_2_pow_53_return_mask_and_boundary_conversions() {
        let store = MemoryByteStore::new();
        // 2^53 + 1 cannot be distinguished from 2^53 in f64.
        let nd_i64: i64 = (1_i64 << 53) + 1;
        let neighbor_i64: i64 = 1_i64 << 53;
        let i64_vals = [nd_i64, neighbor_i64, (1_i64 << 53) + 2, i64::MIN];
        let i64_raw: Vec<u8> = i64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let nd_i64_str = nd_i64.to_string();
        store.insert(
            "mem://i64_gt53.tif",
            make_tif(
                2,
                2,
                1,
                GeoTiffSample::I64,
                GeoTiffLayout::Chunky,
                &[],
                Some(&nd_i64_str),
                [0.0, 0.0, 2.0, 2.0],
                &i64_raw,
            ),
        );

        let nd_u64: u64 = (1_u64 << 53) + 1;
        let neighbor_u64: u64 = 1_u64 << 53;
        let u64_vals = [nd_u64, neighbor_u64, (1_u64 << 53) + 2, u64::MAX];
        let u64_raw: Vec<u8> = u64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let nd_u64_str = nd_u64.to_string();
        store.insert(
            "mem://u64_gt53.tif",
            make_tif(
                2,
                2,
                1,
                GeoTiffSample::U64,
                GeoTiffLayout::Chunky,
                &[],
                Some(&nd_u64_str),
                [0.0, 0.0, 2.0, 2.0],
                &u64_raw,
            ),
        );

        let ctx = TilerContext::new(store, 1024 * 1024);
        let ortho = OrthoOptions::default();
        let cog_i64 = ctx.open_cog("mem://i64_gt53.tif").await.unwrap();
        let cog_u64 = ctx.open_cog("mem://u64_gt53.tif").await.unwrap();
        assert_eq!(cog_i64.index.nodata_i64, Some(nd_i64));
        assert_eq!(cog_u64.index.nodata_u64, Some(nd_u64));

        let base_i64 = ExactF64RenderRequest {
            bbox: [0.0, 0.0, 2.0, 2.0],
            dst_crs: &CrsModel::Geographic,
            native_preview: false,
            width: 2,
            height: 2,
            poly_mask: None,
            bands_1based: &[1],
            resample: ResampleMode::Nearest,
            nodata_override: None,
            unscale: false,
            out_kind: SampleType::Int64,
            return_mask: true,
            as_raw_f64: false,
            allow_empty: false,
            ortho: &ortho,
        };

        // 1. Int64 with return_mask=true: pixel 0 (== 2^53+1) is masked; neighbor 2^53 is valid.
        let npy = render_exact_f64_array_with_ortho(&ctx, &cog_i64, &base_i64)
            .await
            .unwrap();
        let (hdr, pay) = parse_npy(&npy);
        assert!(hdr.contains("<i8") && hdr.contains("(2, 2, 2)"), "hdr={hdr}");
        let vals = decode_i64_le(pay);
        assert_eq!(&vals[0..4], &[0, neighbor_i64, (1_i64 << 53) + 2, i64::MIN]);
        assert_eq!(&vals[4..8], &[i64::MIN, i64::MAX, i64::MAX, i64::MAX]);

        // 2. Int64 with return_mask=false preserves exact >2^53 nodata sentinel in absent pixels.
        let npy_nomask = render_exact_f64_array_with_ortho(
            &ctx,
            &cog_i64,
            &ExactF64RenderRequest {
                return_mask: false,
                ..base_i64
            },
        )
        .await
        .unwrap();
        let (hdr, pay) = parse_npy(&npy_nomask);
        assert!(hdr.contains("(1, 2, 2)"), "hdr={hdr}");
        assert_eq!(decode_i64_le(pay), i64_vals);

        // 3. Uint64 with return_mask=true: pixel 0 (== 2^53+1) is masked; neighbor 2^53 and u64::MAX are valid.
        let base_u64 = ExactF64RenderRequest {
            out_kind: SampleType::Uint64,
            ..base_i64
        };
        let npy_u = render_exact_f64_array_with_ortho(&ctx, &cog_u64, &base_u64)
            .await
            .unwrap();
        let (hdr_u, pay_u) = parse_npy(&npy_u);
        assert!(hdr_u.contains("<u8") && hdr_u.contains("(2, 2, 2)"), "hdr={hdr_u}");
        let vals_u = decode_u64_le(pay_u);
        assert_eq!(&vals_u[0..4], &[0, neighbor_u64, (1_u64 << 53) + 2, u64::MAX]);
        assert_eq!(&vals_u[4..8], &[u64::MIN, u64::MAX, u64::MAX, u64::MAX]);

        // 4. Fallback to nodata_f64 via exact_i64_from_f64 / exact_u64_from_f64 when nodata_i64/u64 is None,
        //    plus boundary rejections (2^63 for i64, 2^64 for u64, fractional, NaN, ±Inf).
        let mut i64_f64_only_idx = (*cog_i64.index).clone();
        i64_f64_only_idx.nodata_i64 = None;
        i64_f64_only_idx.nodata_f64 = Some(i64::MIN as f64); // exact representable lower bound
        let cog_i64_f64_only = OpenedCog::from_index(601, cog_i64.uri.clone(), i64_f64_only_idx);
        let npy_min = render_exact_f64_array_with_ortho(
            &ctx,
            &cog_i64_f64_only,
            &ExactF64RenderRequest {
                bbox: [50.0, 50.0, 52.0, 52.0],
                allow_empty: true,
                return_mask: false,
                ..base_i64
            },
        )
        .await
        .unwrap();
        assert_eq!(decode_i64_le(parse_npy(&npy_min).1), vec![i64::MIN; 4]);

        for bad_i64_nd in [
            i64::MAX as f64, // rounds to 2^63, out of i64 range
            42.5,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let npy_bad = render_exact_f64_array_with_ortho(
                &ctx,
                &cog_i64,
                &ExactF64RenderRequest {
                    bbox: [50.0, 50.0, 52.0, 52.0],
                    allow_empty: true,
                    return_mask: false,
                    nodata_override: Some(bad_i64_nd),
                    ..base_i64
                },
            )
            .await
            .unwrap();
            assert_eq!(
                decode_i64_le(parse_npy(&npy_bad).1),
                vec![0; 4],
                "expected 0 fill for unrepresentable i64 nodata {bad_i64_nd}"
            );
        }

        let mut u64_f64_only_idx = (*cog_u64.index).clone();
        u64_f64_only_idx.nodata_u64 = None;
        u64_f64_only_idx.nodata_f64 = Some(neighbor_u64 as f64);
        let cog_u64_f64_only = OpenedCog::from_index(602, cog_u64.uri.clone(), u64_f64_only_idx);
        let npy_u_fb = render_exact_f64_array_with_ortho(
            &ctx,
            &cog_u64_f64_only,
            &ExactF64RenderRequest {
                bbox: [50.0, 50.0, 52.0, 52.0],
                allow_empty: true,
                return_mask: false,
                ..base_u64
            },
        )
        .await
        .unwrap();
        assert_eq!(decode_u64_le(parse_npy(&npy_u_fb).1), vec![neighbor_u64; 4]);

        for bad_u64_nd in [
            u64::MAX as f64, // rounds to 2^64, out of u64 range
            -0.5,
            1.5,
            f64::NAN,
            f64::INFINITY,
        ] {
            let npy_bad = render_exact_f64_array_with_ortho(
                &ctx,
                &cog_u64,
                &ExactF64RenderRequest {
                    bbox: [50.0, 50.0, 52.0, 52.0],
                    allow_empty: true,
                    return_mask: false,
                    nodata_override: Some(bad_u64_nd),
                    ..base_u64
                },
            )
            .await
            .unwrap();
            assert_eq!(
                decode_u64_le(parse_npy(&npy_bad).1),
                vec![0; 4],
                "expected 0 fill for unrepresentable u64 nodata {bad_u64_nd}"
            );
        }
    }

    #[tokio::test]
    async fn int64_and_uint64_allow_empty_polygon_mask_native_preview_and_f64_fallthrough() {
        let store = MemoryByteStore::new();
        let i64_vals = [(1_i64 << 54) + 3, (1_i64 << 54) + 7, 10, 20];
        let i64_raw: Vec<u8> = i64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        store.insert(
            "mem://i64_misc.tif",
            make_tif(
                2,
                2,
                1,
                GeoTiffSample::I64,
                GeoTiffLayout::Chunky,
                &[],
                Some("-77"),
                [0.0, 0.0, 2.0, 2.0],
                &i64_raw,
            ),
        );

        let u64_vals = [(1_u64 << 55) + 9, 100, 200, 300];
        let u64_raw: Vec<u8> = u64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        store.insert(
            "mem://u64_misc.tif",
            make_tif(
                2,
                2,
                1,
                GeoTiffSample::U64,
                GeoTiffLayout::Chunky,
                &[],
                Some("88"),
                [0.0, 0.0, 2.0, 2.0],
                &u64_raw,
            ),
        );

        let ctx = TilerContext::new(store, 1024 * 1024);
        let ortho = OrthoOptions::default();
        let cog_i64 = ctx.open_cog("mem://i64_misc.tif").await.unwrap();
        let cog_u64 = ctx.open_cog("mem://u64_misc.tif").await.unwrap();

        let base_i64 = ExactF64RenderRequest {
            bbox: [0.0, 0.0, 2.0, 2.0],
            dst_crs: &CrsModel::Geographic,
            native_preview: false,
            width: 2,
            height: 2,
            poly_mask: None,
            bands_1based: &[1],
            resample: ResampleMode::Nearest,
            nodata_override: None,
            unscale: false,
            out_kind: SampleType::Int64,
            return_mask: false,
            as_raw_f64: false,
            allow_empty: false,
            ortho: &ortho,
        };

        // 1. allow_empty on exact Int64 fast path (return_mask=false fills -77; return_mask=true fills 0 + mask i64::MIN).
        let empty_nomask = render_exact_f64_array_with_ortho(
            &ctx,
            &cog_i64,
            &ExactF64RenderRequest {
                bbox: [20.0, 20.0, 22.0, 22.0],
                allow_empty: true,
                return_mask: false,
                ..base_i64
            },
        )
        .await
        .unwrap();
        assert_eq!(decode_i64_le(parse_npy(&empty_nomask).1), vec![-77; 4]);

        let empty_mask = render_exact_f64_array_with_ortho(
            &ctx,
            &cog_i64,
            &ExactF64RenderRequest {
                bbox: [20.0, 20.0, 22.0, 22.0],
                allow_empty: true,
                return_mask: true,
                ..base_i64
            },
        )
        .await
        .unwrap();
        let em_vals = decode_i64_le(parse_npy(&empty_mask).1);
        assert_eq!(&em_vals[0..4], &[0; 4]);
        assert_eq!(&em_vals[4..8], &[i64::MIN; 4]);

        // 2. PolygonMask on exact Int64 fast path: left column [0..1, 0..2] kept, right column masked.
        let gj = serde_json::json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [0.9, 0.0], [0.9, 2.0], [0.0, 2.0], [0.0, 0.0]]]
        });
        let (pm, _) = PolygonMask::from_geojson(&gj).unwrap();
        let masked_i64 = render_exact_f64_array_with_ortho(
            &ctx,
            &cog_i64,
            &ExactF64RenderRequest {
                poly_mask: Some(&pm),
                return_mask: true,
                ..base_i64
            },
        )
        .await
        .unwrap();
        let pm_vals = decode_i64_le(parse_npy(&masked_i64).1);
        assert_eq!(pm_vals[0], i64_vals[0]);
        assert_eq!(pm_vals[1], 0);
        assert_eq!(pm_vals[2], i64_vals[2]);
        assert_eq!(pm_vals[3], 0);
        assert_eq!(&pm_vals[4..8], &[i64::MAX, i64::MIN, i64::MAX, i64::MIN]);

        // 3. native_preview on exact Uint64 fast path preserves >2^53 values.
        let native_u64 = render_exact_f64_array_with_ortho(
            &ctx,
            &cog_u64,
            &ExactF64RenderRequest {
                native_preview: true,
                out_kind: SampleType::Uint64,
                ..base_i64
            },
        )
        .await
        .unwrap();
        assert_eq!(decode_u64_le(parse_npy(&native_u64).1), u64_vals);

        // 4. Fallthrough to f64 path when as_raw_f64=true, unscale=true, resample!=Nearest, or out_kind!=ifd.sample_type.
        let raw_i64 = decode_raw_f64(
            &render_exact_f64_array_with_ortho(
                &ctx,
                &cog_i64,
                &ExactF64RenderRequest {
                    as_raw_f64: true,
                    ..base_i64
                },
            )
            .await
            .unwrap(),
        );
        assert_eq!(raw_i64[2], 10.0);
        assert_eq!(raw_i64[3], 20.0);

        let avg_u64 = render_exact_f64_array_with_ortho(
            &ctx,
            &cog_u64,
            &ExactF64RenderRequest {
                width: 1,
                height: 1,
                resample: ResampleMode::Average,
                out_kind: SampleType::Float64,
                as_raw_f64: true,
                ..base_i64
            },
        )
        .await
        .unwrap();
        let avg_v = decode_raw_f64(&avg_u64)[0];
        let expected_avg = (u64_vals[0] as f64 + 100.0 + 200.0 + 300.0) / 4.0;
        assert!((avg_v - expected_avg).abs() <= 1.0, "avg_v={avg_v}");

        let npy_f64_from_i64 = render_exact_f64_array_with_ortho(
            &ctx,
            &cog_i64,
            &ExactF64RenderRequest {
                out_kind: SampleType::Float64,
                ..base_i64
            },
        )
        .await
        .unwrap();
        let (hdr, pay) = parse_npy(&npy_f64_from_i64);
        assert!(hdr.contains("<f8"), "hdr={hdr}");
        let f64_out = decode_raw_f64(pay);
        assert_eq!(f64_out[2], 10.0);
        assert_eq!(f64_out[3], 20.0);
    }

    #[tokio::test]
    async fn planar_f64_path_multiband_unscale_reordered_bands_and_resampling() {
        let store = MemoryByteStore::new();
        // 4x4, 2-band Planar Float64 with file nodata = -9999.
        let mut b1: Vec<f64> = (1..=16).map(|v| v as f64).collect();
        let mut b2: Vec<f64> = (101..=116).map(|v| v as f64).collect();
        b1[0] = -9999.0;
        b2[0] = -9999.0;
        let mut raw = Vec::with_capacity(32 * 8);
        for v in b1.iter().chain(b2.iter()) {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        store.insert(
            "mem://planar_f64.tif",
            make_tif(
                4,
                4,
                2,
                GeoTiffSample::F64,
                GeoTiffLayout::Planar,
                &[0],
                Some("-9999"),
                [0.0, 0.0, 4.0, 4.0],
                &raw,
            ),
        );

        let ctx = TilerContext::new(store, 1024 * 1024);
        let cog = ctx.open_cog("mem://planar_f64.tif").await.unwrap();
        let mut idx = (*cog.index).clone();
        idx.scales = vec![2.0, 0.5];
        idx.offsets = vec![10.0, -3.0];
        idx.scales_f64 = vec![2.0, 0.5];
        idx.offsets_f64 = vec![10.0, -3.0];
        let scaled_cog = OpenedCog::from_index(603, cog.uri.clone(), idx);
        let ortho = OrthoOptions::default();

        // 1. Reordered bands [2, 1] with per-band f64 unscale in Planar layout.
        let req = ExactF64RenderRequest {
            bbox: [0.0, 0.0, 4.0, 4.0],
            dst_crs: &CrsModel::Geographic,
            native_preview: false,
            width: 4,
            height: 4,
            poly_mask: None,
            bands_1based: &[2, 1],
            resample: ResampleMode::Nearest,
            nodata_override: None,
            unscale: true,
            out_kind: SampleType::Float64,
            return_mask: false,
            as_raw_f64: true,
            allow_empty: false,
            ortho: &ortho,
        };
        let vals = decode_raw_f64(
            &render_exact_f64_array_with_ortho(&ctx, &scaled_cog, &req)
                .await
                .unwrap(),
        );
        assert_eq!(vals.len(), 32);
        // Plane 0 is band 2: pixel 0 is NaN, pixel 1 is 102 * 0.5 - 3.0 = 48.0.
        assert!(vals[0].is_nan());
        assert_eq!(vals[1], 102.0 * 0.5 - 3.0);
        // Plane 1 is band 1: pixel 0 is NaN, pixel 1 is 2 * 2.0 + 10.0 = 14.0.
        assert!(vals[16].is_nan());
        assert_eq!(vals[17], 2.0 * 2.0 + 10.0);

        // 2. Unscaled .npy with return_mask=false must NOT write raw nodata (-9999) into absent float pixels.
        let npy_unscaled = render_exact_f64_array_with_ortho(
            &ctx,
            &scaled_cog,
            &ExactF64RenderRequest {
                as_raw_f64: false,
                ..req
            },
        )
        .await
        .unwrap();
        let (hdr, pay) = parse_npy(&npy_unscaled);
        assert!(hdr.contains("<f8") && hdr.contains("(2, 4, 4)"), "hdr={hdr}");
        let npy_vals = decode_raw_f64(pay);
        assert!(npy_vals[0].is_nan());
        assert!(npy_vals[16].is_nan());
        assert_eq!(npy_vals[1], 102.0 * 0.5 - 3.0);
        assert_eq!(npy_vals[17], 2.0 * 2.0 + 10.0);

        // 3. Planar widened Bilinear and footprint Average downsampling (4x4 -> 1x1).
        for mode in [ResampleMode::Bilinear, ResampleMode::Average] {
            let ds = decode_raw_f64(
                &render_exact_f64_array_with_ortho(
                    &ctx,
                    &scaled_cog,
                    &ExactF64RenderRequest {
                        width: 1,
                        height: 1,
                        bands_1based: &[1, 2],
                        resample: mode,
                        unscale: false,
                        ..req
                    },
                )
                .await
                .unwrap(),
            );
            assert_eq!(ds.len(), 2);
            match mode {
                ResampleMode::Average => {
                    // Mean of 2..=16 is 9.0; mean of 102..=116 is 109.0.
                    assert!((ds[0] - 9.0).abs() < 1e-9, "got {}", ds[0]);
                    assert!((ds[1] - 109.0).abs() < 1e-9, "got {}", ds[1]);
                }
                ResampleMode::Bilinear => {
                    // Widened bilinear at (u=1.5, v=1.5), scale=4: 1D weights [0.625, 0.875, 0.875, 0.625]
                    // (total weight 9.0, weighted sum 76.5); removing nodata pixel (0,0) with weight
                    // 0.625^2 = 0.390625 and value 1.0 leaves (76.5 - 0.390625) / (9.0 - 0.390625) = 4871/551.
                    let expected_b1 = 4871.0 / 551.0;
                    let expected_b2 = 100.0 + expected_b1;
                    assert!((ds[0] - expected_b1).abs() < 1e-9, "got {}", ds[0]);
                    assert!((ds[1] - expected_b2).abs() < 1e-9, "got {}", ds[1]);
                }
                _ => unreachable!(),
            }
        }
    }

    #[tokio::test]
    async fn f64_resampling_kernels_and_int32_uint32_npy_rounding_and_masks() {
        let store = MemoryByteStore::new();
        // 4x4 Float64 ramp 1..=16.
        let vals: Vec<f64> = (1..=16).map(|v| v as f64).collect();
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        store.insert(
            "mem://kernels.tif",
            make_tif(
                4,
                4,
                1,
                GeoTiffSample::F64,
                GeoTiffLayout::Chunky,
                &[],
                None,
                [0.0, 0.0, 4.0, 4.0],
                &raw,
            ),
        );

        // 2x2 Int32 with >24-bit values that f32 cannot represent exactly.
        let i32_vals = [-9999_i32, 1_000_000_001_i32, 1_000_000_002_i32, 1_000_000_004_i32];
        let i32_raw: Vec<u8> = i32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        store.insert(
            "mem://i32_exact.tif",
            make_tif(
                2,
                2,
                1,
                GeoTiffSample::I32,
                GeoTiffLayout::Chunky,
                &[],
                Some("-9999"),
                [0.0, 0.0, 2.0, 2.0],
                &i32_raw,
            ),
        );

        // 2x2 Uint32 with >24-bit values.
        let u32_vals = [0_u32, 3_000_000_001_u32, 3_000_000_002_u32, 3_000_000_003_u32];
        let u32_raw: Vec<u8> = u32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        store.insert(
            "mem://u32_exact.tif",
            make_tif(
                2,
                2,
                1,
                GeoTiffSample::U32,
                GeoTiffLayout::Chunky,
                &[],
                Some("0"),
                [0.0, 0.0, 2.0, 2.0],
                &u32_raw,
            ),
        );

        let ctx = TilerContext::new(store, 1024 * 1024);
        let ortho = OrthoOptions::default();
        let cog_f64 = ctx.open_cog("mem://kernels.tif").await.unwrap();
        let cog_i32 = ctx.open_cog("mem://i32_exact.tif").await.unwrap();
        let cog_u32 = ctx.open_cog("mem://u32_exact.tif").await.unwrap();

        let base = ExactF64RenderRequest {
            bbox: [0.0, 0.0, 4.0, 4.0],
            dst_crs: &CrsModel::Geographic,
            native_preview: false,
            width: 1,
            height: 1,
            poly_mask: None,
            bands_1based: &[1],
            resample: ResampleMode::Min,
            nodata_override: None,
            unscale: false,
            out_kind: SampleType::Float64,
            return_mask: false,
            as_raw_f64: true,
            allow_empty: false,
            ortho: &ortho,
        };

        // 1. Footprint modes on 4x4 -> 1x1.
        let rms_expected = ((1..=16).map(|v| (v * v) as f64).sum::<f64>() / 16.0).sqrt();
        for (mode, expected) in [
            (ResampleMode::Min, 1.0),
            (ResampleMode::Max, 16.0),
            (ResampleMode::Sum, 136.0),
            (ResampleMode::Med, 8.5),
            (ResampleMode::Rms, rms_expected),
        ] {
            let got = decode_raw_f64(
                &render_exact_f64_array_with_ortho(
                    &ctx,
                    &cog_f64,
                    &ExactF64RenderRequest {
                        resample: mode,
                        ..base
                    },
                )
                .await
                .unwrap(),
            )[0];
            assert!(
                (got - expected).abs() < 1e-6,
                "mode={mode:?}: expected {expected}, got {got}"
            );
        }
        for mode in [ResampleMode::Q1, ResampleMode::Q3, ResampleMode::Mode] {
            let got = decode_raw_f64(
                &render_exact_f64_array_with_ortho(
                    &ctx,
                    &cog_f64,
                    &ExactF64RenderRequest {
                        resample: mode,
                        ..base
                    },
                )
                .await
                .unwrap(),
            )[0];
            assert!((1.0..=16.0).contains(&got), "mode={mode:?}: got {got}");
        }

        // 2. Non-widened upsampling (4x4 -> 8x8) exercises pad=1 (Bilinear), pad=2 (Cubic/CubicSpline/Gauss), pad=3 (Lanczos).
        for mode in [
            ResampleMode::Bilinear,
            ResampleMode::Cubic,
            ResampleMode::CubicSpline,
            ResampleMode::Gauss,
            ResampleMode::Lanczos,
        ] {
            let up = decode_raw_f64(
                &render_exact_f64_array_with_ortho(
                    &ctx,
                    &cog_f64,
                    &ExactF64RenderRequest {
                        width: 8,
                        height: 8,
                        resample: mode,
                        ..base
                    },
                )
                .await
                .unwrap(),
            );
            assert_eq!(up.len(), 64);
            assert!(up.iter().all(|v| v.is_finite()), "mode={mode:?}");
        }

        // 3. Int32 & Uint32 exact precision + mask plane + resampled rounding + nodata_f64=None fallback.
        let i32_req = ExactF64RenderRequest {
            bbox: [0.0, 0.0, 2.0, 2.0],
            width: 2,
            height: 2,
            resample: ResampleMode::Nearest,
            out_kind: SampleType::Int32,
            return_mask: true,
            as_raw_f64: false,
            ..base
        };
        let i32_npy = render_exact_f64_array_with_ortho(&ctx, &cog_i32, &i32_req)
            .await
            .unwrap();
        let (hdr, pay) = parse_npy(&i32_npy);
        assert!(hdr.contains("<i4") && hdr.contains("(2, 2, 2)"), "hdr={hdr}");
        let got_i32 = decode_i32_le(pay);
        assert_eq!(
            &got_i32[0..4],
            &[0, 1_000_000_001, 1_000_000_002, 1_000_000_004]
        );
        assert_eq!(&got_i32[4..8], &[i32::MIN, i32::MAX, i32::MAX, i32::MAX]);

        // Average of valid Int32 pixels (1_000_000_001, 1_000_000_002, 1_000_000_004) = 1_000_000_002.333... -> rounds to 1_000_000_002.
        // Using 1x1 Average on ramp (mean=8.5) into Int32 rounds to 9 (not truncated to 8).
        let i32_rounded = render_exact_f64_array_with_ortho(
            &ctx,
            &cog_f64,
            &ExactF64RenderRequest {
                width: 1,
                height: 1,
                resample: ResampleMode::Average,
                out_kind: SampleType::Int32,
                return_mask: false,
                as_raw_f64: false,
                ..base
            },
        )
        .await
        .unwrap();
        assert_eq!(decode_i32_le(parse_npy(&i32_rounded).1), vec![9]);

        // Fallback to cog.index.nodata (f32) when nodata_f64 is None.
        let mut i32_legacy_nd_idx = (*cog_i32.index).clone();
        i32_legacy_nd_idx.nodata_f64 = None;
        i32_legacy_nd_idx.nodata = Some(-9999.0_f32);
        let cog_i32_legacy = OpenedCog::from_index(604, cog_i32.uri.clone(), i32_legacy_nd_idx);
        let i32_empty = render_exact_f64_array_with_ortho(
            &ctx,
            &cog_i32_legacy,
            &ExactF64RenderRequest {
                bbox: [30.0, 30.0, 32.0, 32.0],
                allow_empty: true,
                return_mask: false,
                ..i32_req
            },
        )
        .await
        .unwrap();
        assert_eq!(decode_i32_le(parse_npy(&i32_empty).1), vec![-9999; 4]);

        // Uint32 preserves values > 2^31 and > 2^24 without f32 corruption.
        let u32_npy = render_exact_f64_array_with_ortho(
            &ctx,
            &cog_u32,
            &ExactF64RenderRequest {
                out_kind: SampleType::Uint32,
                return_mask: false,
                ..i32_req
            },
        )
        .await
        .unwrap();
        let (hdr_u32, pay_u32) = parse_npy(&u32_npy);
        assert!(hdr_u32.contains("<u4"), "hdr={hdr_u32}");
        assert_eq!(decode_u32_le(pay_u32), u32_vals);
    }

    #[tokio::test]
    async fn alpha_mask_propagation_web_mercator_multitile_and_edge_errors() {
        let store = MemoryByteStore::new();

        // 1. 4x4 2-band Float64 + unassociated alpha (extra_samples=[2]): pixel 0 has alpha=0.
        let mut alpha_raw = Vec::with_capacity(16 * 2 * 8);
        for i in 0..16 {
            let val = 77.25_f64 + i as f64;
            let alpha = if i == 0 { 0.0_f64 } else { 1.0_f64 };
            alpha_raw.extend_from_slice(&val.to_le_bytes());
            alpha_raw.extend_from_slice(&alpha.to_le_bytes());
        }
        store.insert(
            "mem://f64_alpha.tif",
            make_tif(
                4,
                4,
                2,
                GeoTiffSample::F64,
                GeoTiffLayout::Chunky,
                &[2],
                None,
                [0.0, 0.0, 4.0, 4.0],
                &alpha_raw,
            ),
        );

        // 2. Multi-tile 32x32 Float64 & Int64 COGs (tile_size=16 -> 2x2 tiles).
        let mut mt_f64 = Vec::with_capacity(32 * 32 * 8);
        let mut mt_i64 = Vec::with_capacity(32 * 32 * 8);
        for r in 0..32_u32 {
            for c in 0..32_u32 {
                let v = (r * 100 + c) as f64 + 0.125;
                mt_f64.extend_from_slice(&v.to_le_bytes());
                let vi = (1_i64 << 54) + (r as i64) * 100 + (c as i64);
                mt_i64.extend_from_slice(&vi.to_le_bytes());
            }
        }
        store.insert(
            "mem://mt_f64.tif",
            make_tif(
                32,
                32,
                1,
                GeoTiffSample::F64,
                GeoTiffLayout::Chunky,
                &[],
                None,
                [0.0, 0.0, 32.0, 32.0],
                &mt_f64,
            ),
        );
        store.insert(
            "mem://mt_i64.tif",
            make_tif(
                32,
                32,
                1,
                GeoTiffSample::I64,
                GeoTiffLayout::Chunky,
                &[],
                None,
                [0.0, 0.0, 32.0, 32.0],
                &mt_i64,
            ),
        );

        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let ortho = OrthoOptions::default();
        let cog_alpha = ctx.open_cog("mem://f64_alpha.tif").await.unwrap();
        let cog_mt_f64 = ctx.open_cog("mem://mt_f64.tif").await.unwrap();
        let cog_mt_i64 = ctx.open_cog("mem://mt_i64.tif").await.unwrap();

        let base = ExactF64RenderRequest {
            bbox: [0.0, 0.0, 4.0, 4.0],
            dst_crs: &CrsModel::Geographic,
            native_preview: false,
            width: 4,
            height: 4,
            poly_mask: None,
            bands_1based: &[1],
            resample: ResampleMode::Nearest,
            nodata_override: None,
            unscale: false,
            out_kind: SampleType::Float64,
            return_mask: true,
            as_raw_f64: true,
            allow_empty: false,
            ortho: &ortho,
        };

        // Alpha propagation: return_mask=true masks pixel 0 to NaN; return_mask=false keeps 77.25.
        let masked = decode_raw_f64(
            &render_exact_f64_array_with_ortho(&ctx, &cog_alpha, &base)
                .await
                .unwrap(),
        );
        assert!(masked[0].is_nan());
        assert_eq!(masked[1], 78.25);

        let unmasked = decode_raw_f64(
            &render_exact_f64_array_with_ortho(
                &ctx,
                &cog_alpha,
                &ExactF64RenderRequest {
                    return_mask: false,
                    ..base
                },
            )
            .await
            .unwrap(),
        );
        assert_eq!(unmasked[0], 77.25);
        assert_eq!(unmasked[1], 78.25);

        // WebMercator reprojection over [0.5..3.5 deg, 0.5..3.5 deg] in EPSG:3857 meters.
        let wm = CrsModel::from_epsg(3857).unwrap();
        let (x0, y0) = crate::geo::dst_to_src_crs(&CrsModel::Geographic, &wm, LonDomain::NONE, 0.5, 0.5);
        let (x1, y1) = crate::geo::dst_to_src_crs(&CrsModel::Geographic, &wm, LonDomain::NONE, 3.5, 3.5);
        let wm_vals = decode_raw_f64(
            &render_exact_f64_array_with_ortho(
                &ctx,
                &cog_mt_f64,
                &ExactF64RenderRequest {
                    bbox: [x0, y0, x1, y1],
                    dst_crs: &wm,
                    width: 4,
                    height: 4,
                    ..base
                },
            )
            .await
            .unwrap(),
        );
        assert_eq!(wm_vals.len(), 16);
        assert!(wm_vals.iter().all(|v| v.is_finite()));

        // Multi-tile sampling across all 4 tiles (2x2 tiles of 16x16) for both Float64 and exact Int64.
        let mt_f64_out = decode_raw_f64(
            &render_exact_f64_array_with_ortho(
                &ctx,
                &cog_mt_f64,
                &ExactF64RenderRequest {
                    bbox: [0.0, 0.0, 32.0, 32.0],
                    width: 32,
                    height: 32,
                    ..base
                },
            )
            .await
            .unwrap(),
        );
        assert_eq!(mt_f64_out[0], 0.125); // tile (0,0)
        assert_eq!(mt_f64_out[20], 20.125); // tile (1,0)
        assert_eq!(mt_f64_out[20 * 32 + 5], 2005.125); // tile (0,1)
        assert_eq!(mt_f64_out[31 * 32 + 31], 3131.125); // tile (1,1)

        let mt_i64_npy = render_exact_f64_array_with_ortho(
            &ctx,
            &cog_mt_i64,
            &ExactF64RenderRequest {
                bbox: [0.0, 0.0, 32.0, 32.0],
                width: 32,
                height: 32,
                out_kind: SampleType::Int64,
                return_mask: false,
                as_raw_f64: false,
                ..base
            },
        )
        .await
        .unwrap();
        let mt_i64_out = decode_i64_le(parse_npy(&mt_i64_npy).1);
        assert_eq!(mt_i64_out[0], 1_i64 << 54);
        assert_eq!(mt_i64_out[20], (1_i64 << 54) + 20);
        assert_eq!(mt_i64_out[20 * 32 + 5], (1_i64 << 54) + 2005);
        assert_eq!(mt_i64_out[31 * 32 + 31], (1_i64 << 54) + 3131);

        // Edge & error cases: invalid bboxes -> BadRequest; width=0/height=0 clamps to 1x1; non-georeferenced with native_preview=false -> error.
        for (bad_bbox, crs) in [
            ([2.0, 0.0, 2.0, 4.0], &CrsModel::Geographic),
            ([0.0, 4.0, 4.0, 0.0], &CrsModel::Geographic),
            ([f64::NAN, 0.0, 4.0, 4.0], &CrsModel::Geographic),
            ([x1, y0, x0, y1], &wm),
        ] {
            assert!(
                matches!(
                    render_exact_f64_array_with_ortho(
                        &ctx,
                        &cog_mt_f64,
                        &ExactF64RenderRequest {
                            bbox: bad_bbox,
                            dst_crs: crs,
                            ..base
                        },
                    )
                    .await,
                    Err(TilerError::BadRequest(_))
                ),
                "expected BadRequest for bbox={bad_bbox:?}"
            );
        }

        let zero_dim = decode_raw_f64(
            &render_exact_f64_array_with_ortho(
                &ctx,
                &cog_mt_f64,
                &ExactF64RenderRequest {
                    width: 0,
                    height: 0,
                    ..base
                },
            )
            .await
            .unwrap(),
        );
        assert_eq!(zero_dim.len(), 1);
        assert!(zero_dim[0].is_finite());

        let mut ungeo_idx = (*cog_mt_f64.index).clone();
        ungeo_idx.is_georeferenced = false;
        let ungeo_cog = OpenedCog::from_index(605, cog_mt_f64.uri.clone(), ungeo_idx);
        assert!(matches!(
            render_exact_f64_array_with_ortho(&ctx, &ungeo_cog, &base).await,
            Err(TilerError::BadRequest(_))
        ));
    }
}
