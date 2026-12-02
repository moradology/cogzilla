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

pub(crate) async fn fetch_blocks_for_mask_mode<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cog: &cogzilla_io::OpenedCog,
    ifd_idx: usize,
    indices: &[Option<u32>],
    return_mask: bool,
) -> Result<Vec<Option<Arc<cogzilla_codec::DecodedTile>>>, cogzilla_io::IoError> {
    if !return_mask && cogzilla_io::ifd_has_alpha_or_mask(&cog.index.ifds[ifd_idx]) {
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
                cogzilla_kernel::encode_npy_exact_i64(&out_i64, n_bands, h, w, return_mask)
            }
            cogzilla_raster::SampleType::Uint64 => {
                cogzilla_kernel::encode_npy_exact_u64(&out_u64, n_bands, h, w, return_mask)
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
            (
                (min_u.floor() as i32).saturating_sub(1).clamp(0, max_c) as u32,
                (max_u.ceil() as i32).saturating_add(1).clamp(0, max_c) as u32,
                (min_v.floor() as i32).saturating_sub(1).clamp(0, max_r) as u32,
                (max_v.ceil() as i32).saturating_add(1).clamp(0, max_r) as u32,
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
                        let sc = cog.index.scales.get(b0).copied().unwrap_or(1.0);
                        let off = cog.index.offsets.get(b0).copied().unwrap_or(0.0);
                        src = src.with_scale_offset(sc, off);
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
                        let sc = cog.index.scales.get(b0).copied().unwrap_or(1.0);
                        let off = cog.index.offsets.get(b0).copied().unwrap_or(0.0);
                        src = src.with_scale_offset(sc, off);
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
        cogzilla_kernel::encode_npy_typed_f64(
            &out_f64, n_bands, h, w, out_kind, None, return_mask,
        )
    };
    Ok(bytes)
}
