//! Exact f64 array extraction over bounding boxes with optional orthorectification.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;
use cogzilla_proj::ElevationSampler;
use cogzilla_tiff::PlanarConfig;
use cogzilla_zonal::PolygonMask;

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError as EngineError;

pub(super) async fn fetch_blocks_for_mask_mode<S: CogBlockStore>(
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

/// Full-precision `f64` data-array renderer for wide TIFF sample types (`Uint32`, `Int32`,
/// `Uint64`, `Int64`, `Float64`) on unstyled `.npy` and `.tif` routes (`/cog/preview`,
/// `/cog/bbox`, `/cog/feature`, `/cog/tiles`), bypassing `f32` quantization while leaving the
/// hot 8-bit/f32 render path untouched.
#[allow(clippy::too_many_arguments)]
pub async fn render_exact_f64_array<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
    native_preview: bool,
    width: u32,
    height: u32,
    poly_mask: Option<&PolygonMask>,
    bands_1based: &[u16],
    resample: ResampleMode,
    nodata_override: Option<f32>,
    unscale: bool,
    out_kind: cogzilla_raster::SampleType,
    return_mask: bool,
    as_raw_f64: bool,
    allow_empty: bool,
) -> Result<Bytes, EngineError> {
    render_exact_f64_array_with_ortho(
        engine,
        cog,
        bbox,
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
        &crate::ortho::OrthoOptions::default(),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn render_exact_f64_array_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    mut bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
    native_preview: bool,
    width: u32,
    height: u32,
    poly_mask: Option<&PolygonMask>,
    bands_1based: &[u16],
    resample: ResampleMode,
    nodata_override: Option<f32>,
    unscale: bool,
    out_kind: cogzilla_raster::SampleType,
    return_mask: bool,
    as_raw_f64: bool,
    allow_empty: bool,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<Bytes, EngineError> {
    if !native_preview {
        if !bbox.iter().all(|v| v.is_finite()) || bbox[1] >= bbox[3] {
            return Err(EngineError::BadRequest(format!(
                "invalid bbox: [{}, {}, {}, {}]",
                bbox[0], bbox[1], bbox[2], bbox[3]
            )));
        }
        if dst_crs.is_geographic() && bbox[0] > bbox[2] {
            bbox[2] += 360.0;
        }
        if bbox[0] >= bbox[2] {
            return Err(EngineError::BadRequest(format!(
                "invalid bbox: [{}, {}, {}, {}]",
                bbox[0], bbox[1], bbox[2], bbox[3]
            )));
        }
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
        let to_src = |x: f64, y: f64| -> (f64, f64) {
            match dst_crs {
                cogzilla_proj::CrsModel::Epsg3857 => crs.from_3857(x, y),
                cogzilla_proj::CrsModel::Geographic => {
                    let lon = if x > 180.0 { x - 360.0 } else { x };
                    crs.from_lonlat_deg(lon, y)
                }
                other => {
                    let (lon, lat) = other.to_lonlat_deg(x, y);
                    if lon.is_finite() && lat.is_finite() {
                        crs.from_lonlat_deg(lon, lat)
                    } else {
                        (f64::NAN, f64::NAN)
                    }
                }
            }
        };
        let (s0x, s0y) = to_src(cx, cy);
        let (s1x, s1y) = to_src(cx + dlx, cy);
        let (s2x, s2y) = to_src(cx, cy + dly);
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
    // Source-pixel footprint of one output pixel, for GDAL's widened bilinear when shrinking.
    let (scale_x, scale_y) = if native_preview {
        ((ifd.width as f64 / w as f64) as f32, (ifd.height as f64 / h as f64) as f32)
    } else if let Some((rx, ry)) = target_res {
        let ifd_rx = ifd.pixel_to_crs.a.hypot(ifd.pixel_to_crs.d);
        let ifd_ry = ifd.pixel_to_crs.b.hypot(ifd.pixel_to_crs.e);
        (
            if ifd_rx > 0.0 { (rx / ifd_rx) as f32 } else { 1.0 },
            if ifd_ry > 0.0 { (ry / ifd_ry) as f32 } else { 1.0 },
        )
    } else {
        (1.0, 1.0)
    };
    let widen_kernel = resample != ResampleMode::Nearest
        && cogzilla_kernel::kernel_widens(resample, scale_x, scale_y);
    let n_bands = bands_1based.len();
    for &b in bands_1based {
        if b == 0 || b > ifd.samples_per_pixel {
            return Err(EngineError::BadRequest(format!(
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
        if let Some(ref resolved) = rpc_ctx {
            let full = cog.index.full_res();
            let scale_x = (full.width as f64) / (ifd.width.max(1) as f64);
            let scale_y = (full.height as f64) / (ifd.height.max(1) as f64);
            let dem = if let Some(ref dem_url) = ortho.dem_url {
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
            for py in 0..h {
                let y = bbox[3] - (py as f64 + 0.5) * dly;
                for px in 0..w {
                    if let Some(ref mask) = touched_mask
                        && !mask[py * w + px]
                    {
                        continue;
                    }
                    let x = bbox[0] + (px as f64 + 0.5) * dlx;
                    let (lon, lat) = crate::ortho::dst_xy_to_lonlat_deg(dst_crs, x, y);
                    if !lon.is_finite() || !lat.is_finite() {
                        continue;
                    }
                    let elev = match dem.as_ref() {
                        Some(d) => d.sample_lonlat(lon, lat).unwrap_or(resolved.base_height),
                        None => resolved.base_height,
                    };
                    let (u, v) = resolved.model.forward_to_ifd_uv(lon, lat, elev, scale_x, scale_y);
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
        } else {
        let wrap_lo = crs.geographic_0_360_min_lon(&ifd.pixel_to_crs, ifd.width);
        let wrap_hi = crs.geographic_neg_180_max_lon(&ifd.pixel_to_crs, ifd.width);
        for py in 0..h {
            let y = bbox[3] - (py as f64 + 0.5) * dly;
            for px in 0..w {
                if let Some(ref mask) = touched_mask
                    && !mask[py * w + px]
                {
                    continue;
                }
                let x = bbox[0] + (px as f64 + 0.5) * dlx;
                let (sx, sy) = match dst_crs {
                    cogzilla_proj::CrsModel::Epsg3857 => {
                        if wrap_lo.is_some() || wrap_hi.is_some() {
                            let (mut lon, lat) = cogzilla_proj::mercator_to_lonlat_deg(x, y);
                            if let Some(lo) = wrap_lo && lon < lo {
                                lon += 360.0;
                            } else if let Some(hi) = wrap_hi && lon > hi {
                                lon -= 360.0;
                            }
                            crs.from_lonlat_deg(lon, lat)
                        } else {
                            crs.from_3857(x, y)
                        }
                    }
                    cogzilla_proj::CrsModel::Geographic => {
                        let mut lon = if x > 180.0 { x - 360.0 } else { x };
                        if let Some(lo) = wrap_lo && lon < lo {
                            lon += 360.0;
                        } else if let Some(hi) = wrap_hi && lon > hi {
                            lon -= 360.0;
                        }
                        crs.from_lonlat_deg(lon, y)
                    }
                    other => {
                        let (mut lon, lat) = other.to_lonlat_deg(x, y);
                        if !lon.is_finite() || !lat.is_finite() {
                            continue;
                        }
                        if let Some(lo) = wrap_lo && lon < lo {
                            lon += 360.0;
                        } else if let Some(hi) = wrap_hi && lon > hi {
                            lon -= 360.0;
                        }
                        crs.from_lonlat_deg(lon, lat)
                    }
                };
                if !sx.is_finite() || !sy.is_finite() {
                    continue;
                }
                let (col, row) = ifd.crs_to_pixel_pt(sx, sy);
                let u = col - 0.5;
                let v = row - 0.5;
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
            !crate::helpers::tile_box_intersects_cog(&crs, full, dst_crs, bbox)
        };
        if outside {
            return Err(EngineError::NotFound(format!(
                "bbox [{}, {}, {}, {}] is outside dataset bounds",
                bbox[0], bbox[1], bbox[2], bbox[3]
            )));
        }
    }
    let mut out_f64 = vec![f64::NAN; n_bands * pixels];
    if min_u.is_finite() && min_v.is_finite() {
        let (mx, my) = if widen_kernel {
            (
                cogzilla_kernel::widened_kernel_radius(resample, scale_x).ceil() as i32 + 1,
                cogzilla_kernel::widened_kernel_radius(resample, scale_y).ceil() as i32 + 1,
            )
        } else {
            (1, 1)
        };
        let c0 = (min_u.floor() as i32).saturating_sub(mx).clamp(0, ifd.width as i32 - 1) as u32;
        let c1 = (max_u.ceil() as i32).saturating_add(mx).clamp(0, ifd.width as i32 - 1) as u32;
        let r0 = (min_v.floor() as i32).saturating_sub(my).clamp(0, ifd.height as i32 - 1) as u32;
        let r1 = (max_v.ceil() as i32).saturating_add(my).clamp(0, ifd.height as i32 - 1) as u32;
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
                            cogzilla_kernel::sample_f64_general(&src, us[i], vs[i], resample)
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
                            cogzilla_kernel::sample_f64_general(&src, us[i], vs[i], resample)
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
