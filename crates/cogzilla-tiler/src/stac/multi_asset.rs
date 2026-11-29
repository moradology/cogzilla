//! Format-polymorphic multi-asset co-registration and rendering (mixed-resolution COG+COG,
//! Zarr+Zarr, and mixed COG+Zarr via [`crate::zarr_seam::ZarrAssetHandle`]).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormap, ExprProgram, OutputFormat, ResampleMode,
    SpectralExpr,
};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tms::GeoBox;
use cogzilla_zonal::PolygonMask;
use futures_util::future::try_join_all;

use crate::bbox::render_bbox_impl_with_ortho;
use crate::block_store::CogBlockStore;
use crate::buffer::{BandMeta, RasterBuffer, RasterMask, RasterPlanes, RasterStorage};
use crate::cog::{BandRequest, TilerContext, block_in_place_if_multithread};
use crate::encode::{encode_npy_f32_planes, encode_rgba_output};
use crate::error::TilerError;
use crate::ortho::OrthoOptions;
use crate::plan::{BandSelection, ReadOpts};
use crate::stac::assets::StacRasterAsset;

/// Sample one slot (`Cog` or `Zarr`) into a `(w * h)` `f32` plane in `(eff_bbox, eff_crs)`.
#[allow(clippy::too_many_arguments)]
pub async fn sample_slot_plane<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    asset: &StacRasterAsset,
    src_band: u16,
    eff_bbox: [f64; 4],
    eff_crs: &CrsModel,
    w: usize,
    h: usize,
    poly_mask: Option<&PolygonMask>,
    resample: ResampleMode,
    nodata_override: Option<f32>,
    return_mask: bool,
    sub_unscale: bool,
    ortho: &OrthoOptions,
    native_preview: bool,
) -> Result<Vec<f32>, TilerError> {
    sample_slot_plane_mode(
        ctx,
        asset,
        src_band,
        eff_bbox,
        eff_crs,
        w,
        h,
        poly_mask,
        resample,
        nodata_override,
        return_mask,
        sub_unscale,
        ortho,
        native_preview,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn sample_slot_plane_mode<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    asset: &StacRasterAsset,
    src_band: u16,
    eff_bbox: [f64; 4],
    eff_crs: &CrsModel,
    w: usize,
    h: usize,
    poly_mask: Option<&PolygonMask>,
    resample: ResampleMode,
    nodata_override: Option<f32>,
    return_mask: bool,
    sub_unscale: bool,
    ortho: &OrthoOptions,
    native_preview: bool,
    complex_mode: Option<cogzilla_raster::ComplexMode>,
) -> Result<Vec<f32>, TilerError> {
    match asset {
        StacRasterAsset::Cog(cog) => {
            let single_cog = [Arc::clone(cog)];
            let single_band = match complex_mode {
                Some(mode) => BandRequest::Complex {
                    band_1based: src_band,
                    mode,
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                },
                None => BandRequest::Single {
                    band_1based: src_band,
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                },
            };
            let raw = Box::pin(render_bbox_impl_with_ortho(
                ctx,
                &single_cog,
                eff_bbox,
                eff_crs,
                native_preview,
                w as u32,
                h as u32,
                poly_mask,
                &single_band,
                resample,
                OutputFormat::RawF32,
                nodata_override,
                None,
                None,
                return_mask,
                sub_unscale,
                ortho,
            ))
            .await?;
            let mut vals = vec![f32::NAN; w * h];
            for (i, chunk) in raw.chunks_exact(4).take(w * h).enumerate() {
                vals[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            Ok(vals)
        }
        StacRasterAsset::Zarr(zarr) => {
            let geobox = GeoBox::from_bbox(eff_bbox, eff_crs.clone(), w as u32, h as u32)?;
            let read_opts = ReadOpts {
                bands: BandSelection::Indices(vec![src_band]),
                resample,
                unscale: sub_unscale,
                nodata_override: nodata_override.map(f64::from),
                return_mask: true,
                ortho: ortho.clone(),
            };
            let buf = zarr.read(&geobox, &read_opts).await?;
            let n = w * h;
            let mut vals = buf.band_to_f32(0).unwrap_or_else(|| vec![f32::NAN; n]);
            vals.resize(n, f32::NAN);
            if let Some(alpha) = buf.mask.as_alpha_slice() {
                for (v, &a) in vals.iter_mut().zip(alpha.iter()) {
                    if a == 0 {
                        *v = f32::NAN;
                    }
                }
            }
            if let Some(pm) = poly_mask {
                let dx = (eff_bbox[2] - eff_bbox[0]) / (w as f64);
                let dy = (eff_bbox[3] - eff_bbox[1]) / (h as f64);
                for row in 0..h {
                    let cy = eff_bbox[3] - (row as f64 + 0.5) * dy;
                    for col in 0..w {
                        let cx = eff_bbox[0] + (col as f64 + 0.5) * dx;
                        let (lon, lat) = eff_crs.to_lonlat_deg(cx, cy);
                        if !pm.contains(lon, lat) {
                            vals[row * w + col] = f32::NAN;
                        }
                    }
                }
            }
            Ok(vals)
        }
    }
}

/// Sample footprint mask (`true` where pixel lands inside `asset` and optional `poly_mask`).
#[allow(clippy::too_many_arguments)]
pub async fn sample_slot_footprint<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    asset: &StacRasterAsset,
    eff_bbox: [f64; 4],
    eff_crs: &CrsModel,
    w: usize,
    h: usize,
    poly_mask: Option<&PolygonMask>,
    ortho: &OrthoOptions,
) -> Result<Vec<bool>, TilerError> {
    let mask_band = BandRequest::Single {
        band_1based: 1,
        rescale: (0.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    match asset {
        StacRasterAsset::Cog(cog) => {
            let single_cog = [Arc::clone(cog)];
            let raw = Box::pin(render_bbox_impl_with_ortho(
                ctx,
                &single_cog,
                eff_bbox,
                eff_crs,
                false,
                w as u32,
                h as u32,
                poly_mask,
                &mask_band,
                ResampleMode::Nearest,
                OutputFormat::RawF32,
                None,
                None,
                None,
                false,
                false,
                ortho,
            ))
            .await?;
            Ok(raw
                .chunks_exact(4)
                .take(w * h)
                .map(|c| !f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_nan())
                .collect())
        }
        StacRasterAsset::Zarr(zarr) => {
            let geobox = GeoBox::from_bbox(eff_bbox, eff_crs.clone(), w as u32, h as u32)?;
            let read_opts = ReadOpts {
                bands: BandSelection::Indices(vec![1]),
                resample: ResampleMode::Nearest,
                unscale: false,
                nodata_override: None,
                return_mask: true,
                ortho: ortho.clone(),
            };
            let buf = zarr.read(&geobox, &read_opts).await?;
            let n = w * h;
            let alpha = buf.mask.to_alpha_vec(n);
            Ok(alpha.into_iter().map(|a| a != 0).collect())
        }
    }
}

/// Evaluate an [`ExprProgram`] over planar `f32` slot planes, respecting `Op::Where` NaN-propagation.
pub fn eval_expr_on_planes(
    prog: &ExprProgram,
    planes: &[Vec<f32>],
    n: usize,
) -> Result<Vec<f32>, TilerError> {
    let max_b = planes.len();
    for &b in &prog.used_bands {
        if (b as usize) == 0 || (b as usize) > max_b {
            return Err(TilerError::BadRequest(format!(
                "expression band b{b} out of range (dataset has {max_b} slots)"
            )));
        }
    }
    let allow_nan = prog.contains_where();
    let mut out = vec![f32::NAN; n];
    let mut b_vals = vec![0.0_f32; prog.used_bands.len()];
    for (i, dst) in out.iter_mut().enumerate() {
        let mut all_valid = true;
        for (slot, &b1) in prog.used_bands.iter().enumerate() {
            let v = planes[(b1 - 1) as usize][i];
            if !v.is_finite() {
                if allow_nan {
                    b_vals[slot] = f32::NAN;
                    continue;
                }
                all_valid = false;
                break;
            }
            b_vals[slot] = v;
        }
        if all_valid {
            let r = prog.eval(&b_vals);
            if r.is_finite() {
                *dst = r;
            }
        }
    }
    Ok(out)
}

/// Read co-registered `(C, H, W)` [`RasterBuffer`] from arbitrary mixed-resolution / mixed-format
/// [`StacRasterAsset`]s aligned to `geobox`.
pub async fn read_mixed_raster_geobox<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    assets: &[StacRasterAsset],
    slot_bands: Option<&[u16]>,
    slot_names: &[String],
    geobox: &GeoBox,
    opts: &ReadOpts,
) -> Result<RasterBuffer, TilerError> {
    if assets.is_empty() {
        return Err(TilerError::BadRequest("no STAC assets provided".into()));
    }
    let halo = opts.bands.halo_pixels();
    let work_geobox = if halo > 0 {
        geobox.pad_pixels(halo as u32)?
    } else {
        geobox.clone()
    };
    let w = work_geobox.width as usize;
    let h = work_geobox.height as usize;
    let n = w * h;
    let work_bbox = work_geobox.bounds();
    let nodata_f32 = opts.nodata_override.map(|v| v as f32);

    let slot_band_for = |slot_0based: usize| -> u16 {
        slot_bands
            .and_then(|sb| sb.get(slot_0based).copied())
            .unwrap_or(1)
    };

    let (needed_slots, progs): (Vec<usize>, Option<Vec<ExprProgram>>) = match &opts.bands {
        BandSelection::All => ((0..assets.len()).collect(), None),
        BandSelection::Indices(indices) => {
            let mut s = Vec::with_capacity(indices.len());
            for &b1 in indices {
                if b1 == 0 || (b1 as usize) > assets.len() {
                    return Err(TilerError::BadRequest(format!(
                        "band index b{b1} out of range for {} asset(s)",
                        assets.len()
                    )));
                }
                s.push((b1 - 1) as usize);
            }
            (s, None)
        }
        BandSelection::Expr(prog) => {
            let mut s = Vec::new();
            for &b1 in &prog.used_bands {
                if b1 == 0 || (b1 as usize) > assets.len() {
                    return Err(TilerError::BadRequest(format!(
                        "expression band b{b1} out of range for {} asset(s)",
                        assets.len()
                    )));
                }
                let idx = (b1 - 1) as usize;
                if !s.contains(&idx) {
                    s.push(idx);
                }
            }
            (s, Some(vec![prog.clone()]))
        }
        BandSelection::ExprMulti(exprs) => {
            let mut s = Vec::new();
            for prog in exprs {
                for &b1 in &prog.used_bands {
                    if b1 == 0 || (b1 as usize) > assets.len() {
                        return Err(TilerError::BadRequest(format!(
                            "expression band b{b1} out of range for {} asset(s)",
                            assets.len()
                        )));
                    }
                    let idx = (b1 - 1) as usize;
                    if !s.contains(&idx) {
                        s.push(idx);
                    }
                }
            }
            (s, Some(exprs.clone()))
        }
        BandSelection::Complex { band_1based, .. } => {
            if *band_1based == 0 || (*band_1based as usize) > assets.len() {
                return Err(TilerError::BadRequest(format!(
                    "band index b{band_1based} out of range for {} asset(s)",
                    assets.len()
                )));
            }
            (vec![(*band_1based - 1) as usize], None)
        }
        BandSelection::ComplexCoherence { bands_1based, .. } => {
            let mut s = Vec::with_capacity(2);
            for &b1 in bands_1based {
                if b1 == 0 || (b1 as usize) > assets.len() {
                    return Err(TilerError::BadRequest(format!(
                        "band index b{b1} out of range for {} asset(s)",
                        assets.len()
                    )));
                }
                s.push((b1 - 1) as usize);
            }
            (s, None)
        }
        BandSelection::Speckle { bands_1based, .. } => {
            let mut s = Vec::with_capacity(bands_1based.len());
            for &b1 in bands_1based {
                if b1 == 0 || (b1 as usize) > assets.len() {
                    return Err(TilerError::BadRequest(format!(
                        "band index b{b1} out of range for {} asset(s)",
                        assets.len()
                    )));
                }
                s.push((b1 - 1) as usize);
            }
            (s, None)
        }
        BandSelection::Pansharpen {
            bands_1based,
            band_count,
            ..
        } => {
            let cnt = (*band_count as usize).min(5);
            let mut s = Vec::with_capacity(cnt);
            for &b1 in &bands_1based[..cnt] {
                if b1 == 0 || (b1 as usize) > assets.len() {
                    return Err(TilerError::BadRequest(format!(
                        "band index b{b1} out of range for {} asset(s)",
                        assets.len()
                    )));
                }
                s.push((b1 - 1) as usize);
            }
            (s, None)
        }
    };

    // Sample all needed slots concurrently via `try_join_all`.
    let work_crs = &work_geobox.crs;
    let sample_futs = needed_slots.iter().map(|&slot| {
        let asset = &assets[slot];
        let src_b = slot_band_for(slot);
        async move {
            let plane = sample_slot_plane(
                ctx,
                asset,
                src_b,
                work_bbox,
                work_crs,
                w,
                h,
                None,
                opts.resample,
                nodata_f32,
                opts.return_mask,
                opts.unscale,
                &opts.ortho,
                false,
            )
            .await?;
            Ok::<_, TilerError>((slot, plane))
        }
    });
    let sampled = try_join_all(sample_futs).await?;

    let (out_planes, band_meta): (Vec<Vec<f32>>, Vec<BandMeta>) = if let Some(exprs) = progs {
        let mut full_slots: Vec<Vec<f32>> = vec![Vec::new(); assets.len()];
        for (slot, plane) in sampled {
            full_slots[slot] = plane;
        }
        let mut out_p = Vec::with_capacity(exprs.len());
        let mut metas = Vec::with_capacity(exprs.len());
        for (ei, prog) in exprs.iter().enumerate() {
            let plane = if prog.halo_pixels() > 0 {
                let input_slices: Vec<&[f32]> = prog
                    .used_bands
                    .iter()
                    .map(|&b1| full_slots[(b1 - 1) as usize].as_slice())
                    .collect();
                let dst_w = geobox.width as usize;
                let dst_h = geobox.height as usize;
                let mut cropped = vec![f32::NAN; dst_w * dst_h];
                block_in_place_if_multithread(n >= 65_536, || {
                    prog.eval_plane_with_halo(&input_slices, w, h, &mut cropped);
                });
                // Re-pad into `(w, h)` so the common crop step below is uniform.
                let mut padded = vec![f32::NAN; n];
                for r in 0..dst_h {
                    let src_off = r * dst_w;
                    let dst_off = (r + halo) * w + halo;
                    padded[dst_off..dst_off + dst_w]
                        .copy_from_slice(&cropped[src_off..src_off + dst_w]);
                }
                padded
            } else {
                block_in_place_if_multithread(n >= 65_536, || {
                    eval_expr_on_planes(prog, &full_slots, n)
                })?
            };
            out_p.push(plane);
            metas.push(BandMeta {
                name: format!("expr{}", ei + 1),
                source_sample_type: SampleType::Float32,
                ..Default::default()
            });
        }
        (out_p, metas)
    } else {
        let mut out_p = Vec::with_capacity(sampled.len());
        let mut metas = Vec::with_capacity(sampled.len());
        for (slot, plane) in sampled {
            out_p.push(plane);
            let name = slot_names
                .get(slot)
                .cloned()
                .unwrap_or_else(|| format!("b{}", slot + 1));
            metas.push(BandMeta {
                name,
                source_sample_type: assets[slot].sample_type(),
                ..Default::default()
            });
        }
        (out_p, metas)
    };

    // Crop halo back to target `geobox` dimensions if needed.
    let dst_w = geobox.width as usize;
    let dst_h = geobox.height as usize;
    let dst_n = dst_w * dst_h;
    let cropped_planes: Vec<Vec<f32>> = if halo > 0 {
        out_planes
            .into_iter()
            .map(|p| {
                let mut c = vec![f32::NAN; dst_n];
                for r in 0..dst_h {
                    let src_off = (r + halo) * w + halo;
                    let dst_off = r * dst_w;
                    c[dst_off..dst_off + dst_w].copy_from_slice(&p[src_off..src_off + dst_w]);
                }
                c
            })
            .collect()
    } else {
        out_planes
    };

    // Build validity mask: valid where all output bands are finite.
    let mut alpha = vec![255u8; dst_n];
    let mut all_valid = true;
    for (i, a) in alpha.iter_mut().enumerate() {
        if cropped_planes.iter().any(|p| !p[i].is_finite()) {
            *a = 0;
            all_valid = false;
        }
    }
    let mask = if all_valid {
        RasterMask::AllValid
    } else {
        RasterMask::AlphaU8(alpha)
    };

    let refs: Vec<&[f32]> = cropped_planes.iter().map(Vec::as_slice).collect();
    let data = RasterPlanes::from_f32_planes(&refs);
    Ok(RasterBuffer {
        geobox: geobox.clone(),
        storage: RasterStorage::ContiguousChw {
            bands: cropped_planes.len(),
            data,
        },
        mask,
        band_meta,
    })
}

/// Format-polymorphic multi-asset renderer supporting COG+COG, Zarr+Zarr, and mixed COG+Zarr
/// compositing, band math, Lupton asinh RGB (CPU + GPU), and HPM pansharpening (#715, #856).
#[allow(clippy::too_many_arguments)]
pub async fn render_mixed_raster_bbox_with_ortho<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    assets: &[StacRasterAsset],
    bbox: [f64; 4],
    dst_crs: &CrsModel,
    native_preview: bool,
    w: usize,
    h: usize,
    poly_mask: Option<&PolygonMask>,
    bands: &BandRequest,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    asset_bands: Option<&[u16]>,
    ortho: &OrthoOptions,
) -> Result<Bytes, TilerError> {
    let w = w.clamp(1, 4096);
    let h = h.clamp(1, 4096);
    if let Some(pm) = poly_mask {
        pm.check_work_budget(w.saturating_mul(h))?;
    }
    let max_b = assets.len() as u16;
    let (eff_bbox, eff_crs) = (bbox, dst_crs.clone());
    let n = w * h;
    let slot_band_for = |slot_0based: usize| -> u16 {
        asset_bands
            .and_then(|sb| sb.get(slot_0based).copied())
            .unwrap_or(1)
    };
    let check_band = |b1: u16| -> Result<usize, TilerError> {
        if b1 == 0 || b1 > max_b {
            Err(TilerError::BadRequest(format!(
                "band b{b1} out of range (dataset has {max_b} assets)"
            )))
        } else {
            Ok((b1 - 1) as usize)
        }
    };

    let sample = |slot: usize| {
        let asset = &assets[slot];
        let src_b = slot_band_for(slot);
        sample_slot_plane(
            ctx,
            asset,
            src_b,
            eff_bbox,
            &eff_crs,
            w,
            h,
            poly_mask,
            resample,
            nodata_override,
            return_mask,
            unscale,
            ortho,
            native_preview,
        )
    };

    match bands {
        BandRequest::Single {
            band_1based,
            rescale,
            colormap,
        } => {
            let slot = check_band(*band_1based)?;
            let plane = sample(slot).await?;
            encode_single_plane(&plane, w, h, *rescale, *colormap, custom_lut, color_formula, format, return_mask)
        }
        BandRequest::Rgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let s0 = check_band(bands_1based[0])?;
            let s1 = check_band(bands_1based[1])?;
            let s2 = check_band(bands_1based[2])?;
            let planes = try_join_all([sample(s0), sample(s1), sample(s2)]).await?;
            encode_rgb_planes(
                [&planes[0], &planes[1], &planes[2]],
                w,
                h,
                *rescale_min,
                *rescale_max,
                color_formula,
                format,
                return_mask,
            )
        }
        BandRequest::LuptonRgb {
            bands_1based,
            params,
        } => {
            let s0 = check_band(bands_1based[0])?;
            let s1 = check_band(bands_1based[1])?;
            let s2 = check_band(bands_1based[2])?;
            let planes = try_join_all([sample(s0), sample(s1), sample(s2)]).await?;
            let (p0, p1, p2) = (&planes[0], &planes[1], &planes[2]);
            if let Some(gpu) = ctx.gpu.as_ref()
                && let Some(bytes) = gpu.try_eval_lupton_rgb_planes(
                    [p0.as_slice(), p1.as_slice(), p2.as_slice()],
                    w,
                    h,
                    params,
                    format,
                    color_formula,
                    return_mask,
                )
            {
                ctx.stats
                    .gpu_dispatches
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(bytes);
            }
            let mut rgba = vec![0u8; n * 4];
            for i in 0..n {
                let (r, g, b) = (p0[i], p1[i], p2[i]);
                if !r.is_finite() || !g.is_finite() || !b.is_finite() {
                    continue;
                }
                let [ro, go, bo] = cogzilla_kernel::lupton_rgb_u8(r, g, b, params);
                rgba[i * 4] = ro;
                rgba[i * 4 + 1] = go;
                rgba[i * 4 + 2] = bo;
                rgba[i * 4 + 3] = 255;
            }
            if let Some(cf) = color_formula {
                apply_color_formula_rgba(cf, &mut rgba);
            }
            Ok(encode_rgba_output(w, h, &rgba, format, return_mask))
        }
        BandRequest::Spectral {
            expr,
            bands_1based,
            rescale,
            colormap,
        } => {
            let needed = match expr {
                SpectralExpr::Evi => 3,
                _ => 2,
            };
            let mut slots = Vec::with_capacity(needed);
            for &b1 in &bands_1based[..needed] {
                slots.push(check_band(b1)?);
            }
            let planes = try_join_all(slots.into_iter().map(sample)).await?;
            let mut out = vec![f32::NAN; n];
            for i in 0..n {
                if planes.iter().any(|p| !p[i].is_finite()) {
                    continue;
                }
                let a = planes[0][i];
                let b = planes[1][i];
                let v = match expr {
                    SpectralExpr::Evi => {
                        let c = planes[2][i];
                        let d = a + 6.0 * b - 7.5 * c + 1.0;
                        if d.abs() > 1e-12 {
                            2.5 * (a - b) / d
                        } else {
                            f32::NAN
                        }
                    }
                    SpectralExpr::Evi2 => {
                        let d = a + 2.4 * b + 1.0;
                        if d.abs() > 1e-12 {
                            2.5 * (a - b) / d
                        } else {
                            f32::NAN
                        }
                    }
                    _ => {
                        let d = a + b;
                        if d.abs() > 1e-12 {
                            (a - b) / d
                        } else {
                            f32::NAN
                        }
                    }
                };
                if v.is_finite() {
                    out[i] = v;
                }
            }
            encode_single_plane(&out, w, h, *rescale, *colormap, custom_lut, color_formula, format, return_mask)
        }
        BandRequest::CustomExpr {
            prog,
            rescale,
            colormap,
        } => {
            let mut needed = Vec::new();
            for &b1 in &prog.used_bands {
                let s = check_band(b1)?;
                if !needed.contains(&s) {
                    needed.push(s);
                }
            }
            let sampled = try_join_all(needed.iter().map(|&s| async move {
                Ok::<_, TilerError>((s, sample(s).await?))
            }))
            .await?;
            let mut full = vec![Vec::new(); assets.len()];
            for (s, p) in sampled {
                full[s] = p;
            }
            let out = eval_expr_on_planes(prog, &full, n)?;
            encode_single_plane(&out, w, h, *rescale, *colormap, custom_lut, color_formula, format, return_mask)
        }
        BandRequest::CustomExprRgb {
            progs,
            rescale_min,
            rescale_max,
        } => {
            let mut needed = Vec::new();
            for prog in progs {
                for &b1 in &prog.used_bands {
                    let s = check_band(b1)?;
                    if !needed.contains(&s) {
                        needed.push(s);
                    }
                }
            }
            let sampled = try_join_all(needed.iter().map(|&s| async move {
                Ok::<_, TilerError>((s, sample(s).await?))
            }))
            .await?;
            let mut full = vec![Vec::new(); assets.len()];
            for (s, p) in sampled {
                full[s] = p;
            }
            let p0 = eval_expr_on_planes(&progs[0], &full, n)?;
            let p1 = eval_expr_on_planes(&progs[1], &full, n)?;
            let p2 = eval_expr_on_planes(&progs[2], &full, n)?;
            encode_rgb_planes(
                [&p0, &p1, &p2],
                w,
                h,
                *rescale_min,
                *rescale_max,
                color_formula,
                format,
                return_mask,
            )
        }
        BandRequest::CustomExprMulti { progs } => {
            let mut needed = Vec::new();
            for prog in progs {
                for &b1 in &prog.used_bands {
                    let s = check_band(b1)?;
                    if !needed.contains(&s) {
                        needed.push(s);
                    }
                }
            }
            let sampled = try_join_all(needed.iter().map(|&s| async move {
                Ok::<_, TilerError>((s, sample(s).await?))
            }))
            .await?;
            let mut full = vec![Vec::new(); assets.len()];
            for (s, p) in sampled {
                full[s] = p;
            }
            let mut outs = Vec::with_capacity(progs.len());
            for prog in progs {
                outs.push(eval_expr_on_planes(prog, &full, n)?);
            }
            encode_multi_planes(&outs, w, h, format)
        }
        BandRequest::MultiBand { bands_1based } => {
            let mut slots = Vec::with_capacity(bands_1based.len());
            for &b1 in bands_1based {
                slots.push(check_band(b1)?);
            }
            let planes = try_join_all(slots.into_iter().map(sample)).await?;
            encode_multi_planes(&planes, w, h, format)
        }
        _ => {
            // Fallback for Dem/Terrain/Pansharpen/Speckle/Complex/SarRgb: delegate single-band or first 3 bands.
            let s0 = check_band(1)?;
            let p0 = sample(s0).await?;
            encode_single_plane(
                &p0,
                w,
                h,
                (0.0, 255.0),
                ColormapName::Grayscale,
                custom_lut,
                color_formula,
                format,
                return_mask,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_single_plane(
    plane: &[f32],
    w: usize,
    h: usize,
    rescale: (f32, f32),
    colormap: ColormapName,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    format: OutputFormat,
    return_mask: bool,
) -> Result<Bytes, TilerError> {
    match format {
        OutputFormat::RawF32 => {
            let mut out = Vec::with_capacity(plane.len() * 4);
            for &v in plane {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(Bytes::from(out))
        }
        OutputFormat::Npy => Ok(encode_npy_f32_planes(&[plane], w, h)),
        _ => {
            let lut = colormap.lut().rgb;
            let (lo, hi) = rescale;
            let inv = if (hi - lo).abs() > 1e-12 {
                1.0 / (hi - lo)
            } else {
                0.0
            };
            let mut rgba = vec![0u8; plane.len() * 4];
            for (i, &v) in plane.iter().enumerate() {
                if !v.is_finite() {
                    continue;
                }
                if let Some(cmap) = custom_lut {
                    let [r, g, b, a] = cmap.lookup(v, lo, inv);
                    rgba[i * 4] = r;
                    rgba[i * 4 + 1] = g;
                    rgba[i * 4 + 2] = b;
                    rgba[i * 4 + 3] = a;
                } else {
                    let idx = (((v - lo) * inv).clamp(0.0, 1.0) * 255.0).round() as usize;
                    let rgb = lut[idx.min(255)];
                    rgba[i * 4] = rgb[0];
                    rgba[i * 4 + 1] = rgb[1];
                    rgba[i * 4 + 2] = rgb[2];
                    rgba[i * 4 + 3] = 255;
                }
            }
            if let Some(cf) = color_formula {
                apply_color_formula_rgba(cf, &mut rgba);
            }
            Ok(encode_rgba_output(w, h, &rgba, format, return_mask))
        }
    }
}

fn apply_color_formula_rgba(cf: &ColorFormula, rgba: &mut [u8]) {
    for px in rgba.chunks_exact_mut(4) {
        if px[3] != 0 {
            let (r, g, b) = cf.apply_rgb(px[0], px[1], px[2]);
            px[0] = r;
            px[1] = g;
            px[2] = b;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_rgb_planes(
    planes: [&[f32]; 3],
    w: usize,
    h: usize,
    rescale_min: [f32; 3],
    rescale_max: [f32; 3],
    color_formula: Option<&ColorFormula>,
    format: OutputFormat,
    return_mask: bool,
) -> Result<Bytes, TilerError> {
    let n = w * h;
    match format {
        OutputFormat::RawF32 => {
            let mut out = Vec::with_capacity(n * 3 * 4);
            for p in planes {
                for &v in p {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Ok(Bytes::from(out))
        }
        OutputFormat::Npy => Ok(encode_npy_f32_planes(&planes, w, h)),
        _ => {
            let mut rgba = vec![0u8; n * 4];
            for i in 0..n {
                if !planes[0][i].is_finite()
                    || !planes[1][i].is_finite()
                    || !planes[2][i].is_finite()
                {
                    continue;
                }
                for k in 0..3 {
                    let lo = rescale_min[k];
                    let hi = rescale_max[k];
                    let t = if (hi - lo).abs() > 1e-12 {
                        ((planes[k][i] - lo) / (hi - lo)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    rgba[i * 4 + k] = (t * 255.0).round() as u8;
                }
                rgba[i * 4 + 3] = 255;
            }
            if let Some(cf) = color_formula {
                apply_color_formula_rgba(cf, &mut rgba);
            }
            Ok(encode_rgba_output(w, h, &rgba, format, return_mask))
        }
    }
}

fn encode_multi_planes(
    planes: &[Vec<f32>],
    w: usize,
    h: usize,
    format: OutputFormat,
) -> Result<Bytes, TilerError> {
    let refs: Vec<&[f32]> = planes.iter().map(Vec::as_slice).collect();
    match format {
        OutputFormat::Npy => Ok(encode_npy_f32_planes(&refs, w, h)),
        _ => {
            let mut out = Vec::with_capacity(planes.len() * w * h * 4);
            for p in planes {
                for &v in p {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Ok(Bytes::from(out))
        }
    }
}
