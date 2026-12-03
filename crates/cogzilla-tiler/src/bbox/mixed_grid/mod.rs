//! COG-only multi-asset mixed-grid bbox rendering and shared plane evaluation/encoding helpers.
//!
//! Used directly by [`crate::bbox`] for multi-COG requests with differing native grids, and
//! reused by format-polymorphic multi-asset renderers.

pub(crate) mod dem;
mod encode;
pub(crate) mod pansharpen;

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormap, ExprProgram, OutputFormat, ResampleMode,
};
use cogzilla_proj::CrsModel;
use cogzilla_zonal::PolygonMask;

use crate::bbox::core::{BboxRenderRequest, render_same_grid_bbox_with_ortho};
use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;
use crate::ortho::OrthoOptions;
use crate::plan::RenderStyle;

use self::dem::{DemPlaneParams, eval_dem_planes, try_render_all_cog_dem};
use self::encode::{EvaluatedPlanes, VisualEncodeParams, encode_raw_or_npy, encode_visual_rgba};
use self::pansharpen::{PansharpenStripParams, render_pansharpen_strips};

/// Choose which asset index supplies the target native grid (the panchromatic band for
/// pansharpening, otherwise asset `0`).
#[cfg_attr(not(all(feature = "stac", feature = "server-compat")), allow(unreachable_pub))]
pub fn target_grid_asset_index(asset_count: usize, style: &RenderStyle) -> usize {
    if let RenderStyle::Pansharpen {
        bands_1based,
        band_count,
        ..
    } = style
        && asset_count > 1
    {
        let last_idx = usize::from(*band_count).saturating_sub(1).min(4);
        return usize::from(bands_1based[last_idx].saturating_sub(1)).min(asset_count - 1);
    }
    0
}

pub(crate) fn le_bytes_to_f32_vec(raw: &[u8], expected: usize) -> Vec<f32> {
    let mut vals = vec![f32::NAN; expected];
    for (dst, chunk) in vals.iter_mut().zip(raw.chunks_exact(4)) {
        *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    vals
}

#[inline]
pub(crate) fn slot_band_at(asset_bands: Option<&[u16]>, b1: u16) -> u16 {
    asset_bands
        .and_then(|ab| ab.get((b1 - 1) as usize).copied())
        .unwrap_or(1)
}

#[inline]
pub(crate) fn pad_bbox_for_halo(
    bbox: [f64; 4],
    w: usize,
    h: usize,
    halo: usize,
) -> ([f64; 4], usize, usize) {
    let step_x = (bbox[2] - bbox[0]) / (w.max(1) as f64);
    let step_y = (bbox[3] - bbox[1]) / (h.max(1) as f64);
    let pad = [
        bbox[0] - (halo as f64) * step_x,
        bbox[1] - (halo as f64) * step_y,
        bbox[2] + (halo as f64) * step_x,
        bbox[3] + (halo as f64) * step_y,
    ];
    (pad, w + 2 * halo, h + 2 * halo)
}

#[inline]
pub(crate) fn apply_bool_mask_nan(plane: &mut [f32], keep: &[bool]) {
    for (px, &ok) in plane.iter_mut().zip(keep.iter()) {
        if !ok {
            *px = f32::NAN;
        }
    }
}

#[inline]
pub(crate) fn crop_2d_f32(
    src: &[f32],
    src_w: usize,
    margin: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(dst_w * dst_h);
    for r in 0..dst_h {
        let off = (r + margin) * src_w + margin;
        out.extend_from_slice(&src[off..off + dst_w]);
    }
    out
}

#[inline]
pub(super) fn inv3(rmin: [f32; 3], rmax: [f32; 3]) -> [f32; 3] {
    [
        255.0 / cogzilla_kernel::safe_rescale_denom(rmin[0], rmax[0]),
        255.0 / cogzilla_kernel::safe_rescale_denom(rmin[1], rmax[1]),
        255.0 / cogzilla_kernel::safe_rescale_denom(rmin[2], rmax[2]),
    ]
}

#[inline]
pub(super) fn wrap_raw_or_npy(
    raw: Bytes,
    nb: usize,
    w: usize,
    h: usize,
    format: OutputFormat,
    return_mask: bool,
) -> Bytes {
    match format {
        OutputFormat::Npy => {
            cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(raw, nb, h as u32, w as u32, return_mask)
        }
        OutputFormat::NpyF64 => {
            let vals: Vec<f64> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f64::from(f32::from_le_bytes(c)))
                .collect();
            cogzilla_kernel::encode_npy_typed_f64(
                &vals,
                nb,
                h,
                w,
                cogzilla_raster::SampleType::Float64,
                None,
                return_mask,
            )
        }
        OutputFormat::RawF64 => {
            let mut out = bytes::BytesMut::with_capacity(raw.len() * 2);
            for &c in raw.as_chunks::<4>().0 {
                out.extend_from_slice(&f64::from(f32::from_le_bytes(c)).to_le_bytes());
            }
            out.freeze()
        }
        _ => raw,
    }
}

pub(crate) fn collect_needed_bands(bands: &RenderStyle, max_b: u16) -> Result<Vec<u16>, TilerError> {
    let mut needed: Vec<u16> = Vec::new();
    let mut push_slice = |slice: &[u16]| -> Result<(), TilerError> {
        for &b in slice {
            if b == 0 || b > max_b {
                return Err(TilerError::BadRequest(format!(
                    "band {b} out of range (dataset has {max_b} assets)"
                )));
            }
            if !needed.contains(&b) {
                needed.push(b);
            }
        }
        Ok(())
    };
    match bands {
        RenderStyle::Terrain { math: Some(prog), .. }
        | RenderStyle::Dem { math: Some(prog), .. }
        | RenderStyle::ExprVm { prog, .. } => push_slice(&prog.used_bands)?,
        RenderStyle::SingleBand { band_1based, .. }
        | RenderStyle::Complex { band_1based, .. }
        | RenderStyle::Terrain { band_1based, .. }
        | RenderStyle::Dem { band_1based, .. } => push_slice(&[*band_1based])?,
        RenderStyle::ComplexCoherence { bands_1based, .. }
        | RenderStyle::SarRgb { bands_1based, .. } => push_slice(bands_1based)?,
        RenderStyle::Spectral { expr, bands_1based, .. } => {
            push_slice(&bands_1based[..expr.required_bands()])?;
        }
        RenderStyle::Rgb { bands_1based, .. } | RenderStyle::LuptonRgb { bands_1based, .. } => {
            push_slice(bands_1based)?;
        }
        RenderStyle::ExprRgb { progs, .. } => {
            for p in progs {
                push_slice(&p.used_bands)?;
            }
        }
        RenderStyle::ExprMulti { progs } => {
            for p in progs {
                push_slice(&p.used_bands)?;
            }
        }
        RenderStyle::MultiBand { bands_1based } | RenderStyle::Speckle { bands_1based, .. } => {
            push_slice(bands_1based)?;
        }
        RenderStyle::Pansharpen { bands_1based, band_count, .. } => {
            push_slice(&bands_1based[..usize::from(*band_count)])?;
        }
        RenderStyle::Vector { band_1based, math, .. } => {
            if let Some(prog) = math {
                push_slice(&prog.used_bands)?;
            } else {
                push_slice(&[*band_1based])?;
            }
        }
    }
    Ok(needed)
}

/// Compute native CRS and native bounding box for a COG's full-resolution IFD.
pub(crate) fn cog_native_crs_and_bbox(cog: &OpenedCog) -> Result<(CrsModel, [f64; 4]), TilerError> {
    let crs = CrsModel::from_geo_keys(&cog.index.geo_keys)?;
    let full = cog.index.full_res();
    let a = &full.pixel_to_crs;
    let corners = [
        a.forward(0.0, 0.0),
        a.forward(full.width as f64, 0.0),
        a.forward(0.0, full.height as f64),
        a.forward(full.width as f64, full.height as f64),
    ];
    let min_x = corners.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
    let max_x = corners.iter().map(|c| c.0).fold(f64::NEG_INFINITY, f64::max);
    let min_y = corners.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
    let max_y = corners.iter().map(|c| c.1).fold(f64::NEG_INFINITY, f64::max);
    Ok((crs, [min_x, min_y, max_x, max_y]))
}

struct CogSlotSampleParams<'a> {
    eff_bbox: [f64; 4],
    eff_crs: &'a CrsModel,
    w: usize,
    h: usize,
    poly_mask: Option<&'a PolygonMask>,
    resample: ResampleMode,
    nodata_override: Option<f64>,
    return_mask: bool,
    sub_unscale: bool,
    ortho: &'a OrthoOptions,
    native_preview: bool,
    complex_mode: Option<cogzilla_raster::ComplexMode>,
}

async fn sample_cog_slot_plane_mode<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cog: &Arc<OpenedCog>,
    src_band: u16,
    p: &CogSlotSampleParams<'_>,
) -> Result<Vec<f32>, TilerError> {
    let single_cog = [Arc::clone(cog)];
    let single_band = match p.complex_mode {
        Some(mode) => RenderStyle::Complex {
            band_1based: src_band,
            mode,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        },
        None => RenderStyle::SingleBand {
            band_1based: src_band,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        },
    };
    let raw = Box::pin(render_same_grid_bbox_with_ortho(
        ctx,
        &single_cog,
        &BboxRenderRequest {
            bbox: p.eff_bbox,
            dst_crs: p.eff_crs,
            native_preview: p.native_preview,
            width: p.w as u32,
            height: p.h as u32,
            poly_mask: p.poly_mask,
            style: &single_band,
            resample: p.resample,
            format: OutputFormat::RawF32,
            nodata_override: p.nodata_override,
            custom_lut: None,
            color_formula: None,
            return_mask: p.return_mask,
            unscale: p.sub_unscale,
            ortho: p.ortho,
        },
    ))
    .await?;
    Ok(le_bytes_to_f32_vec(&raw, p.w * p.h))
}

struct CogFootprintParams<'a> {
    eff_bbox: [f64; 4],
    eff_crs: &'a CrsModel,
    w: usize,
    h: usize,
    poly_mask: Option<&'a PolygonMask>,
    mask_band: &'a RenderStyle,
    ortho: &'a OrthoOptions,
}

async fn resolve_cog_expr_footprint_mask<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    prog: &ExprProgram,
    p: &CogFootprintParams<'_>,
    cache: &mut Vec<(usize, Vec<bool>)>,
) -> Result<Vec<bool>, TilerError> {
    let slots: Vec<usize> = if prog.used_bands.is_empty() {
        vec![0]
    } else {
        let mut s = Vec::new();
        for &b in &prog.used_bands {
            let idx = (b - 1) as usize;
            if !s.contains(&idx) {
                s.push(idx);
            }
        }
        s
    };
    let mut combined = vec![false; p.w * p.h];
    for slot in slots {
        let cached_idx = match cache.iter().position(|(k, _)| *k == slot) {
            Some(pos) => pos,
            None => {
                let single_cog = [Arc::clone(&cogs[slot])];
                let raw = Box::pin(render_same_grid_bbox_with_ortho(
                    ctx,
                    &single_cog,
                    &BboxRenderRequest {
                        bbox: p.eff_bbox,
                        dst_crs: p.eff_crs,
                        native_preview: false,
                        width: p.w as u32,
                        height: p.h as u32,
                        poly_mask: p.poly_mask,
                        style: p.mask_band,
                        resample: ResampleMode::Nearest,
                        format: OutputFormat::RawF32,
                        nodata_override: None,
                        custom_lut: None,
                        color_formula: None,
                        return_mask: false,
                        unscale: false,
                        ortho: p.ortho,
                    },
                ))
                .await?;
                let mask_vec: Vec<bool> = raw
                    .chunks_exact(4)
                    .take(p.w * p.h)
                    .map(|c| !f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_nan())
                    .collect();
                cache.push((slot, mask_vec));
                cache.len() - 1
            }
        };
        for (dst, &v) in combined.iter_mut().zip(cache[cached_idx].1.iter()) {
            *dst |= v;
        }
    }
    Ok(combined)
}

pub(crate) struct MixedPlanesEncodeParams<'a> {
    pub dem_halo: Option<(cogzilla_raster::DemAlgorithm, usize)>,
    pub halo_poly_keep: Option<&'a [bool]>,
    pub expr_halo: usize,
    pub expr_progs: &'a [ExprProgram],
    pub expr_valid_mask: Option<&'a [bool]>,
    pub expr_rgb_masks: &'a [Option<Vec<bool>>; 3],
    pub expr_multi_masks: &'a [Option<Vec<bool>>],
    pub eff_bbox: [f64; 4],
    pub eff_crs: &'a CrsModel,
    pub w: usize,
    pub h: usize,
    pub format: OutputFormat,
    pub custom_lut: Option<&'a CustomColormap>,
    pub color_formula: Option<&'a ColorFormula>,
    pub return_mask: bool,
}

/// Evaluate derived planes (DEM, terrain math, speckle, halo expressions) and encode into the
/// requested output format (`RawF32`, `Npy`, or RGBA image).
pub(crate) fn evaluate_and_encode_mixed_planes<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    planes: &[(u16, Vec<f32>)],
    bands: &RenderStyle,
    p: &MixedPlanesEncodeParams<'_>,
) -> Result<Bytes, TilerError> {
    let MixedPlanesEncodeParams {
        dem_halo,
        halo_poly_keep,
        expr_halo,
        expr_progs,
        expr_valid_mask,
        expr_rgb_masks,
        expr_multi_masks,
        eff_bbox,
        eff_crs,
        w,
        h,
        format,
        custom_lut,
        color_formula,
        return_mask,
    } = *p;
    let get_plane = |b1: u16| -> &[f32] {
        planes
            .iter()
            .find(|(k, _)| *k == b1)
            .map(|(_, v)| v.as_slice())
            .unwrap_or(&[])
    };

    let (dem_derived, dem_shaded_rgba) = eval_dem_planes(
        bands,
        &get_plane,
        &DemPlaneParams {
            dem_halo,
            dem_poly_keep: dem_halo.and(halo_poly_keep),
            eff_bbox,
            eff_crs,
            w,
            h,
            custom_lut,
        },
    );

    let terrain_math: Option<Vec<f32>> = match bands {
        RenderStyle::Terrain { math: Some(prog), .. } => {
            let inputs: Vec<&[f32]> = prog.used_bands.iter().map(|&b| get_plane(b)).collect();
            let mut vals = vec![0.0f32; inputs.len()];
            Some(
                (0..w * h)
                    .map(|i| {
                        for (v, plane) in vals.iter_mut().zip(&inputs) {
                            *v = plane[i];
                        }
                        if vals.iter().any(|v| v.is_nan()) {
                            f32::NAN
                        } else {
                            cogzilla_kernel::band_math_nan_to_num(prog.eval(&vals))
                        }
                    })
                    .collect(),
            )
        }
        _ => None,
    };

    let speckle_outputs: Option<Vec<Vec<f32>>> = match bands {
        RenderStyle::Speckle { bands_1based, post, .. } => {
            let input_planes: Vec<Vec<f32>> =
                bands_1based.iter().map(|&b1| get_plane(b1).to_vec()).collect();
            Some(match post {
                Some(expr) => cogzilla_kernel::apply_speckle_post_planes(&input_planes, *expr, false),
                None => input_planes,
            })
        }
        RenderStyle::ComplexCoherence { .. } => Some(vec![get_plane(0).to_vec()]),
        _ => None,
    };

    let custom_expr_halo_outs: Option<Vec<Vec<f32>>> = if expr_halo > 0 && !expr_progs.is_empty() {
        let pw = w + 2 * expr_halo;
        Some(
            expr_progs
                .iter()
                .enumerate()
                .map(|(i, prog)| {
                    let hp = prog.halo_pixels();
                    let (fw, fh) = (w + 2 * hp, h + 2 * hp);
                    let mut out_plane = vec![f32::NAN; w * h];
                    if hp == expr_halo {
                        let p_refs: Vec<&[f32]> =
                            prog.used_bands.iter().map(|&b| get_plane(b)).collect();
                        prog.eval_plane_with_halo(&p_refs, fw, fh, &mut out_plane);
                    } else {
                        let margin = expr_halo - hp;
                        let cropped: Vec<Vec<f32>> = prog
                            .used_bands
                            .iter()
                            .map(|&b| crop_2d_f32(get_plane(b), pw, margin, fw, fh))
                            .collect();
                        let p_refs: Vec<&[f32]> = cropped.iter().map(Vec::as_slice).collect();
                        prog.eval_plane_with_halo(&p_refs, fw, fh, &mut out_plane);
                    }
                    let valid_mask = match bands {
                        RenderStyle::ExprVm { .. } => expr_valid_mask,
                        RenderStyle::ExprRgb { .. } => expr_rgb_masks[i].as_deref(),
                        RenderStyle::ExprMulti { .. } => {
                            expr_multi_masks.get(i).and_then(|m| m.as_deref())
                        }
                        _ => None,
                    };
                    if let Some(m) = valid_mask {
                        apply_bool_mask_nan(&mut out_plane, m);
                    }
                    if let Some(keep) = halo_poly_keep {
                        apply_bool_mask_nan(&mut out_plane, keep);
                    }
                    out_plane
                })
                .collect(),
        )
    } else {
        None
    };

    let ev = EvaluatedPlanes {
        planes,
        dem_derived: dem_derived.as_deref(),
        dem_shaded_rgba: dem_shaded_rgba.as_deref(),
        terrain_math: terrain_math.as_deref(),
        speckle_outputs: speckle_outputs.as_deref(),
        custom_expr_halo_outs: custom_expr_halo_outs.as_deref(),
        expr_valid_mask,
        expr_rgb_masks,
        expr_multi_masks,
    };

    if matches!(
        format,
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
    ) {
        return encode_raw_or_npy(ctx, bands, &ev, w, h, format, return_mask);
    }

    encode_visual_rgba(
        ctx,
        bands,
        &ev,
        &VisualEncodeParams {
            w,
            h,
            format,
            custom_lut,
            color_formula,
            return_mask,
        },
    )
}

/// Exact `f64` data path for unstyled `.npy` / `.tif` requests (`NpyF64` / `RawF64`) over
/// multi-COG or per-slot band-remapped stacks (`slot_bands` / `asset_bands`), bypassing `f32`
/// quantization while honoring each slot's actual 1-based band index (#1273).
pub(crate) async fn try_render_exact_f64_multi_cog_bbox<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
    asset_bands: Option<&[u16]>,
) -> Result<Option<Bytes>, TilerError> {
    if cogs.is_empty()
        || req.unscale
        || req.color_formula.is_some()
        || !matches!(req.resample, ResampleMode::Nearest | ResampleMode::Bilinear)
        || !matches!(req.format, OutputFormat::RawF64 | OutputFormat::NpyF64)
    {
        return Ok(None);
    }
    let bands_1based: Vec<u16> = match req.style {
        RenderStyle::SingleBand { band_1based, .. } => vec![*band_1based],
        RenderStyle::Rgb { bands_1based, .. } => bands_1based.to_vec(),
        RenderStyle::MultiBand { bands_1based } => bands_1based.clone(),
        _ => return Ok(None),
    };
    for &b1 in &bands_1based {
        if b1 == 0 || (b1 as usize) > cogs.len() {
            return Err(TilerError::BadRequest(format!(
                "band {b1} out of range (dataset has {} assets)",
                cogs.len()
            )));
        }
    }

    let w_u32 = req.width.clamp(1, 4096);
    let h_u32 = req.height.clamp(1, 4096);
    let w_us = w_u32 as usize;
    let h_us = h_u32 as usize;
    let n_px = w_us * h_us;

    let grid_idx = target_grid_asset_index(cogs.len(), req.style);
    let native_crs_owned;
    let (eff_bbox, eff_crs) = if req.native_preview {
        let (crs, native_bbox) = cog_native_crs_and_bbox(&cogs[grid_idx])?;
        native_crs_owned = crs;
        (native_bbox, &native_crs_owned)
    } else {
        (req.bbox, req.dst_crs)
    };
    let use_native = req.native_preview
        && (cogs.len() == 1 || crate::bbox::grid::cogs_share_base_grid(cogs));

    let mut vals = Vec::with_capacity(bands_1based.len() * n_px);
    let mut kind = cogzilla_raster::SampleType::Float64;
    let mut first_kind = true;
    for &band_1 in &bands_1based {
        let slot = (band_1 - 1) as usize;
        let cog = &cogs[slot];
        let src_band = slot_band_at(asset_bands, band_1);
        let st = cog.index.full_res().sample_type;
        if first_kind {
            kind = st;
            first_kind = false;
        } else {
            kind = crate::array_type::wider_type(kind, st);
        }
        let plane_bytes = Box::pin(crate::exact_f64::render_exact_f64_array_with_ortho(
            ctx,
            cog,
            &crate::exact_f64::ExactF64RenderRequest {
                bbox: eff_bbox,
                dst_crs: eff_crs,
                native_preview: use_native,
                width: w_u32,
                height: h_u32,
                poly_mask: req.poly_mask,
                bands_1based: &[src_band],
                resample: req.resample,
                nodata_override: req.nodata_override,
                unscale: false,
                out_kind: st,
                return_mask: req.return_mask,
                as_raw_f64: true,
                allow_empty: cogs.len() > 1,
                ortho: req.ortho,
            },
        ))
        .await?;
        if plane_bytes.len() == n_px * 8 {
            for &chunk in plane_bytes.as_chunks::<8>().0 {
                vals.push(f64::from_le_bytes(chunk));
            }
        } else {
            vals.resize(vals.len() + n_px, f64::NAN);
        }
    }

    if req.format == OutputFormat::RawF64 {
        let mut out = bytes::BytesMut::with_capacity(vals.len() * 8);
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        return Ok(Some(out.freeze()));
    }
    Ok(Some(cogzilla_kernel::encode_npy_typed_f64(
        &vals,
        bands_1based.len(),
        h_us,
        w_us,
        kind,
        None,
        req.return_mask,
    )))
}

/// Render a multi-COG bbox request when input COGs do not share the same native grid.
#[cfg_attr(not(all(feature = "stac", feature = "server-compat")), allow(unreachable_pub))]
pub async fn render_mixed_grid_bbox_with_ortho<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
    asset_bands: Option<&[u16]>,
) -> Result<Bytes, TilerError> {
    let BboxRenderRequest {
        bbox,
        dst_crs,
        native_preview,
        width,
        height,
        poly_mask,
        style: bands,
        resample,
        format,
        nodata_override,
        custom_lut,
        color_formula,
        return_mask,
        unscale,
        ortho,
    } = *req;
    let w = (width as usize).clamp(1, 4096);
    let h = (height as usize).clamp(1, 4096);
    if let Some(pm) = poly_mask {
        pm.check_work_budget(w.saturating_mul(h))
            .map_err(|e| TilerError::PayloadTooLarge(e.to_string()))?;
    }

    if let Some(bytes) = try_render_all_cog_dem(
        ctx,
        cogs,
        &BboxRenderRequest {
            bbox,
            dst_crs,
            native_preview,
            width: w as u32,
            height: h as u32,
            poly_mask,
            style: bands,
            resample,
            format,
            nodata_override,
            custom_lut,
            color_formula,
            return_mask,
            unscale,
            ortho,
        },
        asset_bands,
    )
    .await?
    {
        return Ok(bytes);
    }

    if let Some(bytes) = try_render_exact_f64_multi_cog_bbox(ctx, cogs, req, asset_bands).await? {
        return Ok(bytes);
    }

    let grid_idx = target_grid_asset_index(cogs.len(), bands);
    let native_crs_owned;
    let (eff_bbox, eff_crs) = if native_preview && !cogs.is_empty() {
        let (crs, native_bbox) = cog_native_crs_and_bbox(&cogs[grid_idx])?;
        native_crs_owned = crs;
        (native_bbox, &native_crs_owned)
    } else {
        (bbox, dst_crs)
    };

    let needed = collect_needed_bands(bands, cogs.len() as u16)?;

    if let RenderStyle::Pansharpen {
        bands_1based, band_count, params, ms_resample, rescale_min, rescale_max,
    } = bands
    {
        return render_pansharpen_strips(
            ctx,
            cogs,
            &PansharpenStripParams {
                asset_bands,
                eff_bbox,
                eff_crs,
                w,
                h,
                poly_mask,
                bands_1based,
                band_count: *band_count,
                params,
                ms_resample: *ms_resample,
                pan_resample: resample,
                rescale_min: *rescale_min,
                rescale_max: *rescale_max,
                format,
                nodata_override,
                color_formula,
                return_mask,
                unscale,
            },
        )
        .await;
    }

    let sub_unscale = unscale
        && (bands.needs_source_unscale(format)
            || custom_lut.is_some_and(CustomColormap::uses_direct_lookup));
    let mut planes: Vec<(u16, Vec<f32>)> = Vec::with_capacity(needed.len());
    let slot_complex_mode = match bands {
        RenderStyle::Complex { mode, .. } => Some(*mode),
        _ => None,
    };
    let speckle_cfg = match bands {
        RenderStyle::Speckle { algorithm, post, .. } => {
            let filter_alg = if post.is_some() && algorithm.to_db() {
                algorithm.with_to_db(false)
            } else {
                *algorithm
            };
            Some((algorithm.halo_pixels(), filter_alg))
        }
        _ => None,
    };
    let dem_halo = match bands {
        RenderStyle::Dem { algorithm, .. } => {
            let step_x = ((eff_bbox[2] - eff_bbox[0]) / (w.max(1) as f64)).abs().max(1e-12);
            let resolved = algorithm.resolve_for_pixel_size(step_x);
            Some((resolved, resolved.halo_pixels().max(1) as usize))
        }
        _ => None,
    };
    let expr_halo = match bands {
        RenderStyle::ExprVm { .. }
        | RenderStyle::ExprRgb { .. }
        | RenderStyle::ExprMulti { .. } => bands.halo_out_px(),
        _ => 0,
    };
    let spatial_halo = speckle_cfg.map_or(expr_halo, |(h, _)| h);
    let any_halo = spatial_halo.max(dem_halo.map_or(0, |(_, h)| h));
    let halo_poly_keep = (any_halo > 0)
        .then(|| poly_mask.map(|pm| pm.rasterize_all_touched(w, h, eff_bbox, eff_crs)))
        .flatten();

    if let RenderStyle::ComplexCoherence { bands_1based, window, .. } = bands {
        let halo = usize::from(*window) / 2;
        let (pad_bbox, pw, ph) = pad_bbox_for_halo(eff_bbox, w, h, halo);
        let mut comp_pairs = Vec::with_capacity(2);
        for &b1 in bands_1based {
            let src_band = slot_band_at(asset_bands, b1);
            let cog = &cogs[(b1 - 1) as usize];
            let re = sample_cog_slot_plane_mode(
                ctx,
                cog,
                src_band,
                &CogSlotSampleParams {
                    eff_bbox: pad_bbox,
                    eff_crs,
                    w: pw,
                    h: ph,
                    poly_mask: None,
                    resample,
                    nodata_override,
                    return_mask,
                    sub_unscale,
                    ortho,
                    native_preview: false,
                    complex_mode: Some(cogzilla_raster::ComplexMode::Real),
                },
            )
            .await?;
            let im = sample_cog_slot_plane_mode(
                ctx,
                cog,
                src_band,
                &CogSlotSampleParams {
                    eff_bbox: pad_bbox,
                    eff_crs,
                    w: pw,
                    h: ph,
                    poly_mask: None,
                    resample,
                    nodata_override,
                    return_mask,
                    sub_unscale,
                    ortho,
                    native_preview: false,
                    complex_mode: Some(cogzilla_raster::ComplexMode::Imag),
                },
            )
            .await?;
            comp_pairs.push((re, im));
        }
        let mut coh = cogzilla_kernel::eval_coherence_plane(
            &comp_pairs[0].0, &comp_pairs[0].1, &comp_pairs[1].0, &comp_pairs[1].1, w, h, halo,
        );
        if let Some(pm) = poly_mask {
            apply_bool_mask_nan(&mut coh, &pm.rasterize_all_touched(w, h, eff_bbox, eff_crs));
        }
        planes.push((0, coh));
    } else {
        for &b1 in &needed {
            let src_band = slot_band_at(asset_bands, b1);
            let vals = if any_halo > 0 {
                let (pad_bbox, pw, ph) = pad_bbox_for_halo(eff_bbox, w, h, any_halo);
                let padded = sample_cog_slot_plane_mode(
                    ctx,
                    &cogs[(b1 - 1) as usize],
                    src_band,
                    &CogSlotSampleParams {
                        eff_bbox: pad_bbox,
                        eff_crs,
                        w: pw,
                        h: ph,
                        poly_mask: None,
                        resample,
                        nodata_override,
                        return_mask,
                        sub_unscale,
                        ortho,
                        native_preview: false,
                        complex_mode: None,
                    },
                )
                .await?;
                if let Some((_, filter_alg)) = speckle_cfg {
                    let mut filtered =
                        cogzilla_kernel::speckle_filter_plane(&padded, w, h, filter_alg);
                    if let Some(ref keep) = halo_poly_keep {
                        apply_bool_mask_nan(&mut filtered, keep);
                    }
                    filtered
                } else {
                    padded
                }
            } else {
                sample_cog_slot_plane_mode(
                    ctx,
                    &cogs[(b1 - 1) as usize],
                    src_band,
                    &CogSlotSampleParams {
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
                        native_preview: native_preview && cogs.len() == 1,
                        complex_mode: slot_complex_mode,
                    },
                )
                .await?
            };
            planes.push((b1, vals));
        }
    }

    let prog_needs_mask = |p: &ExprProgram| p.used_bands.is_empty() || p.contains_where();
    let mut single_cog_masks: Vec<(usize, Vec<bool>)> = Vec::new();
    let mask_band = RenderStyle::ExprVm {
        prog: ExprProgram::compile("1").map_err(TilerError::BadRequest)?,
        rescale: (0.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    let mut expr_valid_mask: Option<Vec<bool>> = None;
    let mut expr_rgb_masks: [Option<Vec<bool>>; 3] = [None, None, None];
    let mut expr_multi_masks: Vec<Option<Vec<bool>>> = Vec::new();
    let expr_progs: &[ExprProgram] = match bands {
        RenderStyle::ExprVm { prog, .. } => std::slice::from_ref(prog),
        RenderStyle::ExprRgb { progs, .. } => progs.as_slice(),
        RenderStyle::ExprMulti { progs } => progs.as_slice(),
        _ => &[],
    };
    if !expr_progs.is_empty() {
        let mut resolved = Vec::with_capacity(expr_progs.len());
        let fp_params = CogFootprintParams {
            eff_bbox,
            eff_crs,
            w,
            h,
            poly_mask,
            mask_band: &mask_band,
            ortho,
        };
        for prog in expr_progs {
            if prog_needs_mask(prog) {
                resolved.push(Some(
                    resolve_cog_expr_footprint_mask(
                        ctx, cogs, prog, &fp_params, &mut single_cog_masks,
                    )
                    .await?,
                ));
            } else {
                resolved.push(None);
            }
        }
        match bands {
            RenderStyle::ExprVm { .. } => expr_valid_mask = resolved.into_iter().next().flatten(),
            RenderStyle::ExprRgb { .. } => {
                for (dst, src) in expr_rgb_masks.iter_mut().zip(resolved) {
                    *dst = src;
                }
            }
            RenderStyle::ExprMulti { .. } => expr_multi_masks = resolved,
            _ => {}
        }
    }

    evaluate_and_encode_mixed_planes(
        ctx,
        &planes,
        bands,
        &MixedPlanesEncodeParams {
            dem_halo,
            halo_poly_keep: halo_poly_keep.as_deref(),
            expr_halo,
            expr_progs,
            expr_valid_mask: expr_valid_mask.as_deref(),
            expr_rgb_masks: &expr_rgb_masks,
            expr_multi_masks: &expr_multi_masks,
            eff_bbox,
            eff_crs,
            w,
            h,
            format,
            custom_lut,
            color_formula,
            return_mask,
        },
    )
}
