//! Float (`RawF32` / `Npy`) and visual (`PNG` / `WebP` / `JPEG` / `RawRgba`) encoders for
//! multi-asset rendering, preserving TiTiler's `MapAfterFormula` (`color_formula` before colormap),
//! `255.0 / (hi - lo)` `CustomColormapLookup::lookup`, and `wrap_raw_f32_as_npy_with_mask`.

use std::sync::atomic::Ordering;

use crate::shims::ExprProgram;
use bytes::Bytes;
use cogzilla_codec::AlignedF32Slab;
use cogzilla_kernel::{ColorFormula, CustomColormapLookup, OutputFormat};

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::encode::encode_rgba_output;
use crate::error::TilerError;
use crate::plan::RenderStyle;

use super::dem::DemOutput;
use super::{inv3, wrap_raw_or_npy};

/// Shared derived planes and masks passed to the raw/npy and visual encoders.
pub(super) struct EvaluatedPlanes<'a> {
    pub planes: &'a [(u16, Vec<f32>)],
    pub dem: &'a DemOutput,
    pub terrain_math: Option<&'a [f32]>,
    pub speckle_outputs: Option<&'a [Vec<f32>]>,
    pub custom_expr_halo_outs: Option<&'a [Vec<f32>]>,
    pub expr_valid_mask: Option<&'a [bool]>,
    pub expr_rgb_masks: &'a [Option<Vec<bool>>; 3],
    pub expr_multi_masks: &'a [Option<Vec<bool>>],
}

impl<'a> EvaluatedPlanes<'a> {
    #[inline]
    fn get_plane(&self, b1: u16) -> &'a [f32] {
        self.planes
            .iter()
            .find(|(k, _)| *k == b1)
            .map(|(_, v)| v.as_slice())
            .unwrap_or(&[])
    }

    #[inline]
    fn terrain_plane(&self, b1: u16) -> &'a [f32] {
        self.terrain_math.unwrap_or_else(|| self.get_plane(b1))
    }
}

fn write_rgb_f32_iter(dst: &mut [f32], npix: usize, mut f: impl FnMut(usize) -> [f32; 3]) {
    let (r_dst, rest) = dst.split_at_mut(npix);
    let (g_dst, b_dst) = rest.split_at_mut(npix);
    for i in 0..npix {
        let [r, g, b] = f(i);
        r_dst[i] = r;
        g_dst[i] = g;
        b_dst[i] = b;
    }
}

fn write_expr_plane(
    dst: &mut [f32],
    ev: &EvaluatedPlanes<'_>,
    prog: &ExprProgram,
    mask: Option<&[bool]>,
    npix: usize,
) {
    let p_refs: Vec<&[f32]> = prog.used_bands.iter().map(|&b| ev.get_plane(b)).collect();
    let mut vals = [0.0f32; 16];
    let k = p_refs.len().min(16);
    for (i, out_v) in dst[..npix].iter_mut().enumerate() {
        if mask.is_some_and(|m| !m[i]) {
            *out_v = f32::NAN;
            continue;
        }
        for j in 0..k {
            vals[j] = p_refs[j][i];
        }
        *out_v = prog.eval(&vals[..k]);
    }
}

/// Evaluate `bands` from pre-sampled mixed-grid planes directly into a contiguous `(C, H, W)`
/// [`AlignedF32Slab`], returning `(slab, output_bands)`.
pub(super) fn encode_f32_slab<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    bands: &RenderStyle,
    ev: &EvaluatedPlanes<'_>,
    w: usize,
    h: usize,
    return_mask: bool,
) -> Result<(AlignedF32Slab, usize), TilerError> {
    let npix = w * h;
    match bands {
        RenderStyle::SingleBand { band_1based, .. } | RenderStyle::Complex { band_1based, .. } => {
            let mut slab = AlignedF32Slab::new_uninit(npix);
            slab.as_mut_slice()
                .copy_from_slice(&ev.get_plane(*band_1based)[..npix]);
            Ok((slab, 1))
        }
        RenderStyle::Dem { band_1based, .. } => match ev.dem {
            DemOutput::ShadedRgba(srgba) => {
                let mut slab = AlignedF32Slab::new_uninit(3 * npix);
                write_rgb_f32_iter(slab.as_mut_slice(), npix, |i| {
                    if srgba[i * 4 + 3] == 0 {
                        [f32::NAN; 3]
                    } else {
                        [
                            f32::from(srgba[i * 4]),
                            f32::from(srgba[i * 4 + 1]),
                            f32::from(srgba[i * 4 + 2]),
                        ]
                    }
                });
                Ok((slab, 3))
            }
            DemOutput::Scalar(_) | DemOutput::None => {
                let p = match ev.dem {
                    DemOutput::Scalar(derived) => derived.as_slice(),
                    _ => ev.get_plane(*band_1based),
                };
                let mut slab = AlignedF32Slab::new_uninit(npix);
                slab.as_mut_slice().copy_from_slice(&p[..npix]);
                Ok((slab, 1))
            }
        },
        RenderStyle::Terrain {
            band_1based,
            algorithm,
            ..
        } => {
            let p = ev.terrain_plane(*band_1based);
            let missing = cogzilla_kernel::terrain_missing_planes(*algorithm);
            let mut slab = AlignedF32Slab::new_uninit(3 * npix);
            write_rgb_f32_iter(slab.as_mut_slice(), npix, |i| {
                cogzilla_kernel::terrain_sample_f32(*algorithm, p[i], 255, missing)
            });
            Ok((slab, 3))
        }
        RenderStyle::Rgb { bands_1based, .. } => {
            let mut slab = AlignedF32Slab::new_uninit(3 * npix);
            let dst = slab.as_mut_slice();
            for (c, &b) in bands_1based.iter().enumerate() {
                dst[c * npix..(c + 1) * npix].copy_from_slice(&ev.get_plane(b)[..npix]);
            }
            Ok((slab, 3))
        }
        RenderStyle::Spectral {
            bands_1based, expr, ..
        } => {
            let nb = expr.required_bands();
            let planes: Vec<&[f32]> = bands_1based[..nb]
                .iter()
                .map(|&b| ev.get_plane(b))
                .collect();
            let mut slab = AlignedF32Slab::new_uninit(npix);
            let dst = slab.as_mut_slice();
            let mut vals = [0.0f32; 4];
            for (i, out_v) in dst.iter_mut().enumerate() {
                let mut nan = false;
                for j in 0..nb {
                    let v = planes[j][i];
                    if v.is_nan() {
                        nan = true;
                        break;
                    }
                    vals[j] = v;
                }
                *out_v = if nan {
                    f32::NAN
                } else {
                    expr.eval_slice(&vals[..nb])
                };
            }
            Ok((slab, 1))
        }
        RenderStyle::LuptonRgb {
            bands_1based,
            params,
        } => {
            let (p0, p1, p2) = (
                ev.get_plane(bands_1based[0]),
                ev.get_plane(bands_1based[1]),
                ev.get_plane(bands_1based[2]),
            );
            if let Some(gpu) = ctx.gpu.as_deref()
                && let Some(raw) =
                    gpu.try_eval_lupton_rgb_planes(&crate::gpu_types::LuptonPlanesRequest {
                        planes: [p0, p1, p2],
                        w,
                        h,
                        params,
                        format: OutputFormat::RawF32,
                        color_formula: None,
                        return_mask,
                    })
            {
                ctx.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                return Ok((crate::cog_reader::raw_f32_bytes_to_slab(&raw, 3, npix)?, 3));
            }
            let mut slab = AlignedF32Slab::new_uninit(3 * npix);
            write_rgb_f32_iter(slab.as_mut_slice(), npix, |i| {
                let (r, g, b) = (p0[i], p1[i], p2[i]);
                if !r.is_finite() && !g.is_finite() && !b.is_finite() {
                    [f32::NAN; 3]
                } else {
                    cogzilla_kernel::lupton_rgb_f32(
                        if r.is_finite() { r } else { 0.0 },
                        if g.is_finite() { g } else { 0.0 },
                        if b.is_finite() { b } else { 0.0 },
                        params,
                    )
                }
            });
            Ok((slab, 3))
        }
        RenderStyle::SarRgb { bands_1based, .. } => {
            let (p0, p1) = (ev.get_plane(bands_1based[0]), ev.get_plane(bands_1based[1]));
            let mut slab = AlignedF32Slab::new_uninit(3 * npix);
            write_rgb_f32_iter(slab.as_mut_slice(), npix, |i| {
                let vv = cogzilla_kernel::fast_db_from_power(p0[i]);
                let vh = cogzilla_kernel::fast_db_from_power(p1[i]);
                [vv, vh, vv - vh]
            });
            Ok((slab, 3))
        }
        RenderStyle::ExprVm { prog, .. } => {
            let mut slab = AlignedF32Slab::new_uninit(npix);
            if let Some(outs) = ev.custom_expr_halo_outs {
                slab.as_mut_slice().copy_from_slice(&outs[0][..npix]);
            } else {
                write_expr_plane(slab.as_mut_slice(), ev, prog, ev.expr_valid_mask, npix);
            }
            Ok((slab, 1))
        }
        RenderStyle::ExprRgb { progs, .. } => {
            let mut slab = AlignedF32Slab::new_uninit(3 * npix);
            let dst = slab.as_mut_slice();
            if let Some(outs) = ev.custom_expr_halo_outs {
                for (c, ch_plane) in outs.iter().enumerate() {
                    dst[c * npix..(c + 1) * npix].copy_from_slice(&ch_plane[..npix]);
                }
            } else {
                for (c_idx, prog) in progs.iter().enumerate() {
                    write_expr_plane(
                        &mut dst[c_idx * npix..(c_idx + 1) * npix],
                        ev,
                        prog,
                        ev.expr_rgb_masks[c_idx].as_deref(),
                        npix,
                    );
                }
            }
            Ok((slab, 3))
        }
        RenderStyle::ExprMulti { progs } => {
            if let Some(outs) = ev.custom_expr_halo_outs {
                let mut slab = AlignedF32Slab::new_uninit(outs.len() * npix);
                let dst = slab.as_mut_slice();
                for (c, p_plane) in outs.iter().enumerate() {
                    dst[c * npix..(c + 1) * npix].copy_from_slice(&p_plane[..npix]);
                }
                Ok((slab, outs.len().max(1)))
            } else {
                let mut slab = AlignedF32Slab::new_uninit(progs.len() * npix);
                let dst = slab.as_mut_slice();
                for (p_idx, prog) in progs.iter().enumerate() {
                    let mask = ev.expr_multi_masks.get(p_idx).and_then(|m| m.as_deref());
                    write_expr_plane(
                        &mut dst[p_idx * npix..(p_idx + 1) * npix],
                        ev,
                        prog,
                        mask,
                        npix,
                    );
                }
                Ok((slab, progs.len().max(1)))
            }
        }
        RenderStyle::MultiBand { bands_1based } => {
            let mut slab = AlignedF32Slab::new_uninit(bands_1based.len() * npix);
            let dst = slab.as_mut_slice();
            for (c, &b1) in bands_1based.iter().enumerate() {
                dst[c * npix..(c + 1) * npix].copy_from_slice(&ev.get_plane(b1)[..npix]);
            }
            Ok((slab, bands_1based.len().max(1)))
        }
        RenderStyle::Speckle { .. } => {
            let outs = ev.speckle_outputs.unwrap_or(&[]);
            let mut slab = AlignedF32Slab::new_uninit(outs.len() * npix);
            let dst = slab.as_mut_slice();
            for (c, plane) in outs.iter().enumerate() {
                dst[c * npix..(c + 1) * npix].copy_from_slice(&plane[..npix]);
            }
            Ok((slab, outs.len().max(1)))
        }
        RenderStyle::ComplexCoherence { .. } => {
            let p = ev
                .speckle_outputs
                .and_then(|s| s.first())
                .map(|p| &p[..npix])
                .unwrap_or(&[]);
            let mut slab = AlignedF32Slab::new_uninit(p.len());
            slab.as_mut_slice().copy_from_slice(p);
            Ok((slab, 1))
        }
        RenderStyle::Pansharpen { .. } | RenderStyle::Vector { .. } => {
            unreachable!("handled by render_pansharpen_strips / vector pipeline")
        }
    }
}

/// Encode `OutputFormat::RawF32` or `OutputFormat::Npy` (using `wrap_raw_f32_as_npy_with_mask`
/// to preserve the TiTiler mask plane when `return_mask` is true).
pub(super) fn encode_raw_or_npy<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    bands: &RenderStyle,
    ev: &EvaluatedPlanes<'_>,
    w: usize,
    h: usize,
    format: OutputFormat,
    return_mask: bool,
) -> Result<Bytes, TilerError> {
    let (slab, nb) = encode_f32_slab(ctx, bands, ev, w, h, return_mask)?;
    let raw = crate::bbox::cpu_render::f32_slab_to_le_bytes(&slab);
    wrap_raw_or_npy(raw, nb, w, h, format, return_mask)
}

fn paint_rgb_planes(
    rgba: &mut [u8],
    planes: [&[f32]; 3],
    rmin: [f32; 3],
    rmax: [f32; 3],
    npix: usize,
    require_all_valid: bool,
) {
    let inv = inv3(rmin, rmax);
    for i in 0..npix {
        let ch = [planes[0][i], planes[1][i], planes[2][i]];
        let valid = if require_all_valid {
            !(ch[0].is_nan() || ch[1].is_nan() || ch[2].is_nan())
        } else {
            !(ch[0].is_nan() && ch[1].is_nan() && ch[2].is_nan())
        };
        if valid {
            for c in 0..3 {
                let v = if ch[c].is_nan() { 0.0 } else { ch[c] };
                rgba[i * 4 + c] = ((v - rmin[c]) * inv[c]).clamp(0.0, 255.0) as u8;
            }
            rgba[i * 4 + 3] = 255;
        }
    }
}

pub(super) struct VisualEncodeParams<'a> {
    pub w: usize,
    pub h: usize,
    pub format: OutputFormat,
    pub custom_lut: Option<&'a CustomColormapLookup>,
    pub color_formula: Option<&'a ColorFormula>,
    pub return_mask: bool,
}

/// Encode visual RGBA formats (`Png`, `Webp`, `Jpeg`, `RawRgba`), applying `MapAfterFormula`
/// (`color_formula` before colormap) for single-band requests and `255.0 / (hi - lo)` scaling.
pub(super) fn encode_visual_rgba<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    bands: &RenderStyle,
    ev: &EvaluatedPlanes<'_>,
    params: &VisualEncodeParams<'_>,
) -> Result<Bytes, TilerError> {
    let VisualEncodeParams {
        w,
        h,
        format,
        custom_lut,
        color_formula,
        return_mask,
    } = *params;
    let npix = w * h;
    let colorizer_for = |rescale, colormap| {
        cogzilla_kernel::ScalarColorizer::new(rescale, colormap, custom_lut, color_formula)
    };

    let mut rgba = vec![0u8; npix * 4];
    let mut formula_applied = false;
    match bands {
        RenderStyle::SingleBand {
            band_1based,
            rescale,
            colormap,
        }
        | RenderStyle::Complex {
            band_1based,
            rescale,
            colormap,
            ..
        } => {
            colorizer_for(*rescale, *colormap).colorize_into(&mut rgba, ev.get_plane(*band_1based));
            formula_applied = true;
        }
        RenderStyle::ComplexCoherence {
            rescale, colormap, ..
        } => {
            let p = ev
                .speckle_outputs
                .and_then(|s| s.first())
                .map(|p| &p[..npix])
                .unwrap_or(&[]);
            colorizer_for(*rescale, *colormap).colorize_into(&mut rgba, p);
            formula_applied = true;
        }
        RenderStyle::Dem {
            band_1based,
            rescale,
            colormap,
            ..
        } => match ev.dem {
            DemOutput::ShadedRgba(srgba) => rgba.copy_from_slice(srgba),
            DemOutput::Scalar(_) | DemOutput::None => {
                let p = match ev.dem {
                    DemOutput::Scalar(derived) => derived.as_slice(),
                    _ => ev.get_plane(*band_1based),
                };
                colorizer_for(*rescale, *colormap).colorize_into(&mut rgba, p);
                formula_applied = true;
            }
        },
        RenderStyle::Rgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let planes = [
                ev.get_plane(bands_1based[0]),
                ev.get_plane(bands_1based[1]),
                ev.get_plane(bands_1based[2]),
            ];
            paint_rgb_planes(&mut rgba, planes, *rescale_min, *rescale_max, npix, false);
        }
        RenderStyle::Terrain {
            band_1based,
            algorithm,
            ..
        } => {
            // Defer nodata_height fill until after `color_formula` so formulas cannot corrupt
            // packed nodata elevations.
            let missing = if color_formula.is_some() {
                [0; 4]
            } else {
                cogzilla_kernel::terrain_missing_rgba(*algorithm)
            };
            cogzilla_kernel::write_terrain_plane_rgba(
                &mut rgba,
                ev.terrain_plane(*band_1based),
                None,
                *algorithm,
                missing,
            );
        }
        RenderStyle::Spectral {
            bands_1based,
            expr,
            rescale,
            colormap,
        } => {
            let nb = expr.required_bands();
            let planes: Vec<&[f32]> = bands_1based[..nb]
                .iter()
                .map(|&b| ev.get_plane(b))
                .collect();
            let colorizer = colorizer_for(*rescale, *colormap);
            let mut vals = [0.0f32; 4];
            for i in 0..npix {
                let mut nan = false;
                for j in 0..nb {
                    let v = planes[j][i];
                    if v.is_nan() {
                        nan = true;
                        break;
                    }
                    vals[j] = v;
                }
                if !nan {
                    let out_v = expr.eval_slice(&vals[..nb]);
                    rgba[i * 4..i * 4 + 4].copy_from_slice(&colorizer.rgba(out_v));
                }
            }
            formula_applied = true;
        }
        RenderStyle::LuptonRgb {
            bands_1based,
            params,
        } => {
            let (p0, p1, p2) = (
                ev.get_plane(bands_1based[0]),
                ev.get_plane(bands_1based[1]),
                ev.get_plane(bands_1based[2]),
            );
            if custom_lut.is_none()
                && let Some(gpu) = ctx.gpu.as_deref()
                && let Some(bytes) =
                    gpu.try_eval_lupton_rgb_planes(&crate::gpu_types::LuptonPlanesRequest {
                        planes: [p0, p1, p2],
                        w,
                        h,
                        params,
                        format,
                        color_formula,
                        return_mask,
                    })
            {
                ctx.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                return Ok(bytes);
            }
            for i in 0..npix {
                let (r, g, b) = (p0[i], p1[i], p2[i]);
                if r.is_finite() || g.is_finite() || b.is_finite() {
                    let [ru, gu, bu] = cogzilla_kernel::lupton_rgb_u8(
                        if r.is_finite() { r } else { 0.0 },
                        if g.is_finite() { g } else { 0.0 },
                        if b.is_finite() { b } else { 0.0 },
                        params,
                    );
                    rgba[i * 4..i * 4 + 4].copy_from_slice(&[ru, gu, bu, 255]);
                }
            }
        }
        RenderStyle::SarRgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let (p0, p1) = (ev.get_plane(bands_1based[0]), ev.get_plane(bands_1based[1]));
            let inv = inv3(*rescale_min, *rescale_max);
            for i in 0..npix {
                let vv = cogzilla_kernel::fast_db_from_power(p0[i]);
                let vh = cogzilla_kernel::fast_db_from_power(p1[i]);
                if !vv.is_nan() && !vh.is_nan() {
                    rgba[i * 4] = ((vv - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 1] = ((vh - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 2] =
                        (((vv - vh) - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 3] = 255;
                }
            }
        }
        RenderStyle::ExprVm {
            prog,
            rescale,
            colormap,
        } => {
            let colorizer = colorizer_for(*rescale, *colormap);
            if let Some(outs) = ev.custom_expr_halo_outs {
                colorizer.colorize_into(&mut rgba, &outs[0][..npix]);
            } else {
                let p_refs: Vec<&[f32]> =
                    prog.used_bands.iter().map(|&b| ev.get_plane(b)).collect();
                let mut vals = [0.0f32; 16];
                let k = p_refs.len().min(16);
                for i in 0..npix {
                    if ev.expr_valid_mask.is_some_and(|m| !m[i]) {
                        continue;
                    }
                    for j in 0..k {
                        vals[j] = p_refs[j][i];
                    }
                    let out_v = prog.eval(&vals[..k]);
                    rgba[i * 4..i * 4 + 4].copy_from_slice(&colorizer.rgba(out_v));
                }
            }
            formula_applied = true;
        }
        RenderStyle::ExprRgb {
            progs,
            rescale_min,
            rescale_max,
        } => {
            if let Some(outs) = ev.custom_expr_halo_outs {
                paint_rgb_planes(
                    &mut rgba,
                    [&outs[0], &outs[1], &outs[2]],
                    *rescale_min,
                    *rescale_max,
                    npix,
                    true,
                );
            } else {
                let inv = inv3(*rescale_min, *rescale_max);
                let p_refs: [Vec<&[f32]>; 3] = std::array::from_fn(|c| {
                    progs[c]
                        .used_bands
                        .iter()
                        .map(|&b| ev.get_plane(b))
                        .collect()
                });
                let mut vals = [0.0f32; 16];
                for i in 0..npix {
                    let mut ch = [f32::NAN; 3];
                    for c in 0..3 {
                        if ev.expr_rgb_masks[c].as_ref().is_some_and(|m| !m[i]) {
                            ch[c] = f32::NAN;
                            break;
                        }
                        let k = p_refs[c].len().min(16);
                        for j in 0..k {
                            vals[j] = p_refs[c][j][i];
                        }
                        ch[c] = progs[c].eval(&vals[..k]);
                    }
                    if !(ch[0].is_nan() || ch[1].is_nan() || ch[2].is_nan()) {
                        for c in 0..3 {
                            rgba[i * 4 + c] =
                                ((ch[c] - rescale_min[c]) * inv[c]).clamp(0.0, 255.0) as u8;
                        }
                        rgba[i * 4 + 3] = 255;
                    }
                }
            }
        }
        RenderStyle::ExprMulti { progs } => {
            return Err(TilerError::BadRequest(format!(
                "unsupported expression count {} for visual image output (expected 1 or 3; use .tif, .npy, or .f32)",
                progs.len()
            )));
        }
        RenderStyle::MultiBand { bands_1based } => {
            return Err(TilerError::BadRequest(format!(
                "unsupported bidx count {} for visual image output (expected 1 or 3 bands; use .tif, .npy, or .f32)",
                bands_1based.len()
            )));
        }
        RenderStyle::Speckle {
            rescale_min,
            rescale_max,
            colormap,
            ..
        } => {
            let outs = ev.speckle_outputs.unwrap_or(&[]);
            if outs.len() == 1 {
                colorizer_for((rescale_min[0], rescale_max[0]), *colormap)
                    .colorize_into(&mut rgba, &outs[0][..npix]);
                formula_applied = true;
            } else if outs.len() >= 3 {
                paint_rgb_planes(
                    &mut rgba,
                    [&outs[0], &outs[1], &outs[2]],
                    *rescale_min,
                    *rescale_max,
                    npix,
                    false,
                );
            } else {
                return Err(TilerError::BadRequest(format!(
                    "unsupported band count {} for visual speckle image output (expected 1 or 3; use expression=sar_rgb, .tif, or .npy)",
                    outs.len()
                )));
            }
        }
        RenderStyle::Pansharpen { .. } | RenderStyle::Vector { .. } => {
            unreachable!("handled by render_pansharpen_strips / vector pipeline")
        }
    }
    if !formula_applied && let Some(cf) = color_formula {
        cf.apply_rgba(
            rgba.as_chunks_mut::<4>().0,
            cogzilla_kernel::color_formula::Transparent::Skip,
        );
        if let Some(fill) = bands.terrain_nodata_fill() {
            crate::encode::fill_clear_pixels(&mut rgba, fill);
        }
    }
    Ok(encode_rgba_output(w, h, &rgba, format, return_mask))
}

#[cfg(test)]
mod tests;
