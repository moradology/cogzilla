//! Float (`RawF32` / `Npy`) and visual (`PNG` / `WebP` / `JPEG` / `RawRgba`) encoders for
//! multi-asset rendering, preserving TiTiler's `MapAfterFormula` (`color_formula` before colormap),
//! `255.0 / (hi - lo)` `CustomColormap::lookup`, and `wrap_raw_f32_as_npy_with_mask`.

use std::sync::atomic::Ordering;

use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_kernel::{ColorFormula, ColormapName, CustomColormap, ExprProgram, OutputFormat};

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::plan::RenderStyle;
use crate::encode::encode_rgba_output;
use crate::error::TilerError;

use super::{inv3, wrap_raw_or_npy};

/// Shared derived planes and masks passed to the raw/npy and visual encoders.
pub(super) struct EvaluatedPlanes<'a> {
    pub planes: &'a [(u16, Vec<f32>)],
    pub dem_derived: Option<&'a [f32]>,
    pub dem_shaded_rgba: Option<&'a [u8]>,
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

#[inline]
fn put_f32_slice(out: &mut BytesMut, vals: &[f32]) {
    for &v in vals {
        out.put_slice(&v.to_le_bytes());
    }
}

fn put_rgb_f32_iter(out: &mut BytesMut, npix: usize, mut f: impl FnMut(usize) -> [f32; 3]) {
    let mut g_p = Vec::with_capacity(npix * 4);
    let mut b_p = Vec::with_capacity(npix * 4);
    for i in 0..npix {
        let [r, g, b] = f(i);
        out.put_slice(&r.to_le_bytes());
        g_p.extend_from_slice(&g.to_le_bytes());
        b_p.extend_from_slice(&b.to_le_bytes());
    }
    out.put_slice(&g_p);
    out.put_slice(&b_p);
}

fn put_expr_plane_bytes(
    out: &mut BytesMut,
    ev: &EvaluatedPlanes<'_>,
    prog: &ExprProgram,
    mask: Option<&[bool]>,
    npix: usize,
) {
    let p_refs: Vec<&[f32]> = prog.used_bands.iter().map(|&b| ev.get_plane(b)).collect();
    let mut vals = [0.0f32; 16];
    let k = p_refs.len().min(16);
    for i in 0..npix {
        if mask.is_some_and(|m| !m[i]) {
            out.put_slice(&f32::NAN.to_le_bytes());
            continue;
        }
        for j in 0..k {
            vals[j] = p_refs[j][i];
        }
        out.put_slice(&prog.eval(&vals[..k]).to_le_bytes());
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
    let npix = w * h;
    let mut out = BytesMut::with_capacity(npix * 4);
    let nb: usize = match bands {
        RenderStyle::SingleBand { band_1based, .. } | RenderStyle::Complex { band_1based, .. } => {
            put_f32_slice(&mut out, ev.get_plane(*band_1based));
            1
        }
        RenderStyle::Dem { band_1based, .. } => {
            if let Some(srgba) = ev.dem_shaded_rgba {
                put_rgb_f32_iter(&mut out, npix, |i| {
                    if srgba[i * 4 + 3] == 0 {
                        [f32::NAN; 3]
                    } else {
                        [f32::from(srgba[i * 4]), f32::from(srgba[i * 4 + 1]), f32::from(srgba[i * 4 + 2])]
                    }
                });
                3
            } else {
                put_f32_slice(&mut out, ev.dem_derived.unwrap_or_else(|| ev.get_plane(*band_1based)));
                1
            }
        }
        RenderStyle::Terrain { band_1based, algorithm, .. } => {
            let p = ev.terrain_plane(*band_1based);
            let missing = cogzilla_kernel::terrain_missing_planes(*algorithm);
            put_rgb_f32_iter(&mut out, npix, |i| {
                if p[i].is_nan() {
                    missing
                } else {
                    let [r, g, b] = cogzilla_kernel::encode_terrain_pixel(*algorithm, p[i]);
                    [r as f32, g as f32, b as f32]
                }
            });
            3
        }
        RenderStyle::Rgb { bands_1based, .. } => {
            for &b in bands_1based {
                put_f32_slice(&mut out, ev.get_plane(b));
            }
            3
        }
        RenderStyle::Spectral { bands_1based, expr, .. } => {
            let nb = expr.required_bands();
            let planes: Vec<&[f32]> = bands_1based[..nb].iter().map(|&b| ev.get_plane(b)).collect();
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
                let out_v = if nan { f32::NAN } else { expr.eval_slice(&vals[..nb]) };
                out.put_slice(&out_v.to_le_bytes());
            }
            1
        }
        RenderStyle::LuptonRgb { bands_1based, params } => {
            let (p0, p1, p2) = (
                ev.get_plane(bands_1based[0]),
                ev.get_plane(bands_1based[1]),
                ev.get_plane(bands_1based[2]),
            );
            if let Some(gpu) = ctx.gpu.as_deref()
                && let Some(raw) = gpu.try_eval_lupton_rgb_planes(&crate::gpu_types::LuptonPlanesRequest {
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
                return Ok(wrap_raw_or_npy(raw, 3, w, h, format, return_mask));
            }
            put_rgb_f32_iter(&mut out, npix, |i| {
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
            3
        }
        RenderStyle::SarRgb { bands_1based, .. } => {
            let (p0, p1) = (ev.get_plane(bands_1based[0]), ev.get_plane(bands_1based[1]));
            put_rgb_f32_iter(&mut out, npix, |i| {
                let vv = cogzilla_kernel::fast_db_from_power(p0[i]);
                let vh = cogzilla_kernel::fast_db_from_power(p1[i]);
                [vv, vh, vv - vh]
            });
            3
        }
        RenderStyle::ExprVm { prog, .. } => {
            if let Some(outs) = ev.custom_expr_halo_outs {
                put_f32_slice(&mut out, &outs[0][..npix]);
            } else {
                put_expr_plane_bytes(&mut out, ev, prog, ev.expr_valid_mask, npix);
            }
            1
        }
        RenderStyle::ExprRgb { progs, .. } => {
            if let Some(outs) = ev.custom_expr_halo_outs {
                for ch_plane in outs {
                    put_f32_slice(&mut out, &ch_plane[..npix]);
                }
            } else {
                for (c_idx, prog) in progs.iter().enumerate() {
                    put_expr_plane_bytes(&mut out, ev, prog, ev.expr_rgb_masks[c_idx].as_deref(), npix);
                }
            }
            3
        }
        RenderStyle::ExprMulti { progs } => {
            if let Some(outs) = ev.custom_expr_halo_outs {
                for p_plane in outs {
                    put_f32_slice(&mut out, &p_plane[..npix]);
                }
            } else {
                for (p_idx, prog) in progs.iter().enumerate() {
                    let mask = ev.expr_multi_masks.get(p_idx).and_then(|m| m.as_deref());
                    put_expr_plane_bytes(&mut out, ev, prog, mask, npix);
                }
            }
            progs.len().max(1)
        }
        RenderStyle::MultiBand { bands_1based } => {
            for &b1 in bands_1based {
                put_f32_slice(&mut out, ev.get_plane(b1));
            }
            bands_1based.len().max(1)
        }
        RenderStyle::Speckle { .. } => {
            let outs = ev.speckle_outputs.unwrap_or(&[]);
            for plane in outs {
                put_f32_slice(&mut out, &plane[..npix]);
            }
            outs.len().max(1)
        }
        RenderStyle::ComplexCoherence { .. } => {
            let p = ev.speckle_outputs.and_then(|s| s.first()).map(|p| &p[..npix]).unwrap_or(&[]);
            put_f32_slice(&mut out, p);
            1
        }
        RenderStyle::Pansharpen { .. } | RenderStyle::Vector { .. } => unreachable!("handled by render_pansharpen_strips / vector pipeline"),
    };
    Ok(wrap_raw_or_npy(out.freeze(), nb, w, h, format, return_mask))
}

fn paint_single_plane(
    rgba: &mut [u8],
    plane: &[f32],
    rmin: f32,
    rmax: f32,
    colormap: ColormapName,
    map_color: &impl Fn(f32, f32, f32, ColormapName) -> [u8; 4],
) {
    let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rmin, rmax);
    for (i, &v) in plane.iter().enumerate() {
        if !v.is_nan() {
            rgba[i * 4..i * 4 + 4].copy_from_slice(&map_color(v, rmin, inv, colormap));
        }
    }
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
    pub custom_lut: Option<&'a CustomColormap>,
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
    let cf_single_lut: Option<[u8; 256]> = if custom_lut.is_none()
        && matches!(
            bands,
            RenderStyle::SingleBand { .. }
                | RenderStyle::Complex { .. }
                | RenderStyle::ComplexCoherence { .. }
                | RenderStyle::Dem { .. }
                | RenderStyle::ExprVm { .. }
                | RenderStyle::Spectral { .. }
                | RenderStyle::Speckle { .. }
        )
    {
        color_formula.map(|cf| {
            let mut t = [0u8; 256];
            for i in 0..256 {
                let mut px = [i as u8, i as u8, i as u8, 255];
                cf.apply_buffer_in_place(&mut px, 4);
                t[i] = px[0];
            }
            t
        })
    } else {
        None
    };

    let map_color = |v: f32, rmin: f32, inv: f32, default_cmap: ColormapName| -> [u8; 4] {
        if let Some(cmap) = custom_lut {
            cmap.lookup(v, rmin, inv)
        } else {
            let mut idx = ((v - rmin) * inv).clamp(0.0, 255.0) as usize;
            if let Some(ref cf_lut) = cf_single_lut {
                idx = cf_lut[idx] as usize;
            }
            let [r, g, b] = default_cmap.lut().rgb[idx];
            [r, g, b, 255]
        }
    };

    let mut rgba = vec![0u8; npix * 4];
    match bands {
        RenderStyle::SingleBand { band_1based, rescale: (rmin, rmax), colormap }
        | RenderStyle::Complex { band_1based, rescale: (rmin, rmax), colormap, .. } => {
            paint_single_plane(&mut rgba, ev.get_plane(*band_1based), *rmin, *rmax, *colormap, &map_color);
        }
        RenderStyle::ComplexCoherence { rescale: (rmin, rmax), colormap, .. } => {
            let p = ev.speckle_outputs.and_then(|s| s.first()).map(|p| &p[..npix]).unwrap_or(&[]);
            paint_single_plane(&mut rgba, p, *rmin, *rmax, *colormap, &map_color);
        }
        RenderStyle::Dem { band_1based, rescale: (rmin, rmax), colormap, .. } => {
            if let Some(srgba) = ev.dem_shaded_rgba {
                rgba.copy_from_slice(srgba);
            } else {
                let p = ev.dem_derived.unwrap_or_else(|| ev.get_plane(*band_1based));
                paint_single_plane(&mut rgba, p, *rmin, *rmax, *colormap, &map_color);
            }
        }
        RenderStyle::Rgb { bands_1based, rescale_min, rescale_max } => {
            let planes = [
                ev.get_plane(bands_1based[0]),
                ev.get_plane(bands_1based[1]),
                ev.get_plane(bands_1based[2]),
            ];
            paint_rgb_planes(&mut rgba, planes, *rescale_min, *rescale_max, npix, false);
        }
        RenderStyle::Terrain { band_1based, algorithm, .. } => {
            for (i, &v) in ev.terrain_plane(*band_1based).iter().enumerate() {
                if !v.is_nan() {
                    let [r, g, b] = cogzilla_kernel::encode_terrain_pixel(*algorithm, v);
                    rgba[i * 4..i * 4 + 4].copy_from_slice(&[r, g, b, 255]);
                }
            }
            // A `nodata_height` is written as data where there was no sample.
            if let Some(fill) = bands.terrain_nodata_fill() {
                crate::encode::fill_clear_pixels(&mut rgba, fill);
            }
        }
        RenderStyle::Spectral { bands_1based, expr, rescale, colormap } => {
            let nb = expr.required_bands();
            let planes: Vec<&[f32]> = bands_1based[..nb].iter().map(|&b| ev.get_plane(b)).collect();
            let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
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
                    if !out_v.is_nan() {
                        rgba[i * 4..i * 4 + 4]
                            .copy_from_slice(&map_color(out_v, rescale.0, inv, *colormap));
                    }
                }
            }
        }
        RenderStyle::LuptonRgb { bands_1based, params } => {
            let (p0, p1, p2) = (
                ev.get_plane(bands_1based[0]),
                ev.get_plane(bands_1based[1]),
                ev.get_plane(bands_1based[2]),
            );
            if custom_lut.is_none()
                && let Some(gpu) = ctx.gpu.as_deref()
                && let Some(bytes) = gpu.try_eval_lupton_rgb_planes(&crate::gpu_types::LuptonPlanesRequest {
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
        RenderStyle::SarRgb { bands_1based, rescale_min, rescale_max } => {
            let (p0, p1) = (ev.get_plane(bands_1based[0]), ev.get_plane(bands_1based[1]));
            let inv = inv3(*rescale_min, *rescale_max);
            for i in 0..npix {
                let vv = cogzilla_kernel::fast_db_from_power(p0[i]);
                let vh = cogzilla_kernel::fast_db_from_power(p1[i]);
                if !vv.is_nan() && !vh.is_nan() {
                    rgba[i * 4] = ((vv - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 1] = ((vh - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 2] = (((vv - vh) - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 3] = 255;
                }
            }
        }
        RenderStyle::ExprVm { prog, rescale, colormap } => {
            if let Some(outs) = ev.custom_expr_halo_outs {
                paint_single_plane(&mut rgba, &outs[0][..npix], rescale.0, rescale.1, *colormap, &map_color);
            } else {
                let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
                let p_refs: Vec<&[f32]> = prog.used_bands.iter().map(|&b| ev.get_plane(b)).collect();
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
                    if !out_v.is_nan() {
                        rgba[i * 4..i * 4 + 4]
                            .copy_from_slice(&map_color(out_v, rescale.0, inv, *colormap));
                    }
                }
            }
        }
        RenderStyle::ExprRgb { progs, rescale_min, rescale_max } => {
            if let Some(outs) = ev.custom_expr_halo_outs {
                paint_rgb_planes(&mut rgba, [&outs[0], &outs[1], &outs[2]], *rescale_min, *rescale_max, npix, true);
            } else {
                let inv = inv3(*rescale_min, *rescale_max);
                let p_refs: [Vec<&[f32]>; 3] = std::array::from_fn(|c| {
                    progs[c].used_bands.iter().map(|&b| ev.get_plane(b)).collect()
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
                            rgba[i * 4 + c] = ((ch[c] - rescale_min[c]) * inv[c]).clamp(0.0, 255.0) as u8;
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
        RenderStyle::Speckle { rescale_min, rescale_max, colormap, .. } => {
            let outs = ev.speckle_outputs.unwrap_or(&[]);
            if outs.len() == 1 {
                paint_single_plane(&mut rgba, &outs[0][..npix], rescale_min[0], rescale_max[0], *colormap, &map_color);
            } else if outs.len() >= 3 {
                paint_rgb_planes(&mut rgba, [&outs[0], &outs[1], &outs[2]], *rescale_min, *rescale_max, npix, false);
            } else {
                return Err(TilerError::BadRequest(format!(
                    "unsupported band count {} for visual speckle image output (expected 1 or 3; use expression=sar_rgb, .tif, or .npy)",
                    outs.len()
                )));
            }
        }
        RenderStyle::Pansharpen { .. } | RenderStyle::Vector { .. } => unreachable!("handled by render_pansharpen_strips / vector pipeline"),
    }
    if cf_single_lut.is_none()
        && let Some(cf) = color_formula
    {
        cf.apply_buffer_in_place(&mut rgba, 4);
    }
    Ok(encode_rgba_output(w, h, &rgba, format, return_mask))
}
