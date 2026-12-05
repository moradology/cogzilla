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
                cogzilla_kernel::terrain_sample_f32(*algorithm, p[i], 255, missing)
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
                return wrap_raw_or_npy(raw, 3, w, h, format, return_mask);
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
                outs.len().max(1)
            } else {
                for (p_idx, prog) in progs.iter().enumerate() {
                    let mask = ev.expr_multi_masks.get(p_idx).and_then(|m| m.as_deref());
                    put_expr_plane_bytes(&mut out, ev, prog, mask, npix);
                }
                progs.len().max(1)
            }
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
    wrap_raw_or_npy(out.freeze(), nb, w, h, format, return_mask)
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
        color_formula.map(crate::style::paint::formula_levels)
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
        if let Some(fill) = bands.terrain_nodata_fill() {
            crate::encode::fill_clear_pixels(&mut rgba, fill);
        }
    }
    Ok(encode_rgba_output(w, h, &rgba, format, return_mask))
}

#[cfg(test)]
mod tests {
    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::{
        ColorFormula, ColormapName, CustomColormap, DemAlgorithm, ExprProgram, LuptonParams,
        OutputFormat, SpeckleAlgorithm, SpectralExpr, fast_db_from_power,
    };
    use cogzilla_raster::ComplexMode;

    use super::*;

    fn empty_ctx() -> TilerContext<MemoryByteStore> {
        TilerContext::new(MemoryByteStore::new(), 1024 * 1024)
    }

    fn base_ev<'a>(
        planes: &'a [(u16, Vec<f32>)],
        rgb_masks: &'a [Option<Vec<bool>>; 3],
    ) -> EvaluatedPlanes<'a> {
        EvaluatedPlanes {
            planes,
            dem_derived: None,
            dem_shaded_rgba: None,
            terrain_math: None,
            speckle_outputs: None,
            custom_expr_halo_outs: None,
            expr_valid_mask: None,
            expr_rgb_masks: rgb_masks,
            expr_multi_masks: &[],
        }
    }

    fn bytes_to_f32s(bytes: &[u8]) -> Vec<f32> {
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn evaluated_planes_lookup_and_terrain_override() {
        let planes = vec![(1u16, vec![1.0, 2.0]), (3u16, vec![5.0, 6.0])];
        let rgb_masks = [None, None, None];
        let mut ev = base_ev(&planes, &rgb_masks);
        assert_eq!(ev.get_plane(1), &[1.0, 2.0]);
        assert_eq!(ev.get_plane(3), &[5.0, 6.0]);
        assert!(ev.get_plane(2).is_empty());
        assert_eq!(ev.terrain_plane(1), &[1.0, 2.0]);

        let math_plane = vec![10.0, 20.0];
        ev.terrain_math = Some(&math_plane);
        assert_eq!(ev.terrain_plane(1), &[10.0, 20.0]);
    }

    #[test]
    fn encode_raw_or_npy_single_complex_rgb_multi_dem_and_terrain() {
        let ctx = empty_ctx();
        let planes = vec![
            (1u16, vec![1.0, 2.0, 3.0, f32::NAN]),
            (2u16, vec![10.0, 20.0, 30.0, 40.0]),
            (3u16, vec![100.0, 200.0, 300.0, 400.0]),
        ];
        let rgb_masks = [None, None, None];
        let ev = base_ev(&planes, &rgb_masks);

        // SingleBand RawF32 & Npy (with and without mask)
        let single = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 10.0),
            colormap: ColormapName::Grayscale,
        };
        let raw = encode_raw_or_npy(&ctx, &single, &ev, 2, 2, OutputFormat::RawF32, false).unwrap();
        let vals = bytes_to_f32s(&raw);
        assert_eq!(vals[..3], [1.0, 2.0, 3.0]);
        assert!(vals[3].is_nan());

        let npy_nomask =
            encode_raw_or_npy(&ctx, &single, &ev, 2, 2, OutputFormat::Npy, false).unwrap();
        let npy_mask =
            encode_raw_or_npy(&ctx, &single, &ev, 2, 2, OutputFormat::Npy, true).unwrap();
        assert!(npy_nomask.starts_with(b"\x93NUMPY"));
        assert!(npy_mask.starts_with(b"\x93NUMPY"));
        // Mask plane adds an extra band (16 bytes for 2x2 f32)
        assert!(npy_mask.len() > npy_nomask.len());

        // Complex -> 1 plane
        let complex = RenderStyle::Complex {
            band_1based: 2,
            mode: ComplexMode::Amplitude,
            rescale: (0.0, 50.0),
            colormap: ColormapName::Grayscale,
        };
        let c_vals = bytes_to_f32s(
            &encode_raw_or_npy(&ctx, &complex, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
        );
        assert_eq!(c_vals, vec![10.0, 20.0, 30.0, 40.0]);

        // Rgb & MultiBand
        let rgb = RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        };
        let rgb_vals = bytes_to_f32s(
            &encode_raw_or_npy(&ctx, &rgb, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
        );
        assert_eq!(rgb_vals.len(), 12);
        assert_eq!(rgb_vals[4..8], [10.0, 20.0, 30.0, 40.0]);

        let multi = RenderStyle::MultiBand {
            bands_1based: vec![3, 2],
        };
        let m_vals = bytes_to_f32s(
            &encode_raw_or_npy(&ctx, &multi, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
        );
        assert_eq!(m_vals, vec![100.0, 200.0, 300.0, 400.0, 10.0, 20.0, 30.0, 40.0]);

        // DEM: fallback to band, dem_derived, and dem_shaded_rgba (alpha=0 -> NaN)
        let dem = RenderStyle::Dem {
            band_1based: 2,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let dem_fallback = bytes_to_f32s(
            &encode_raw_or_npy(&ctx, &dem, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
        );
        assert_eq!(dem_fallback, vec![10.0, 20.0, 30.0, 40.0]);

        let derived = vec![5.0, 6.0, 7.0, 8.0];
        let mut ev_dem = base_ev(&planes, &rgb_masks);
        ev_dem.dem_derived = Some(&derived);
        let dem_der = bytes_to_f32s(
            &encode_raw_or_npy(&ctx, &dem, &ev_dem, 2, 2, OutputFormat::RawF32, false).unwrap(),
        );
        assert_eq!(dem_der, derived);

        let shaded = vec![
            10, 20, 30, 255, // valid
            40, 50, 60, 0, // transparent -> NaN
            70, 80, 90, 255, // valid
            1, 2, 3, 0, // transparent -> NaN
        ];
        ev_dem.dem_shaded_rgba = Some(&shaded);
        let dem_sh = bytes_to_f32s(
            &encode_raw_or_npy(&ctx, &dem, &ev_dem, 2, 2, OutputFormat::RawF32, false).unwrap(),
        );
        assert_eq!(dem_sh.len(), 12);
        assert_eq!([dem_sh[0], dem_sh[4], dem_sh[8]], [10.0, 20.0, 30.0]);
        assert!(dem_sh[1].is_nan() && dem_sh[5].is_nan() && dem_sh[9].is_nan());

        // Terrain with terrain_math override and NaN missing planes
        let alg = DemAlgorithm::Terrarium {
            nodata_height: None,
        };
        let terrain = RenderStyle::Terrain {
            band_1based: 1,
            algorithm: alg,
            math: None,
        };
        let t_math = vec![100.0, f32::NAN, 0.0, 50.0];
        let mut ev_t = base_ev(&planes, &rgb_masks);
        ev_t.terrain_math = Some(&t_math);
        let t_vals = bytes_to_f32s(
            &encode_raw_or_npy(&ctx, &terrain, &ev_t, 2, 2, OutputFormat::RawF32, false).unwrap(),
        );
        let [er, eg, eb] = cogzilla_kernel::encode_terrain_pixel(alg, 100.0);
        assert_eq!([t_vals[0], t_vals[4], t_vals[8]], [er as f32, eg as f32, eb as f32]);
        let [mr, mg, mb] = cogzilla_kernel::terrain_missing_planes(alg);
        assert!(t_vals[1].to_bits() == mr.to_bits() || (t_vals[1].is_nan() && mr.is_nan()));
        assert!(t_vals[5].to_bits() == mg.to_bits() || (t_vals[5].is_nan() && mg.is_nan()));
        assert!(t_vals[9].to_bits() == mb.to_bits() || (t_vals[9].is_nan() && mb.is_nan()));
    }

    #[test]
    fn encode_raw_or_npy_spectral_lupton_sar_speckle_and_coherence() {
        let ctx = empty_ctx();
        let planes = vec![
            (1u16, vec![10.0, f32::NAN, f32::NAN, 20.0]),
            (2u16, vec![30.0, 40.0, f32::NAN, 60.0]),
            (3u16, vec![50.0, 60.0, f32::NAN, 80.0]),
        ];
        let rgb_masks = [None, None, None];
        let mut ev = base_ev(&planes, &rgb_masks);

        // Spectral (NDVI): pixel 0 = (30-10)/(30+10) = 0.5, pixel 1 has NaN -> NaN
        let spec = RenderStyle::Spectral {
            expr: SpectralExpr::NormalizedDiff,
            bands_1based: [2, 1, 0, 0],
            rescale: (-1.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let sp = bytes_to_f32s(
            &encode_raw_or_npy(&ctx, &spec, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
        );
        assert!((sp[0] - 0.5).abs() < 1e-5);
        assert!(sp[1].is_nan());

        // LuptonRgb: pixel 1 is partial-finite -> finite, pixel 2 is all-NaN -> NaN
        let lupton = RenderStyle::LuptonRgb {
            bands_1based: [1, 2, 3],
            params: LuptonParams::default(),
        };
        let lup = bytes_to_f32s(
            &encode_raw_or_npy(&ctx, &lupton, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
        );
        assert_eq!(lup.len(), 12);
        assert!(lup[0].is_finite());
        assert!(lup[1].is_finite());
        assert!(lup[2].is_nan() && lup[6].is_nan() && lup[10].is_nan());

        // SarRgb: [vv, vh, vv - vh]
        let sar = RenderStyle::SarRgb {
            bands_1based: [1, 2],
            rescale_min: [-25.0; 3],
            rescale_max: [25.0; 3],
        };
        let sv = bytes_to_f32s(
            &encode_raw_or_npy(&ctx, &sar, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
        );
        let vv0 = fast_db_from_power(10.0);
        let vh0 = fast_db_from_power(30.0);
        assert!((sv[0] - vv0).abs() < 1e-4);
        assert!((sv[4] - vh0).abs() < 1e-4);
        assert!((sv[8] - (vv0 - vh0)).abs() < 1e-4);

        // Speckle & ComplexCoherence
        let sp_outs = vec![vec![0.25, 0.5, 0.75, 1.0], vec![1.0, 2.0, 3.0, 4.0]];
        ev.speckle_outputs = Some(&sp_outs);
        let speckle = RenderStyle::Speckle {
            bands_1based: vec![1, 2],
            algorithm: SpeckleAlgorithm::Lee {
                window: 3,
                looks: 1.0,
                to_db: false,
            },
            post: None,
            rescale_min: [0.0; 3],
            rescale_max: [1.0; 3],
            colormap: ColormapName::Grayscale,
        };
        let sp_raw = bytes_to_f32s(
            &encode_raw_or_npy(&ctx, &speckle, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
        );
        assert_eq!(sp_raw, vec![0.25, 0.5, 0.75, 1.0, 1.0, 2.0, 3.0, 4.0]);

        let coh = RenderStyle::ComplexCoherence {
            bands_1based: [1, 2],
            window: 3,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let coh_raw = bytes_to_f32s(
            &encode_raw_or_npy(&ctx, &coh, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
        );
        assert_eq!(coh_raw, vec![0.25, 0.5, 0.75, 1.0]);
    }

    #[test]
    fn encode_raw_or_npy_expr_vm_rgb_multi_with_masks_and_halo_outputs() {
        let ctx = empty_ctx();
        let planes = vec![
            (1u16, vec![1.0, 2.0, 3.0, 4.0]),
            (2u16, vec![10.0, 20.0, 30.0, 40.0]),
        ];
        let valid_mask = vec![true, false, true, true];
        let rgb_masks = [
            Some(vec![true, false, true, true]),
            None,
            Some(vec![true, true, false, true]),
        ];
        let multi_masks = vec![Some(vec![false, true, true, true]), None];
        let mut ev = base_ev(&planes, &rgb_masks);
        ev.expr_valid_mask = Some(&valid_mask);
        ev.expr_multi_masks = &multi_masks;

        // ExprVm without halo (respects expr_valid_mask)
        let evm = RenderStyle::ExprVm {
            prog: ExprProgram::compile("b1 + b2").unwrap(),
            rescale: (0.0, 50.0),
            colormap: ColormapName::Grayscale,
        };
        let v = bytes_to_f32s(
            &encode_raw_or_npy(&ctx, &evm, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
        );
        assert_eq!(v[0], 11.0);
        assert!(v[1].is_nan());
        assert_eq!(v[2], 33.0);

        // ExprRgb without halo (respects expr_rgb_masks)
        let ergb = RenderStyle::ExprRgb {
            progs: [
                ExprProgram::compile("b1").unwrap(),
                ExprProgram::compile("b2").unwrap(),
                ExprProgram::compile("b1 * 2").unwrap(),
            ],
            rescale_min: [0.0; 3],
            rescale_max: [50.0; 3],
        };
        let rg = bytes_to_f32s(
            &encode_raw_or_npy(&ctx, &ergb, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
        );
        assert_eq!(rg.len(), 12);
        assert!(rg[1].is_nan()); // masked in channel 0
        assert_eq!(rg[5], 20.0); // unmasked in channel 1
        assert!(rg[10].is_nan()); // masked in channel 2

        // ExprMulti without halo (respects expr_multi_masks)
        let emulti = RenderStyle::ExprMulti {
            progs: vec![
                ExprProgram::compile("b1").unwrap(),
                ExprProgram::compile("b2").unwrap(),
            ],
        };
        let em = bytes_to_f32s(
            &encode_raw_or_npy(&ctx, &emulti, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
        );
        assert!(em[0].is_nan());
        assert_eq!(em[1], 2.0);
        assert_eq!(em[4], 10.0);

        // With custom_expr_halo_outs overriding all three expression styles
        let halo_outs = vec![
            vec![7.0, 8.0, 9.0, 10.0],
            vec![17.0, 18.0, 19.0, 20.0],
            vec![27.0, 28.0, 29.0, 30.0],
        ];
        ev.custom_expr_halo_outs = Some(&halo_outs);
        let h_vm = bytes_to_f32s(
            &encode_raw_or_npy(&ctx, &evm, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
        );
        assert_eq!(h_vm, vec![7.0, 8.0, 9.0, 10.0]);
        let h_rgb = bytes_to_f32s(
            &encode_raw_or_npy(&ctx, &ergb, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
        );
        assert_eq!(h_rgb.len(), 12);
        assert_eq!(h_rgb[8..12], [27.0, 28.0, 29.0, 30.0]);
        let h_multi = bytes_to_f32s(
            &encode_raw_or_npy(&ctx, &emulti, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
        );
        assert_eq!(h_multi.len(), 12);
    }

    #[test]
    fn encode_visual_rgba_single_custom_lut_color_formula_dem_and_terrain() {
        let ctx = empty_ctx();
        let planes = vec![(1u16, vec![0.0, 50.0, 100.0, f32::NAN])];
        let rgb_masks = [None, None, None];
        let mut ev = base_ev(&planes, &rgb_masks);

        let base_params = VisualEncodeParams {
            w: 2,
            h: 2,
            format: OutputFormat::RawRgba,
            custom_lut: None,
            color_formula: None,
            return_mask: true,
        };

        let single = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let raw = encode_visual_rgba(&ctx, &single, &ev, &base_params).unwrap();
        assert_eq!(&raw[0..4], &[0, 0, 0, 255]);
        assert!(raw[4] >= 127 && raw[4] <= 128 && raw[7] == 255);
        assert_eq!(&raw[8..12], &[255, 255, 255, 255]);
        assert_eq!(&raw[12..16], &[0, 0, 0, 0]);

        // ColorFormula (MapAfterFormula) shifts midtone before colormap
        let cf = ColorFormula::parse("gamma rgb 2").unwrap();
        let cf_params = VisualEncodeParams {
            color_formula: Some(&cf),
            ..base_params
        };
        let cf_raw = encode_visual_rgba(&ctx, &single, &ev, &cf_params).unwrap();
        assert_ne!(cf_raw[4], raw[4]);

        // CustomColormap + ColorFormula (post-render branch)
        let lut = CustomColormap::from_json_str(
            r#"{"0":[10,20,30,255],"255":[200,100,50,255]}"#,
            true,
        )
        .unwrap();
        let lut_params = VisualEncodeParams {
            custom_lut: Some(&lut),
            color_formula: None,
            ..base_params
        };
        let lut_raw = encode_visual_rgba(&ctx, &single, &ev, &lut_params).unwrap();
        assert_eq!(&lut_raw[0..4], &[10, 20, 30, 255]);
        assert_eq!(&lut_raw[8..12], &[200, 100, 50, 255]);

        // DEM: dem_derived and dem_shaded_rgba
        let dem = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let derived = vec![100.0, 0.0, 100.0, f32::NAN];
        ev.dem_derived = Some(&derived);
        let d_raw = encode_visual_rgba(&ctx, &dem, &ev, &base_params).unwrap();
        assert_eq!(&d_raw[0..4], &[255, 255, 255, 255]);
        assert_eq!(&d_raw[4..8], &[0, 0, 0, 255]);
        assert_eq!(&d_raw[12..16], &[0, 0, 0, 0]);

        let shaded = vec![1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 0, 0, 0, 0];
        ev.dem_shaded_rgba = Some(&shaded);
        let sh_raw = encode_visual_rgba(&ctx, &dem, &ev, &base_params).unwrap();
        assert_eq!(&sh_raw[..], &shaded[..]);

        // Terrain with nodata_height fill
        let terrain = RenderStyle::Terrain {
            band_1based: 1,
            algorithm: DemAlgorithm::Terrarium {
                nodata_height: Some(0.0),
            },
            math: None,
        };
        let t_raw = encode_visual_rgba(&ctx, &terrain, &ev, &base_params).unwrap();
        let [fr, fg, fb] = cogzilla_kernel::encode_terrain_pixel(
            DemAlgorithm::Terrarium {
                nodata_height: Some(0.0),
            },
            0.0,
        );
        assert_eq!(&t_raw[12..16], &[fr, fg, fb, 255]);

        // Color formula modifies valid pixels without corrupting packed nodata_height fill.
        let cf = ColorFormula::parse("Gamma RGB 2.0").unwrap();
        let cf_params = VisualEncodeParams {
            color_formula: Some(&cf),
            ..base_params
        };
        let t_cf = encode_visual_rgba(&ctx, &terrain, &ev, &cf_params).unwrap();
        assert_ne!(&t_cf[0..4], &t_raw[0..4]);
        assert_eq!(&t_cf[12..16], &[fr, fg, fb, 255]);
    }

    #[test]
    fn encode_visual_rgba_rgb_spectral_lupton_sar_speckle_and_coherence() {
        let ctx = empty_ctx();
        let planes = vec![
            (1u16, vec![255.0, f32::NAN, f32::NAN, 10.0]),
            (2u16, vec![128.0, 255.0, f32::NAN, 30.0]),
            (3u16, vec![0.0, 0.0, f32::NAN, 50.0]),
        ];
        let rgb_masks = [None, None, None];
        let mut ev = base_ev(&planes, &rgb_masks);
        let params = VisualEncodeParams {
            w: 2,
            h: 2,
            format: OutputFormat::RawRgba,
            custom_lut: None,
            color_formula: None,
            return_mask: true,
        };

        // RGB: partial NaN fills 0.0 & alpha=255; all NaN stays transparent
        let rgb = RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        };
        let r_rgba = encode_visual_rgba(&ctx, &rgb, &ev, &params).unwrap();
        assert_eq!(&r_rgba[0..4], &[255, 128, 0, 255]);
        assert_eq!(&r_rgba[4..8], &[0, 255, 0, 255]);
        assert_eq!(&r_rgba[8..12], &[0, 0, 0, 0]);

        // RGB with post-render ColorFormula (cf_single_lut is None)
        let cf = ColorFormula::parse("gamma rgb 2").unwrap();
        let r_cf = encode_visual_rgba(
            &ctx,
            &rgb,
            &ev,
            &VisualEncodeParams {
                color_formula: Some(&cf),
                ..params
            },
        )
        .unwrap();
        assert_ne!(r_cf[1], r_rgba[1]);

        // Spectral
        let spec = RenderStyle::Spectral {
            expr: SpectralExpr::NormalizedDiff,
            bands_1based: [2, 1, 0, 0],
            rescale: (-1.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let s_rgba = encode_visual_rgba(&ctx, &spec, &ev, &params).unwrap();
        assert_eq!(s_rgba[3], 255);
        assert_eq!(s_rgba[7], 0); // band 1 is NaN

        // LuptonRgb
        let lup = RenderStyle::LuptonRgb {
            bands_1based: [1, 2, 3],
            params: LuptonParams::default(),
        };
        let l_rgba = encode_visual_rgba(&ctx, &lup, &ev, &params).unwrap();
        assert_eq!(l_rgba[3], 255);
        assert_eq!(l_rgba[7], 255); // partial finite
        assert_eq!(l_rgba[11], 0); // all NaN

        // SarRgb
        let sar = RenderStyle::SarRgb {
            bands_1based: [1, 2],
            rescale_min: [-25.0; 3],
            rescale_max: [30.0; 3],
        };
        let sar_rgba = encode_visual_rgba(&ctx, &sar, &ev, &params).unwrap();
        assert_eq!(sar_rgba[3], 255);
        assert_eq!(sar_rgba[7], 0);

        // ComplexCoherence & Speckle (1-band, 3-band, and invalid 2-band error)
        let sp1 = vec![vec![0.0, 0.5, 1.0, f32::NAN]];
        ev.speckle_outputs = Some(&sp1);
        let coh = RenderStyle::ComplexCoherence {
            bands_1based: [1, 2],
            window: 3,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let coh_rgba = encode_visual_rgba(&ctx, &coh, &ev, &params).unwrap();
        assert_eq!(&coh_rgba[8..12], &[255, 255, 255, 255]);
        assert_eq!(&coh_rgba[12..16], &[0, 0, 0, 0]);

        let speckle_style = RenderStyle::Speckle {
            bands_1based: vec![1],
            algorithm: SpeckleAlgorithm::Lee {
                window: 3,
                looks: 1.0,
                to_db: false,
            },
            post: None,
            rescale_min: [0.0; 3],
            rescale_max: [1.0; 3],
            colormap: ColormapName::Grayscale,
        };
        let sp1_rgba = encode_visual_rgba(&ctx, &speckle_style, &ev, &params).unwrap();
        assert_eq!(&sp1_rgba[8..12], &[255, 255, 255, 255]);

        let sp3 = vec![
            vec![1.0, f32::NAN, f32::NAN, 0.0],
            vec![0.5, 1.0, f32::NAN, 0.0],
            vec![0.0, 0.0, f32::NAN, 1.0],
        ];
        ev.speckle_outputs = Some(&sp3);
        let sp3_rgba = encode_visual_rgba(&ctx, &speckle_style, &ev, &params).unwrap();
        assert_eq!(&sp3_rgba[0..4], &[255, 127, 0, 255]);
        assert_eq!(&sp3_rgba[4..8], &[0, 255, 0, 255]);
        assert_eq!(&sp3_rgba[8..12], &[0, 0, 0, 0]);

        let sp2 = vec![vec![0.0; 4], vec![1.0; 4]];
        ev.speckle_outputs = Some(&sp2);
        let err = encode_visual_rgba(&ctx, &speckle_style, &ev, &params).unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));
    }

    #[test]
    fn encode_visual_rgba_expr_vm_rgb_halo_and_unsupported_band_count_errors() {
        let ctx = empty_ctx();
        let planes = vec![
            (1u16, vec![50.0, 100.0, 150.0, 200.0]),
            (2u16, vec![10.0, 20.0, 30.0, 40.0]),
        ];
        let valid_mask = vec![true, false, true, true];
        let rgb_masks = [
            Some(vec![true, false, true, true]),
            None,
            Some(vec![true, true, false, true]),
        ];
        let mut ev = base_ev(&planes, &rgb_masks);
        ev.expr_valid_mask = Some(&valid_mask);

        let params = VisualEncodeParams {
            w: 2,
            h: 2,
            format: OutputFormat::RawRgba,
            custom_lut: None,
            color_formula: None,
            return_mask: true,
        };

        // ExprVm without halo (masked pixel stays transparent)
        let evm = RenderStyle::ExprVm {
            prog: ExprProgram::compile("b1").unwrap(),
            rescale: (0.0, 200.0),
            colormap: ColormapName::Grayscale,
        };
        let evm_rgba = encode_visual_rgba(&ctx, &evm, &ev, &params).unwrap();
        assert_eq!(evm_rgba[3], 255);
        assert_eq!(evm_rgba[7], 0); // masked out
        assert_eq!(&evm_rgba[12..16], &[255, 255, 255, 255]);

        // ExprRgb without halo (any channel masked -> transparent)
        let ergb = RenderStyle::ExprRgb {
            progs: [
                ExprProgram::compile("b1").unwrap(),
                ExprProgram::compile("b2").unwrap(),
                ExprProgram::compile("b1").unwrap(),
            ],
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        };
        let er_rgba = encode_visual_rgba(&ctx, &ergb, &ev, &params).unwrap();
        assert_eq!(&er_rgba[0..4], &[50, 10, 50, 255]);
        assert_eq!(&er_rgba[4..8], &[0, 0, 0, 0]); // ch0 masked
        assert_eq!(&er_rgba[8..12], &[0, 0, 0, 0]); // ch2 masked
        assert_eq!(&er_rgba[12..16], &[200, 40, 200, 255]);

        // With halo outputs: ExprVm paints halo_outs[0]; ExprRgb uses require_all_valid=true
        let halo_outs = vec![
            vec![255.0, f32::NAN, 100.0, 0.0],
            vec![128.0, 128.0, 100.0, 0.0],
            vec![64.0, 64.0, 100.0, 0.0],
        ];
        ev.custom_expr_halo_outs = Some(&halo_outs);
        let h_vm = encode_visual_rgba(&ctx, &evm, &ev, &params).unwrap();
        assert_eq!(&h_vm[0..4], &[255, 255, 255, 255]);
        assert_eq!(&h_vm[4..8], &[0, 0, 0, 0]);
        let h_rgb = encode_visual_rgba(&ctx, &ergb, &ev, &params).unwrap();
        assert_eq!(&h_rgb[0..4], &[255, 128, 64, 255]);
        assert_eq!(&h_rgb[4..8], &[0, 0, 0, 0]); // partial NaN transparent because require_all_valid=true

        // Unsupported visual styles: ExprMulti and MultiBand return BadRequest
        let emulti = RenderStyle::ExprMulti {
            progs: vec![
                ExprProgram::compile("b1").unwrap(),
                ExprProgram::compile("b2").unwrap(),
            ],
        };
        assert!(matches!(
            encode_visual_rgba(&ctx, &emulti, &ev, &params),
            Err(TilerError::BadRequest(_))
        ));
        let multi = RenderStyle::MultiBand {
            bands_1based: vec![1, 2],
        };
        assert!(matches!(
            encode_visual_rgba(&ctx, &multi, &ev, &params),
            Err(TilerError::BadRequest(_))
        ));
    }
}
