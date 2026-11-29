//! Float (`RawF32` / `Npy`) and visual (`PNG` / `WebP` / `JPEG` / `RawRgba`) encoders for
//! multi-asset rendering, preserving TiTiler's `MapAfterFormula` (`color_formula` before colormap),
//! `255.0 / (hi - lo)` `CustomColormap::lookup`, and `wrap_raw_f32_as_npy_with_mask`.

use std::sync::atomic::Ordering;

use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_kernel::{ColorFormula, ColormapName, CustomColormap, OutputFormat};

use crate::block_store::CogBlockStore;
use crate::cog::{BandRequest, TilerContext};
use crate::encode::encode_rgba_output;
use crate::error::TilerError;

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
            .unwrap()
    }

    #[inline]
    fn terrain_plane(&self, b1: u16) -> &'a [f32] {
        self.terrain_math.unwrap_or_else(|| self.get_plane(b1))
    }
}

/// Encode `OutputFormat::RawF32` or `OutputFormat::Npy` (using `wrap_raw_f32_as_npy_with_mask`
/// to preserve the TiTiler mask plane when `return_mask` is true).
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_raw_or_npy<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    bands: &BandRequest,
    ev: &EvaluatedPlanes<'_>,
    w: usize,
    h: usize,
    format: OutputFormat,
    return_mask: bool,
) -> Result<Bytes, TilerError> {
    let npix = w * h;
    let mut out = BytesMut::with_capacity(npix * 4);
    let nb: usize = match bands {
        BandRequest::Single { band_1based, .. } => {
            for &v in ev.get_plane(*band_1based) {
                out.put_slice(&v.to_le_bytes());
            }
            1
        }
        BandRequest::Dem { band_1based, .. } => {
            if let Some(srgba) = ev.dem_shaded_rgba {
                let mut g_p = Vec::with_capacity(npix * 4);
                let mut b_p = Vec::with_capacity(npix * 4);
                for i in 0..npix {
                    if srgba[i * 4 + 3] == 0 {
                        out.put_slice(&f32::NAN.to_le_bytes());
                        g_p.extend_from_slice(&f32::NAN.to_le_bytes());
                        b_p.extend_from_slice(&f32::NAN.to_le_bytes());
                    } else {
                        out.put_slice(&f32::from(srgba[i * 4]).to_le_bytes());
                        g_p.extend_from_slice(&f32::from(srgba[i * 4 + 1]).to_le_bytes());
                        b_p.extend_from_slice(&f32::from(srgba[i * 4 + 2]).to_le_bytes());
                    }
                }
                out.put_slice(&g_p);
                out.put_slice(&b_p);
                3
            } else {
                let p = ev
                    .dem_derived
                    .unwrap_or_else(|| ev.get_plane(*band_1based));
                for &v in p {
                    out.put_slice(&v.to_le_bytes());
                }
                1
            }
        }
        BandRequest::Terrain {
            band_1based,
            algorithm,
            ..
        } => {
            let p = ev.terrain_plane(*band_1based);
            let mut g_p = Vec::with_capacity(npix * 4);
            let mut b_p = Vec::with_capacity(npix * 4);
            for &elev in p {
                if elev.is_nan() {
                    out.put_slice(&f32::NAN.to_le_bytes());
                    g_p.extend_from_slice(&f32::NAN.to_le_bytes());
                    b_p.extend_from_slice(&f32::NAN.to_le_bytes());
                } else {
                    let [r, g, b] = cogzilla_kernel::encode_terrain_pixel(*algorithm, elev);
                    out.put_slice(&(r as f32).to_le_bytes());
                    g_p.extend_from_slice(&(g as f32).to_le_bytes());
                    b_p.extend_from_slice(&(b as f32).to_le_bytes());
                }
            }
            out.put_slice(&g_p);
            out.put_slice(&b_p);
            3
        }
        BandRequest::Rgb { bands_1based, .. } => {
            for &b in bands_1based {
                for &v in ev.get_plane(b) {
                    out.put_slice(&v.to_le_bytes());
                }
            }
            3
        }
        BandRequest::Spectral {
            bands_1based, expr, ..
        } => {
            let nb = expr.required_bands();
            let planes: Vec<&[f32]> = bands_1based[..nb]
                .iter()
                .map(|&b| ev.get_plane(b))
                .collect();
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
                let out_v = if nan {
                    f32::NAN
                } else {
                    expr.eval_slice(&vals[..nb])
                };
                out.put_slice(&out_v.to_le_bytes());
            }
            1
        }
        BandRequest::LuptonRgb {
            bands_1based,
            params,
        } => {
            let p0 = ev.get_plane(bands_1based[0]);
            let p1 = ev.get_plane(bands_1based[1]);
            let p2 = ev.get_plane(bands_1based[2]);
            if let Some(gpu) = ctx.gpu.as_deref()
                && let Some(raw) = gpu.try_eval_lupton_rgb_planes(
                    [p0, p1, p2],
                    w,
                    h,
                    params,
                    OutputFormat::RawF32,
                    None,
                    return_mask,
                )
            {
                ctx.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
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
            let mut g_p = Vec::with_capacity(npix * 4);
            let mut b_p = Vec::with_capacity(npix * 4);
            for i in 0..npix {
                let (r, g, b) = (p0[i], p1[i], p2[i]);
                if !r.is_finite() && !g.is_finite() && !b.is_finite() {
                    out.put_slice(&f32::NAN.to_le_bytes());
                    g_p.extend_from_slice(&f32::NAN.to_le_bytes());
                    b_p.extend_from_slice(&f32::NAN.to_le_bytes());
                } else {
                    let [rf, gf, bf] = cogzilla_kernel::lupton_rgb_f32(
                        if r.is_finite() { r } else { 0.0 },
                        if g.is_finite() { g } else { 0.0 },
                        if b.is_finite() { b } else { 0.0 },
                        params,
                    );
                    out.put_slice(&rf.to_le_bytes());
                    g_p.extend_from_slice(&gf.to_le_bytes());
                    b_p.extend_from_slice(&bf.to_le_bytes());
                }
            }
            out.put_slice(&g_p);
            out.put_slice(&b_p);
            3
        }
        BandRequest::SarRgb { bands_1based, .. } => {
            let p0 = ev.get_plane(bands_1based[0]);
            let p1 = ev.get_plane(bands_1based[1]);
            let mut g_p = Vec::with_capacity(npix * 4);
            let mut b_p = Vec::with_capacity(npix * 4);
            for i in 0..npix {
                let vv = cogzilla_kernel::fast_db_from_power(p0[i]);
                let vh = cogzilla_kernel::fast_db_from_power(p1[i]);
                out.put_slice(&vv.to_le_bytes());
                g_p.extend_from_slice(&vh.to_le_bytes());
                b_p.extend_from_slice(&(vv - vh).to_le_bytes());
            }
            out.put_slice(&g_p);
            out.put_slice(&b_p);
            3
        }
        BandRequest::CustomExpr { prog, .. } => {
            if let Some(outs) = ev.custom_expr_halo_outs {
                for &v in &outs[0][..npix] {
                    out.put_slice(&v.to_le_bytes());
                }
            } else {
                let p_refs: Vec<&[f32]> = prog.used_bands.iter().map(|&b| ev.get_plane(b)).collect();
                let mut vals = [0.0f32; 16];
                let k = p_refs.len().min(16);
                for i in 0..npix {
                    if ev.expr_valid_mask.is_some_and(|m| !m[i]) {
                        out.put_slice(&f32::NAN.to_le_bytes());
                        continue;
                    }
                    for j in 0..k {
                        vals[j] = p_refs[j][i];
                    }
                    out.put_slice(&prog.eval(&vals[..k]).to_le_bytes());
                }
            }
            1
        }
        BandRequest::CustomExprRgb { progs, .. } => {
            if let Some(outs) = ev.custom_expr_halo_outs {
                for ch_plane in outs {
                    for &v in &ch_plane[..npix] {
                        out.put_slice(&v.to_le_bytes());
                    }
                }
            } else {
                for (c_idx, prog) in progs.iter().enumerate() {
                    let p_refs: Vec<&[f32]> =
                        prog.used_bands.iter().map(|&b| ev.get_plane(b)).collect();
                    let mut vals = [0.0f32; 16];
                    let k = p_refs.len().min(16);
                    for i in 0..npix {
                        if ev.expr_rgb_masks[c_idx].as_ref().is_some_and(|m| !m[i]) {
                            out.put_slice(&f32::NAN.to_le_bytes());
                            continue;
                        }
                        for j in 0..k {
                            vals[j] = p_refs[j][i];
                        }
                        out.put_slice(&prog.eval(&vals[..k]).to_le_bytes());
                    }
                }
            }
            3
        }
        BandRequest::CustomExprMulti { progs } => {
            if let Some(outs) = ev.custom_expr_halo_outs {
                for p_plane in outs {
                    for &v in &p_plane[..npix] {
                        out.put_slice(&v.to_le_bytes());
                    }
                }
            } else {
                for (p_idx, prog) in progs.iter().enumerate() {
                    let p_refs: Vec<&[f32]> =
                        prog.used_bands.iter().map(|&b| ev.get_plane(b)).collect();
                    let mut vals = [0.0f32; 16];
                    let k = p_refs.len().min(16);
                    for i in 0..npix {
                        if ev
                            .expr_multi_masks
                            .get(p_idx)
                            .and_then(|m| m.as_ref())
                            .is_some_and(|m| !m[i])
                        {
                            out.put_slice(&f32::NAN.to_le_bytes());
                            continue;
                        }
                        for j in 0..k {
                            vals[j] = p_refs[j][i];
                        }
                        out.put_slice(&prog.eval(&vals[..k]).to_le_bytes());
                    }
                }
            }
            progs.len().max(1)
        }
        BandRequest::MultiBand { bands_1based } => {
            for &b1 in bands_1based {
                for &v in ev.get_plane(b1) {
                    out.put_slice(&v.to_le_bytes());
                }
            }
            bands_1based.len().max(1)
        }
        BandRequest::Speckle { .. } => {
            let outs = ev.speckle_outputs.unwrap_or(&[]);
            for plane in outs {
                for &v in &plane[..npix] {
                    out.put_slice(&v.to_le_bytes());
                }
            }
            outs.len().max(1)
        }
        BandRequest::Complex { band_1based, .. } => {
            for &v in ev.get_plane(*band_1based) {
                out.put_slice(&v.to_le_bytes());
            }
            1
        }
        BandRequest::ComplexCoherence { .. } => {
            for &v in ev
                .speckle_outputs
                .and_then(|s| s.first())
                .map(|p| &p[..npix])
                .unwrap_or(&[])
            {
                out.put_slice(&v.to_le_bytes());
            }
            1
        }
        BandRequest::Pansharpen { .. } => unreachable!("handled by render_pansharpen_strips"),
    };
    let raw = out.freeze();
    if format == OutputFormat::Npy {
        return Ok(cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(
            raw,
            nb,
            h as u32,
            w as u32,
            return_mask,
        ));
    }
    Ok(raw)
}

/// Encode visual RGBA formats (`Png`, `Webp`, `Jpeg`, `RawRgba`), applying `MapAfterFormula`
/// (`color_formula` before colormap) for single-band requests and `255.0 / (hi - lo)` scaling.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_visual_rgba<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    bands: &BandRequest,
    ev: &EvaluatedPlanes<'_>,
    w: usize,
    h: usize,
    format: OutputFormat,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
) -> Result<Bytes, TilerError> {
    let npix = w * h;
    let cf_single_lut: Option<[u8; 256]> = if custom_lut.is_none()
        && matches!(
            bands,
            BandRequest::Single { .. }
                | BandRequest::Complex { .. }
                | BandRequest::ComplexCoherence { .. }
                | BandRequest::Dem { .. }
                | BandRequest::CustomExpr { .. }
                | BandRequest::Spectral { .. }
                | BandRequest::Speckle { .. }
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
        BandRequest::Single {
            band_1based,
            rescale: (rescale_min, rescale_max),
            colormap,
        }
        | BandRequest::Complex {
            band_1based,
            rescale: (rescale_min, rescale_max),
            colormap,
            ..
        } => {
            let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(*rescale_min, *rescale_max);
            for (i, &v) in ev.get_plane(*band_1based).iter().enumerate() {
                if !v.is_nan() {
                    let c = map_color(v, *rescale_min, inv, *colormap);
                    rgba[i * 4..i * 4 + 4].copy_from_slice(&c);
                }
            }
        }
        BandRequest::ComplexCoherence {
            rescale: (rescale_min, rescale_max),
            colormap,
            ..
        } => {
            let p = ev
                .speckle_outputs
                .and_then(|s| s.first())
                .map(|p| &p[..npix])
                .unwrap_or(&[]);
            let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(*rescale_min, *rescale_max);
            for (i, &v) in p.iter().enumerate() {
                if !v.is_nan() {
                    let c = map_color(v, *rescale_min, inv, *colormap);
                    rgba[i * 4..i * 4 + 4].copy_from_slice(&c);
                }
            }
        }
        BandRequest::Dem {
            band_1based,
            rescale: (rescale_min, rescale_max),
            colormap,
            ..
        } => {
            if let Some(srgba) = ev.dem_shaded_rgba {
                rgba.copy_from_slice(srgba);
            } else {
                let p = ev
                    .dem_derived
                    .unwrap_or_else(|| ev.get_plane(*band_1based));
                let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(*rescale_min, *rescale_max);
                for (i, &v) in p.iter().enumerate() {
                    if !v.is_nan() {
                        let c = map_color(v, *rescale_min, inv, *colormap);
                        rgba[i * 4..i * 4 + 4].copy_from_slice(&c);
                    }
                }
            }
        }
        BandRequest::Rgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let p0 = ev.get_plane(bands_1based[0]);
            let p1 = ev.get_plane(bands_1based[1]);
            let p2 = ev.get_plane(bands_1based[2]);
            let inv = [
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]),
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]),
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]),
            ];
            for i in 0..npix {
                let (v0, v1, v2) = (p0[i], p1[i], p2[i]);
                if !(v0.is_nan() && v1.is_nan() && v2.is_nan()) {
                    let v0 = if v0.is_nan() { 0.0 } else { v0 };
                    let v1 = if v1.is_nan() { 0.0 } else { v1 };
                    let v2 = if v2.is_nan() { 0.0 } else { v2 };
                    rgba[i * 4] = ((v0 - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 1] = ((v1 - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 2] = ((v2 - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 3] = 255;
                }
            }
        }
        BandRequest::Terrain {
            band_1based,
            algorithm,
            ..
        } => {
            for (i, &v) in ev.terrain_plane(*band_1based).iter().enumerate() {
                if !v.is_nan() {
                    let [r, g, b] = cogzilla_kernel::encode_terrain_pixel(*algorithm, v);
                    rgba[i * 4..i * 4 + 4].copy_from_slice(&[r, g, b, 255]);
                }
            }
        }
        BandRequest::Spectral {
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
        BandRequest::LuptonRgb {
            bands_1based,
            params,
        } => {
            let p0 = ev.get_plane(bands_1based[0]);
            let p1 = ev.get_plane(bands_1based[1]);
            let p2 = ev.get_plane(bands_1based[2]);
            if custom_lut.is_none()
                && let Some(gpu) = ctx.gpu.as_deref()
                && let Some(bytes) = gpu.try_eval_lupton_rgb_planes(
                    [p0, p1, p2],
                    w,
                    h,
                    params,
                    format,
                    color_formula,
                    return_mask,
                )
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
                    rgba[i * 4] = ru;
                    rgba[i * 4 + 1] = gu;
                    rgba[i * 4 + 2] = bu;
                    rgba[i * 4 + 3] = 255;
                }
            }
        }
        BandRequest::SarRgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let p0 = ev.get_plane(bands_1based[0]);
            let p1 = ev.get_plane(bands_1based[1]);
            let inv = [
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]),
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]),
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]),
            ];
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
        BandRequest::CustomExpr {
            prog,
            rescale,
            colormap,
        } => {
            let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
            if let Some(outs) = ev.custom_expr_halo_outs {
                for (i, &out_v) in outs[0][..npix].iter().enumerate() {
                    if !out_v.is_nan() {
                        rgba[i * 4..i * 4 + 4]
                            .copy_from_slice(&map_color(out_v, rescale.0, inv, *colormap));
                    }
                }
            } else {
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
        BandRequest::CustomExprRgb {
            progs,
            rescale_min,
            rescale_max,
        } => {
            let inv = [
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]),
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]),
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]),
            ];
            if let Some(outs) = ev.custom_expr_halo_outs {
                for i in 0..npix {
                    let ch = [outs[0][i], outs[1][i], outs[2][i]];
                    if !(ch[0].is_nan() || ch[1].is_nan() || ch[2].is_nan()) {
                        rgba[i * 4] = ((ch[0] - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                        rgba[i * 4 + 1] =
                            ((ch[1] - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                        rgba[i * 4 + 2] =
                            ((ch[2] - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                        rgba[i * 4 + 3] = 255;
                    }
                }
            } else {
                let p_refs: [Vec<&[f32]>; 3] = [
                    progs[0].used_bands.iter().map(|&b| ev.get_plane(b)).collect(),
                    progs[1].used_bands.iter().map(|&b| ev.get_plane(b)).collect(),
                    progs[2].used_bands.iter().map(|&b| ev.get_plane(b)).collect(),
                ];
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
                        rgba[i * 4] = ((ch[0] - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                        rgba[i * 4 + 1] =
                            ((ch[1] - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                        rgba[i * 4 + 2] =
                            ((ch[2] - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                        rgba[i * 4 + 3] = 255;
                    }
                }
            }
        }
        BandRequest::CustomExprMulti { progs } => {
            return Err(TilerError::BadRequest(format!(
                "unsupported expression count {} for visual image output (expected 1 or 3; use .tif, .npy, or .f32)",
                progs.len()
            )));
        }
        BandRequest::MultiBand { bands_1based } => {
            return Err(TilerError::BadRequest(format!(
                "unsupported bidx count {} for visual image output (expected 1 or 3 bands; use .tif, .npy, or .f32)",
                bands_1based.len()
            )));
        }
        BandRequest::Speckle {
            rescale_min,
            rescale_max,
            colormap,
            ..
        } => {
            let outs = ev.speckle_outputs.unwrap_or(&[]);
            if outs.len() == 1 {
                let inv =
                    255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]);
                for (i, &v) in outs[0][..npix].iter().enumerate() {
                    if !v.is_nan() {
                        rgba[i * 4..i * 4 + 4]
                            .copy_from_slice(&map_color(v, rescale_min[0], inv, *colormap));
                    }
                }
            } else if outs.len() >= 3 {
                let inv = [
                    255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]),
                    255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]),
                    255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]),
                ];
                for i in 0..npix {
                    let (r, g, b) = (outs[0][i], outs[1][i], outs[2][i]);
                    if !(r.is_nan() && g.is_nan() && b.is_nan()) {
                        rgba[i * 4] = if r.is_nan() {
                            0
                        } else {
                            ((r - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8
                        };
                        rgba[i * 4 + 1] = if g.is_nan() {
                            0
                        } else {
                            ((g - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8
                        };
                        rgba[i * 4 + 2] = if b.is_nan() {
                            0
                        } else {
                            ((b - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8
                        };
                        rgba[i * 4 + 3] = 255;
                    }
                }
            } else {
                return Err(TilerError::BadRequest(format!(
                    "unsupported band count {} for visual speckle image output (expected 1 or 3; use expression=sar_rgb, .tif, or .npy)",
                    outs.len()
                )));
            }
        }
        BandRequest::Pansharpen { .. } => unreachable!("handled by render_pansharpen_strips"),
    }
    if cf_single_lut.is_none()
        && let Some(cf) = color_formula
    {
        cf.apply_buffer_in_place(&mut rgba, 4);
    }
    Ok(encode_rgba_output(w, h, &rgba, format, return_mask))
}
