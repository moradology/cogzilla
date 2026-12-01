//! CPU rendering for RawF32/Npy and styled RGBA bbox outputs.

use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_kernel::{
    BandSource, ColorFormula, ColormapName, CustomColormap, OutputFormat, fast_db_from_power,
};

use crate::plan::RenderStyle;
use crate::encode::encode_styled_rgba_output;

use super::coord_map::BboxCoordMap;
use super::sampler::BboxSampler;

/// Three bands of band math painted as RGB: each channel's program evaluated a run of pixels
/// at a time on the row VM (which works each value as the one-pixel VM does), each sampled at
/// `(u_map, v_map)`, and rescaled by `rescale_min` and `inv`; a pixel with no place or a
/// channel without a value is left as it is. Kept out of line, away from the other renders.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn paint_rgb_band_math(
    progs: &[cogzilla_kernel::ExprProgram; 3],
    all_srcs: &[Vec<BandSource<'_>>],
    sample: &impl Fn(&BandSource<'_>, f32, f32) -> f32,
    coord_map: &BboxCoordMap,
    w: usize,
    h: usize,
    rescale_min: [f32; 3],
    inv: [f32; 3],
    rgba: &mut [u8],
) {
    const RUN: usize = 64;
    let npix = w * h;
    let mut rows = vec![[0.0f32; RUN]; 16];
    let mut scratch: Vec<[f32; RUN]> = Vec::new();
    let mut rgb = [[0.0f32; RUN]; 3];
    let mut u_run = [0.0f32; RUN];
    let mut v_run = [0.0f32; RUN];
    for start in (0..npix).step_by(RUN) {
        let n = RUN.min(npix - start);
        for t in 0..n {
            let i = start + t;
            let (u, v) = coord_map.uv(i % w, i / w, w, h);
            u_run[t] = u;
            v_run[t] = v;
        }
        for c in 0..3 {
            let srcs = &all_srcs[c];
            let nb = srcs.len().min(16);
            for t in 0..n {
                let (u, v) = (u_run[t], v_run[t]);
                for k in 0..nb {
                    rows[k][t] = if u.is_nan() { f32::NAN } else { sample(&srcs[k], u, v) };
                }
            }
            progs[c].eval_row_with_scratch::<RUN>(&rows[..nb], &mut scratch, &mut rgb[c]);
        }
        for t in 0..n {
            let i = start + t;
            let px = [rgb[0][t], rgb[1][t], rgb[2][t]];
            if u_run[t].is_nan() || px.iter().any(|v| v.is_nan()) {
                continue;
            }
            for c in 0..3 {
                rgba[i * 4 + c] = ((px[c] - rescale_min[c]) * inv[c]).clamp(0.0, 255.0) as u8;
            }
            rgba[i * 4 + 3] = 255;
        }
    }
}

fn write_f32_plane(out: &mut BytesMut, plane: &[f32]) {
    out.reserve(plane.len() * 4);
    for &v in plane {
        out.put_slice(&v.to_le_bytes());
    }
}

fn write_band_f32(sampler: &BboxSampler<'_>, out: &mut BytesMut, b1: u16) {
    let refs = sampler.band_refs(b1);
    let src = sampler.make_src(&refs);
    if let Some(p) = sampler.plane_of(&src) {
        write_f32_plane(out, &p[..sampler.w * sampler.h]);
    } else {
        out.reserve(sampler.w * sampler.h * 4);
        sampler.coord_map.for_each_uv(sampler.w, sampler.h, |_, u, v| {
            out.put_slice(&sampler.sample(&src, u, v).to_le_bytes());
        });
    }
}

fn inv_rgb(rescale_min: [f32; 3], rescale_max: [f32; 3]) -> [f32; 3] {
    [
        255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]),
        255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]),
        255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]),
    ]
}

fn colorize_plane(
    rgba: &mut [u8],
    plane: &[f32],
    rescale: (f32, f32),
    colormap: ColormapName,
    map_color: &impl Fn(f32, f32, f32, ColormapName) -> [u8; 4],
) {
    let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
    for (i, &v) in plane.iter().enumerate() {
        if !v.is_nan() {
            rgba[i * 4..i * 4 + 4].copy_from_slice(&map_color(v, rescale.0, inv, colormap));
        }
    }
}

pub(super) fn render_cpu_raw_f32(
    sampler: &BboxSampler<'_>,
    bands: &RenderStyle,
    custom_lut: Option<&CustomColormap>,
) -> Bytes {
    let npix = sampler.w * sampler.h;
    let mut out = BytesMut::with_capacity(npix * 4);
    match bands {
        RenderStyle::Dem {
            band_1based,
            algorithm,
            rescale,
            colormap,
            math,
        } => {
            let refs = sampler.band_refs(*band_1based);
            let math_refs = sampler.dem_math_refs(math.as_ref());
            let src = match &math_refs {
                Some(blocks) => sampler.make_raw_src(blocks),
                None => sampler.make_src(&refs),
            };
            if algorithm.is_colorized_rgba() {
                let pixels = sampler.eval_dem_shaded_relief(
                    &src, *algorithm, *rescale, *colormap, custom_lut,
                );
                let mut g_plane = Vec::with_capacity(npix * 4);
                let mut b_plane = Vec::with_capacity(npix * 4);
                out.reserve(npix * 8);
                for [r, g, b, a] in pixels {
                    if a == 0 {
                        out.put_slice(&f32::NAN.to_le_bytes());
                        g_plane.extend_from_slice(&f32::NAN.to_le_bytes());
                        b_plane.extend_from_slice(&f32::NAN.to_le_bytes());
                    } else {
                        out.put_slice(&(r as f32).to_le_bytes());
                        g_plane.extend_from_slice(&(g as f32).to_le_bytes());
                        b_plane.extend_from_slice(&(b as f32).to_le_bytes());
                    }
                }
                out.put_slice(&g_plane);
                out.put_slice(&b_plane);
            } else {
                write_f32_plane(&mut out, &sampler.eval_dem_scalar_plane(&src, *algorithm));
            }
        }
        RenderStyle::SingleBand { band_1based, .. } => write_band_f32(sampler, &mut out, *band_1based),
        RenderStyle::Terrain {
            band_1based,
            algorithm,
            math,
        } => {
            let refs = sampler.band_refs(*band_1based);
            let math_refs = sampler.dem_math_refs(math.as_ref());
            let src = match &math_refs {
                Some(blocks) => sampler.make_raw_src(blocks),
                None => sampler.make_src(&refs),
            };
            let mut g_plane = Vec::with_capacity(npix * 4);
            let mut b_plane = Vec::with_capacity(npix * 4);
            out.reserve(npix * 8);
            let [miss_r, miss_g, miss_b] = cogzilla_kernel::terrain_missing_planes(*algorithm);
            sampler.coord_map.for_each_uv(sampler.w, sampler.h, |_, u, v| {
                let elev = sampler.sample(&src, u, v);
                if elev.is_nan() {
                    out.put_slice(&miss_r.to_le_bytes());
                    g_plane.extend_from_slice(&miss_g.to_le_bytes());
                    b_plane.extend_from_slice(&miss_b.to_le_bytes());
                } else {
                    let [r, g, b] = cogzilla_kernel::encode_terrain_pixel(*algorithm, elev);
                    out.put_slice(&(r as f32).to_le_bytes());
                    g_plane.extend_from_slice(&(g as f32).to_le_bytes());
                    b_plane.extend_from_slice(&(b as f32).to_le_bytes());
                }
            });
            out.put_slice(&g_plane);
            out.put_slice(&b_plane);
        }
        RenderStyle::ExprVm { prog, .. } => {
            write_f32_plane(&mut out, &sampler.eval_expr_plane(prog));
        }
        RenderStyle::ExprRgb { progs, .. } => {
            for prog in progs {
                write_f32_plane(&mut out, &sampler.eval_expr_plane(prog));
            }
        }
        RenderStyle::ExprMulti { progs } => {
            for prog in progs {
                write_f32_plane(&mut out, &sampler.eval_expr_plane(prog));
            }
        }
        RenderStyle::Spectral {
            expr, bands_1based, ..
        } => {
            write_f32_plane(&mut out, &sampler.eval_spectral_plane(*expr, bands_1based));
        }
        RenderStyle::LuptonRgb {
            bands_1based,
            params,
        } => {
            let r0 = sampler.band_refs(bands_1based[0]);
            let r1 = sampler.band_refs(bands_1based[1]);
            let r2 = sampler.band_refs(bands_1based[2]);
            let (s0, s1, s2) = (
                sampler.make_src(&r0),
                sampler.make_src(&r1),
                sampler.make_src(&r2),
            );
            let mut g_plane = Vec::with_capacity(npix * 4);
            let mut b_plane = Vec::with_capacity(npix * 4);
            out.reserve(npix * 8);
            sampler.coord_map.for_each_uv(sampler.w, sampler.h, |_, u, v| {
                let (r, g, b) = (
                    sampler.sample(&s0, u, v),
                    sampler.sample(&s1, u, v),
                    sampler.sample(&s2, u, v),
                );
                if !r.is_finite() && !g.is_finite() && !b.is_finite() {
                    out.put_slice(&f32::NAN.to_le_bytes());
                    g_plane.extend_from_slice(&f32::NAN.to_le_bytes());
                    b_plane.extend_from_slice(&f32::NAN.to_le_bytes());
                } else {
                    let [rf, gf, bf] = cogzilla_kernel::lupton_rgb_f32(
                        if r.is_finite() { r } else { s0.nodata_fill() },
                        if g.is_finite() { g } else { s1.nodata_fill() },
                        if b.is_finite() { b } else { s2.nodata_fill() },
                        params,
                    );
                    out.put_slice(&rf.to_le_bytes());
                    g_plane.extend_from_slice(&gf.to_le_bytes());
                    b_plane.extend_from_slice(&bf.to_le_bytes());
                }
            });
            out.put_slice(&g_plane);
            out.put_slice(&b_plane);
        }
        RenderStyle::Rgb { bands_1based, .. } => {
            for &b1 in bands_1based {
                write_band_f32(sampler, &mut out, b1);
            }
        }
        RenderStyle::MultiBand { bands_1based } => {
            for &b1 in bands_1based {
                write_band_f32(sampler, &mut out, b1);
            }
        }
        RenderStyle::SarRgb { bands_1based, .. } => {
            let r0 = sampler.band_refs(bands_1based[0]);
            let r1 = sampler.band_refs(bands_1based[1]);
            let (s0, s1) = (sampler.make_src(&r0), sampler.make_src(&r1));
            let mut vh_plane = Vec::with_capacity(npix * 4);
            let mut diff_plane = Vec::with_capacity(npix * 4);
            out.reserve(npix * 8);
            sampler.coord_map.for_each_uv(sampler.w, sampler.h, |_, u, v| {
                let vv = fast_db_from_power(sampler.sample(&s0, u, v));
                let vh = fast_db_from_power(sampler.sample(&s1, u, v));
                out.put_slice(&vv.to_le_bytes());
                vh_plane.extend_from_slice(&vh.to_le_bytes());
                diff_plane.extend_from_slice(&(vv - vh).to_le_bytes());
            });
            out.put_slice(&vh_plane);
            out.put_slice(&diff_plane);
        }
        RenderStyle::Speckle {
            bands_1based,
            algorithm,
            post,
            ..
        } => {
            for plane in &sampler.eval_speckle_planes(bands_1based, *algorithm, *post) {
                write_f32_plane(&mut out, &plane[..npix]);
            }
        }
        RenderStyle::Pansharpen {
            bands_1based,
            band_count,
            params,
            ms_resample,
            ..
        } => {
            for plane in
                &sampler.eval_pansharpen_planes(bands_1based, *band_count, params, *ms_resample)
            {
                write_f32_plane(&mut out, &plane[..npix]);
            }
        }
        RenderStyle::Complex {
            band_1based, mode, ..
        } => {
            write_f32_plane(&mut out, &sampler.eval_complex_plane(*band_1based, *mode)[..npix]);
        }
        RenderStyle::ComplexCoherence {
            bands_1based,
            window,
            ..
        } => {
            write_f32_plane(
                &mut out,
                &sampler.eval_complex_coherence_plane(*bands_1based, *window)[..npix],
            );
        }
        RenderStyle::Vector { .. } => {}
    }
    out.freeze()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_cpu_rgba(
    sampler: &BboxSampler<'_>,
    bands: &RenderStyle,
    format: OutputFormat,
    return_mask: bool,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    continuous_alpha: Option<&[f32]>,
) -> Bytes {
    let w = sampler.w;
    let h = sampler.h;
    let npix = w * h;
    let cf_single_lut: Option<[u8; 256]> = if custom_lut.is_none()
        && (matches!(
            bands,
            RenderStyle::SingleBand { .. }
                | RenderStyle::Complex { .. }
                | RenderStyle::ComplexCoherence { .. }
                | RenderStyle::ExprVm { .. }
                | RenderStyle::Spectral { .. }
                | RenderStyle::Speckle { .. }
        ) || matches!(bands, RenderStyle::Dem { algorithm, .. } if !algorithm.is_colorized_rgba()))
    {
        color_formula.map(|cf| {
            let mut t = [0u8; 256];
            for (i, slot) in t.iter_mut().enumerate() {
                let mut px = [i as u8, i as u8, i as u8, 255];
                cf.apply_buffer_in_place(&mut px, 4);
                *slot = px[0];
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
            default_cmap.lut().rgba_u32[idx].to_le_bytes()
        }
    };

    let mut rgba = vec![0u8; npix * 4];
    match bands {
        RenderStyle::SingleBand {
            band_1based,
            rescale,
            colormap,
        } => {
            let refs = sampler.band_refs(*band_1based);
            let src = sampler.make_src(&refs);
            if let Some(p) = sampler.plane_of(&src) {
                colorize_plane(&mut rgba, &p[..npix], *rescale, *colormap, &map_color);
            } else {
                let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
                sampler.coord_map.for_each_uv(w, h, |i, u, v| {
                    let val = sampler.sample(&src, u, v);
                    if !val.is_nan() {
                        rgba[i * 4..i * 4 + 4]
                            .copy_from_slice(&map_color(val, rescale.0, inv, *colormap));
                    }
                });
            }
        }
        RenderStyle::Terrain {
            band_1based,
            algorithm,
            math,
        } => {
            let refs = sampler.band_refs(*band_1based);
            let math_refs = sampler.dem_math_refs(math.as_ref());
            let src = match &math_refs {
                Some(blocks) => sampler.make_raw_src(blocks),
                None => sampler.make_src(&refs),
            };
            // A `nodata_height` is written here as data. A pixel left clear takes its colour in
            // `encode_styled_rgba_output`.
            let missing = cogzilla_kernel::terrain_missing_rgba(*algorithm);
            sampler.coord_map.for_each_uv(w, h, |i, u, v| {
                let val = sampler.sample(&src, u, v);
                if !val.is_nan() {
                    let [r, g, b] = cogzilla_kernel::encode_terrain_pixel(*algorithm, val);
                    rgba[i * 4..i * 4 + 4].copy_from_slice(&[r, g, b, 255]);
                } else if missing[3] != 0 {
                    rgba[i * 4..i * 4 + 4].copy_from_slice(&missing);
                }
            });
        }
        RenderStyle::Dem {
            band_1based,
            algorithm,
            rescale,
            colormap,
            math,
        } => {
            let refs = sampler.band_refs(*band_1based);
            let math_refs = sampler.dem_math_refs(math.as_ref());
            let src = match &math_refs {
                Some(blocks) => sampler.make_raw_src(blocks),
                None => sampler.make_src(&refs),
            };
            if algorithm.is_colorized_rgba() {
                let pixels = sampler.eval_dem_shaded_relief(
                    &src, *algorithm, *rescale, *colormap, custom_lut,
                );
                for (i, c) in pixels.iter().enumerate() {
                    rgba[i * 4..i * 4 + 4].copy_from_slice(c);
                }
            } else {
                let plane = sampler.eval_dem_scalar_plane(&src, *algorithm);
                colorize_plane(&mut rgba, &plane, *rescale, *colormap, &map_color);
            }
        }
        RenderStyle::Rgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let r0 = sampler.band_refs(bands_1based[0]);
            let r1 = sampler.band_refs(bands_1based[1]);
            let r2 = sampler.band_refs(bands_1based[2]);
            let (s0, s1, s2) = (
                sampler.make_src(&r0),
                sampler.make_src(&r1),
                sampler.make_src(&r2),
            );
            let inv = inv_rgb(*rescale_min, *rescale_max);
            let fill = [s0.nodata_fill(), s1.nodata_fill(), s2.nodata_fill()];
            let paint_px = |dst: &mut [u8], r: f32, g: f32, b: f32| {
                if !(r.is_nan() && g.is_nan() && b.is_nan()) {
                    let r = if r.is_nan() { fill[0] } else { r };
                    let g = if g.is_nan() { fill[1] } else { g };
                    let b = if b.is_nan() { fill[2] } else { b };
                    dst[0] = ((r - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                    dst[1] = ((g - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                    dst[2] = ((b - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                    dst[3] = 255;
                }
            };
            if let (Some(p0), Some(p1), Some(p2)) = (
                sampler.plane_of(&s0),
                sampler.plane_of(&s1),
                sampler.plane_of(&s2),
            ) {
                let px = rgba[..npix * 4].chunks_exact_mut(4);
                for (((o, &r), &g), &b) in px.zip(&p0[..npix]).zip(&p1[..npix]).zip(&p2[..npix]) {
                    paint_px(o, r, g, b);
                }
            } else {
                sampler.coord_map.for_each_uv(w, h, |i, u, v| {
                    paint_px(
                        &mut rgba[i * 4..i * 4 + 4],
                        sampler.sample(&s0, u, v),
                        sampler.sample(&s1, u, v),
                        sampler.sample(&s2, u, v),
                    );
                });
            }
        }
        RenderStyle::SarRgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let r0 = sampler.band_refs(bands_1based[0]);
            let r1 = sampler.band_refs(bands_1based[1]);
            let (s0, s1) = (sampler.make_src(&r0), sampler.make_src(&r1));
            let inv = inv_rgb(*rescale_min, *rescale_max);
            sampler.coord_map.for_each_uv(w, h, |i, u, v| {
                let vv = fast_db_from_power(sampler.sample(&s0, u, v));
                let vh = fast_db_from_power(sampler.sample(&s1, u, v));
                if !vv.is_nan() && !vh.is_nan() {
                    rgba[i * 4] = ((vv - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 1] = ((vh - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 2] =
                        (((vv - vh) - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 3] = 255;
                }
            });
        }
        RenderStyle::ExprVm {
            prog,
            rescale,
            colormap,
        } => {
            let plane = sampler.eval_expr_plane(prog);
            colorize_plane(&mut rgba, &plane, *rescale, *colormap, &map_color);
        }
        RenderStyle::ExprRgb {
            progs,
            rescale_min,
            rescale_max,
        } => {
            let inv = inv_rgb(*rescale_min, *rescale_max);
            if progs.iter().any(|p| p.halo_pixels() > 0) {
                let ch_planes: [Vec<f32>; 3] =
                    std::array::from_fn(|c| sampler.eval_expr_plane(&progs[c]));
                for i in 0..npix {
                    let (r, g, b) = (ch_planes[0][i], ch_planes[1][i], ch_planes[2][i]);
                    if r.is_nan() || g.is_nan() || b.is_nan() {
                        continue;
                    }
                    rgba[i * 4] = ((r - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 1] = ((g - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 2] = ((b - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 3] = 255;
                }
            } else {
                let all_refs: Vec<Vec<_>> = progs
                    .iter()
                    .map(|prog| {
                        prog.used_bands
                            .iter()
                            .map(|&b| sampler.band_refs(b))
                            .collect()
                    })
                    .collect();
                let all_srcs: Vec<Vec<_>> = all_refs
                    .iter()
                    .map(|rvec| rvec.iter().map(|r| sampler.make_src(r)).collect())
                    .collect();
                let sample_fn = |src: &cogzilla_kernel::BandSource<'_>, u: f32, v: f32| {
                    sampler.sample(src, u, v)
                };
                paint_rgb_band_math(
                    progs,
                    &all_srcs,
                    &sample_fn,
                    sampler.coord_map,
                    w,
                    h,
                    *rescale_min,
                    inv,
                    &mut rgba,
                );
            }
        }
        RenderStyle::Spectral {
            expr,
            bands_1based,
            rescale,
            colormap,
        } => {
            let plane = sampler.eval_spectral_plane(*expr, bands_1based);
            colorize_plane(&mut rgba, &plane, *rescale, *colormap, &map_color);
        }
        RenderStyle::LuptonRgb {
            bands_1based,
            params,
        } => {
            let r0 = sampler.band_refs(bands_1based[0]);
            let r1 = sampler.band_refs(bands_1based[1]);
            let r2 = sampler.band_refs(bands_1based[2]);
            let (s0, s1, s2) = (
                sampler.make_src(&r0),
                sampler.make_src(&r1),
                sampler.make_src(&r2),
            );
            let fill = [s0.nodata_fill(), s1.nodata_fill(), s2.nodata_fill()];
            sampler.coord_map.for_each_uv(w, h, |i, u, v| {
                let (r, g, b) = (
                    sampler.sample(&s0, u, v),
                    sampler.sample(&s1, u, v),
                    sampler.sample(&s2, u, v),
                );
                if r.is_finite() || g.is_finite() || b.is_finite() {
                    let [ru, gu, bu] = cogzilla_kernel::lupton_rgb_u8(
                        if r.is_finite() { r } else { fill[0] },
                        if g.is_finite() { g } else { fill[1] },
                        if b.is_finite() { b } else { fill[2] },
                        params,
                    );
                    rgba[i * 4..i * 4 + 4].copy_from_slice(&[ru, gu, bu, 255]);
                }
            });
        }
        RenderStyle::Pansharpen {
            bands_1based,
            band_count,
            params,
            ms_resample,
            rescale_min,
            rescale_max,
        } => {
            let inv = inv_rgb(*rescale_min, *rescale_max);
            let [r_plane, g_plane, b_plane] =
                sampler.eval_pansharpen_planes(bands_1based, *band_count, params, *ms_resample);
            for i in 0..npix {
                let (ro, go, bo) = (r_plane[i], g_plane[i], b_plane[i]);
                if !(ro.is_nan() || go.is_nan() || bo.is_nan()) {
                    rgba[i * 4] = ((ro - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 1] = ((go - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 2] = ((bo - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 3] = 255;
                }
            }
        }
        RenderStyle::MultiBand { .. }
        | RenderStyle::ExprMulti { .. }
        | RenderStyle::Vector { .. } => {}
        RenderStyle::Speckle {
            bands_1based,
            algorithm,
            post,
            rescale_min,
            rescale_max,
            colormap,
        } => {
            let planes = sampler.eval_speckle_planes(bands_1based, *algorithm, *post);
            if planes.len() == 1 {
                colorize_plane(
                    &mut rgba,
                    &planes[0][..npix],
                    (rescale_min[0], rescale_max[0]),
                    *colormap,
                    &map_color,
                );
            } else if planes.len() >= 3 {
                let inv = inv_rgb(*rescale_min, *rescale_max);
                for i in 0..npix {
                    let (r, g, b) = (planes[0][i], planes[1][i], planes[2][i]);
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
            }
        }
        RenderStyle::Complex {
            band_1based,
            mode,
            rescale,
            colormap,
        } => {
            let plane = sampler.eval_complex_plane(*band_1based, *mode);
            colorize_plane(&mut rgba, &plane[..npix], *rescale, *colormap, &map_color);
        }
        RenderStyle::ComplexCoherence {
            bands_1based,
            window,
            rescale,
            colormap,
        } => {
            let plane = sampler.eval_complex_coherence_plane(*bands_1based, *window);
            colorize_plane(&mut rgba, &plane[..npix], *rescale, *colormap, &map_color);
        }
    }

    if cf_single_lut.is_none()
        && let Some(cf) = color_formula
    {
        cf.apply_buffer_in_place(&mut rgba, 4);
    }

    if let Some(alpha) = continuous_alpha {
        cogzilla_kernel::apply_continuous_alpha_to_rgba(&mut rgba, alpha);
    }

    encode_styled_rgba_output(bands, w, h, &rgba, format, return_mask)
}
