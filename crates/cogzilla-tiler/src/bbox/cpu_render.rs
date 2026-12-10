//! CPU rendering for RawF32/Npy and styled RGBA bbox outputs.

use cogzilla_rt::work::{CancelProbe, WorkError};
use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_kernel::{
    BandSource, ColorFormula, CustomColormapLookup, OutputFormat, fast_db_from_power,
};

use crate::plan::RenderStyle;
use crate::encode::encode_rgba_output;

use super::sampler::BboxSampler;

/// Three bands of band math painted as RGB: each channel's program evaluated a run of pixels
/// at a time on the row VM (which works each value as the one-pixel VM does), each sampled at
/// `(u_map, v_map)`, and rescaled by `rescale_min` and `inv`; a pixel with no place or a
/// channel without a value is left as it is. Kept out of line, away from the other renders.
#[inline(never)]
fn paint_rgb_band_math(
    progs: &[crate::shims::ExprProgram; 3],
    all_srcs: &[Vec<BandSource<'_>>],
    sampler: &BboxSampler<'_>,
    rescale_min: [f32; 3],
    inv: [f32; 3],
    rgba: &mut [u8],
) {
    const RUN: usize = 64;
    let w = sampler.w;
    let h = sampler.h;
    let npix = w * h;
    let mut rows = vec![[0.0f32; RUN]; 16];
    let mut scratch = crate::shims::RowScratch::<RUN>::new();
    let mut rgb = [[0.0f32; RUN]; 3];
    let mut u_run = [0.0f32; RUN];
    let mut v_run = [0.0f32; RUN];
    for start in (0..npix).step_by(RUN) {
        let n = RUN.min(npix - start);
        for t in 0..n {
            let i = start + t;
            let (u, v) = sampler.coord_map.uv(i % w, i / w, w, h);
            u_run[t] = u;
            v_run[t] = v;
        }
        for c in 0..3 {
            let srcs = &all_srcs[c];
            let nb = srcs.len().min(16);
            for t in 0..n {
                let (u, v) = (u_run[t], v_run[t]);
                for k in 0..nb {
                    rows[k][t] = if u.is_nan() { f32::NAN } else { sampler.sample(&srcs[k], u, v) };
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
    let start = out.len();
    out.resize(start + plane.len() * 4, 0);
    for (dst, &v) in out[start..].chunks_exact_mut(4).zip(plane) {
        dst.copy_from_slice(&v.to_le_bytes());
    }
}

fn write_band_f32(probe: &CancelProbe, sampler: &BboxSampler<'_>, out: &mut BytesMut, b1: u16) -> Result<(), WorkError> {
    probe.check()?;
    let refs = sampler.band_refs(b1);
    let src = sampler.make_src(&refs);
    if let Some(p) = sampler.plane_of(&src) {
        write_f32_plane(out, &p[..sampler.w * sampler.h]);
    } else {
        out.reserve(sampler.w * sampler.h * 4);
        sampler.coord_map.for_each_uv_checked(probe, sampler.w, sampler.h, |_, u, v| {
            out.put_slice(&sampler.sample(&src, u, v).to_le_bytes());
        })?;
    }
    Ok(())
}

fn inv_rgb(rescale_min: [f32; 3], rescale_max: [f32; 3]) -> [f32; 3] {
    [
        255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]),
        255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]),
        255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]),
    ]
}

struct ThreePlaneWriter<'a> {
    r: &'a mut BytesMut,
    g: Vec<u8>,
    b: Vec<u8>,
}

impl<'a> ThreePlaneWriter<'a> {
    fn new(out: &'a mut BytesMut, npix: usize) -> Self {
        out.reserve(npix * 8);
        Self {
            r: out,
            g: Vec::with_capacity(npix * 4),
            b: Vec::with_capacity(npix * 4),
        }
    }

    #[inline]
    fn push(&mut self, rgb: [f32; 3]) {
        self.r.put_slice(&rgb[0].to_le_bytes());
        self.g.extend_from_slice(&rgb[1].to_le_bytes());
        self.b.extend_from_slice(&rgb[2].to_le_bytes());
    }

    fn finish(self) {
        self.r.put_slice(&self.g);
        self.r.put_slice(&self.b);
    }
}

fn with_dem_src<R>(
    sampler: &BboxSampler<'_>,
    band_1based: u16,
    math: Option<&crate::shims::ExprProgram>,
    f: impl FnOnce(&cogzilla_kernel::BandSource<'_>) -> R,
) -> R {
    let refs = sampler.band_refs(band_1based);
    let math_refs = sampler.dem_math_refs(math);
    let src = match &math_refs {
        Some(blocks) => sampler.make_raw_src(blocks),
        None => sampler.make_src(&refs),
    };
    f(&src)
}

#[inline]
fn write_rgb_px(dst: &mut [u8], rgb: [f32; 3], rescale_min: [f32; 3], inv: [f32; 3]) {
    dst[0] = ((rgb[0] - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
    dst[1] = ((rgb[1] - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
    dst[2] = ((rgb[2] - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
    dst[3] = 255;
}

fn paint_rgb_planes_strict(
    rgba: &mut [u8],
    planes: [&[f32]; 3],
    rescale_min: [f32; 3],
    rescale_max: [f32; 3],
) {
    let inv = inv_rgb(rescale_min, rescale_max);
    for (i, dst) in rgba.chunks_exact_mut(4).enumerate() {
        let (r, g, b) = (planes[0][i], planes[1][i], planes[2][i]);
        if !(r.is_nan() || g.is_nan() || b.is_nan()) {
            write_rgb_px(dst, [r, g, b], rescale_min, inv);
        }
    }
}

pub(super) fn render_cpu_raw_f32(
    sampler: &BboxSampler<'_>,
    bands: &RenderStyle,
    custom_lut: Option<&CustomColormapLookup>,
) -> Result<Bytes, WorkError> {
    let probe = &sampler.probe;
    let npix = sampler.w * sampler.h;
    let mut out = BytesMut::with_capacity(npix * 4);
    match bands {
        RenderStyle::Dem {
            band_1based,
            algorithm,
            rescale,
            colormap,
            math,
        } => with_dem_src(sampler, *band_1based, math.as_ref(), |src| {
            if algorithm.is_colorized_rgba() {
                let pixels = sampler.eval_dem_shaded_relief(
                    src, *algorithm, *rescale, *colormap, custom_lut,
                );
                let mut w3 = ThreePlaneWriter::new(&mut out, npix);
                for [r, g, b, a] in pixels {
                    w3.push(if a == 0 { [f32::NAN; 3] } else { [r as f32, g as f32, b as f32] });
                }
                w3.finish();
            } else {
                write_f32_plane(&mut out, &sampler.eval_dem_scalar_plane(src, *algorithm));
            }
        }),
        RenderStyle::SingleBand { band_1based, .. } => write_band_f32(probe, sampler, &mut out, *band_1based)?,
        RenderStyle::Terrain {
            band_1based,
            algorithm,
            math,
        } => with_dem_src(sampler, *band_1based, math.as_ref(), |src| {
            let mut w3 = ThreePlaneWriter::new(&mut out, npix);
            let miss = cogzilla_kernel::terrain_missing_planes(*algorithm);
            sampler.for_each_nearest_or_sample(src, |_, elev| {
                w3.push(cogzilla_kernel::terrain_sample_f32(*algorithm, elev, 255, miss));
            });
            w3.finish();
        }),
        RenderStyle::ExprVm { prog, .. } => {
            write_f32_plane(&mut out, &sampler.eval_expr_plane(prog));
        }
        RenderStyle::ExprRgb { progs, .. } => {
            for prog in progs {
                probe.check()?;
                write_f32_plane(&mut out, &sampler.eval_expr_plane(prog));
            }
        }
        RenderStyle::ExprMulti { progs } => {
            for prog in progs {
                probe.check()?;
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
            let (s0, s1, s2) = (sampler.make_src(&r0), sampler.make_src(&r1), sampler.make_src(&r2));
            let mut w3 = ThreePlaneWriter::new(&mut out, npix);
            sampler.coord_map.for_each_uv_checked(probe, sampler.w, sampler.h, |_, u, v| {
                let (r, g, b) = (
                    sampler.sample(&s0, u, v),
                    sampler.sample(&s1, u, v),
                    sampler.sample(&s2, u, v),
                );
                w3.push(if !r.is_finite() && !g.is_finite() && !b.is_finite() {
                    [f32::NAN; 3]
                } else {
                    cogzilla_kernel::lupton_rgb_f32(
                        if r.is_finite() { r } else { s0.nodata_fill() },
                        if g.is_finite() { g } else { s1.nodata_fill() },
                        if b.is_finite() { b } else { s2.nodata_fill() },
                        params,
                    )
                });
            })?;
            w3.finish();
        }
        RenderStyle::Rgb { bands_1based, .. } => {
            for &b1 in bands_1based {
                write_band_f32(probe, sampler, &mut out, b1)?;
            }
        }
        RenderStyle::MultiBand { bands_1based } => {
            for &b1 in bands_1based {
                write_band_f32(probe, sampler, &mut out, b1)?;
            }
        }
        RenderStyle::SarRgb { bands_1based, .. } => {
            let r0 = sampler.band_refs(bands_1based[0]);
            let r1 = sampler.band_refs(bands_1based[1]);
            let (s0, s1) = (sampler.make_src(&r0), sampler.make_src(&r1));
            let mut w3 = ThreePlaneWriter::new(&mut out, npix);
            sampler.coord_map.for_each_uv_checked(probe, sampler.w, sampler.h, |_, u, v| {
                let vv = fast_db_from_power(sampler.sample(&s0, u, v));
                let vh = fast_db_from_power(sampler.sample(&s1, u, v));
                w3.push([vv, vh, vv - vh]);
            })?;
            w3.finish();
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
    Ok(out.freeze())
}

pub(super) fn render_cpu_rgba(
    sampler: &BboxSampler<'_>,
    bands: &RenderStyle,
    format: OutputFormat,
    return_mask: bool,
    custom_lut: Option<&CustomColormapLookup>,
    color_formula: Option<&ColorFormula>,
    continuous_alpha: Option<&[f32]>,
) -> Result<Bytes, WorkError> {
    let probe = &sampler.probe;
    let w = sampler.w;
    let h = sampler.h;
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
        } => {
            let refs = sampler.band_refs(*band_1based);
            let src = sampler.make_src(&refs);
            let colorizer = colorizer_for(*rescale, *colormap);
            if let Some(p) = sampler.plane_of(&src) {
                colorizer.colorize_into(&mut rgba, &p[..npix]);
            } else {
                sampler.coord_map.for_each_uv_checked(probe, w, h, |i, u, v| {
                    rgba[i * 4..i * 4 + 4].copy_from_slice(&colorizer.rgba(sampler.sample(&src, u, v)));
                })?;
            }
            formula_applied = true;
        }
        RenderStyle::Terrain {
            band_1based,
            algorithm,
            math,
        } => {
            // Defer nodata_height fill until after `color_formula` so formulas cannot corrupt
            // packed nodata elevations.
            let missing = if color_formula.is_some() {
                [0; 4]
            } else {
                cogzilla_kernel::terrain_missing_rgba(*algorithm)
            };
            with_dem_src(sampler, *band_1based, math.as_ref(), |src| {
                sampler.for_each_nearest_or_sample(src, |i, val| {
                    rgba[i * 4..i * 4 + 4].copy_from_slice(&cogzilla_kernel::terrain_sample_rgba(
                        *algorithm, val, 255, missing,
                    ));
                });
            });
        }
        RenderStyle::Dem {
            band_1based,
            algorithm,
            rescale,
            colormap,
            math,
        } => with_dem_src(sampler, *band_1based, math.as_ref(), |src| {
            if algorithm.is_colorized_rgba() {
                let pixels = sampler.eval_dem_shaded_relief(
                    src, *algorithm, *rescale, *colormap, custom_lut,
                );
                for (i, c) in pixels.iter().enumerate() {
                    rgba[i * 4..i * 4 + 4].copy_from_slice(c);
                }
            } else {
                let plane = sampler.eval_dem_scalar_plane(src, *algorithm);
                colorizer_for(*rescale, *colormap).colorize_into(&mut rgba, &plane);
                formula_applied = true;
            }
        }),
        RenderStyle::Rgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let r0 = sampler.band_refs(bands_1based[0]);
            let r1 = sampler.band_refs(bands_1based[1]);
            let r2 = sampler.band_refs(bands_1based[2]);
            let (s0, s1, s2) = (sampler.make_src(&r0), sampler.make_src(&r1), sampler.make_src(&r2));
            let inv = inv_rgb(*rescale_min, *rescale_max);
            let fill = [s0.nodata_fill(), s1.nodata_fill(), s2.nodata_fill()];
            let paint_px = |dst: &mut [u8], r: f32, g: f32, b: f32| {
                if !(r.is_nan() && g.is_nan() && b.is_nan()) {
                    write_rgb_px(
                        dst,
                        [
                            if r.is_nan() { fill[0] } else { r },
                            if g.is_nan() { fill[1] } else { g },
                            if b.is_nan() { fill[2] } else { b },
                        ],
                        *rescale_min,
                        inv,
                    );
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
                sampler.coord_map.for_each_uv_checked(probe, w, h, |i, u, v| {
                    paint_px(
                        &mut rgba[i * 4..i * 4 + 4],
                        sampler.sample(&s0, u, v),
                        sampler.sample(&s1, u, v),
                        sampler.sample(&s2, u, v),
                    );
                })?;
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
            sampler.coord_map.for_each_uv_checked(probe, w, h, |i, u, v| {
                let vv = fast_db_from_power(sampler.sample(&s0, u, v));
                let vh = fast_db_from_power(sampler.sample(&s1, u, v));
                if !vv.is_nan() && !vh.is_nan() {
                    write_rgb_px(&mut rgba[i * 4..i * 4 + 4], [vv, vh, vv - vh], *rescale_min, inv);
                }
            })?;
        }
        RenderStyle::ExprVm { prog, rescale, colormap } => {
            let plane = sampler.eval_expr_plane(prog);
            colorizer_for(*rescale, *colormap).colorize_into(&mut rgba, &plane);
            formula_applied = true;
        }
        RenderStyle::ExprRgb {
            progs,
            rescale_min,
            rescale_max,
        } => {
            if progs.iter().any(|p| p.halo_pixels() > 0) {
                let ch: [Vec<f32>; 3] = std::array::from_fn(|c| sampler.eval_expr_plane(&progs[c]));
                paint_rgb_planes_strict(&mut rgba, [&ch[0], &ch[1], &ch[2]], *rescale_min, *rescale_max);
            } else {
                let inv = inv_rgb(*rescale_min, *rescale_max);
                let all_refs: Vec<Vec<_>> = progs
                    .iter()
                    .map(|prog| prog.used_bands.iter().map(|&b| sampler.band_refs(b)).collect())
                    .collect();
                let all_srcs: Vec<Vec<_>> = all_refs
                    .iter()
                    .map(|rvec| rvec.iter().map(|r| sampler.make_src(r)).collect())
                    .collect();
                paint_rgb_band_math(progs, &all_srcs, sampler, *rescale_min, inv, &mut rgba);
            }
        }
        RenderStyle::Spectral { expr, bands_1based, rescale, colormap } => {
            let plane = sampler.eval_spectral_plane(*expr, bands_1based);
            colorizer_for(*rescale, *colormap).colorize_into(&mut rgba, &plane);
            formula_applied = true;
        }
        RenderStyle::LuptonRgb {
            bands_1based,
            params,
        } => {
            let r0 = sampler.band_refs(bands_1based[0]);
            let r1 = sampler.band_refs(bands_1based[1]);
            let r2 = sampler.band_refs(bands_1based[2]);
            let (s0, s1, s2) = (sampler.make_src(&r0), sampler.make_src(&r1), sampler.make_src(&r2));
            let fill = [s0.nodata_fill(), s1.nodata_fill(), s2.nodata_fill()];
            sampler.coord_map.for_each_uv_checked(probe, w, h, |i, u, v| {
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
            })?;
        }
        RenderStyle::Pansharpen {
            bands_1based,
            band_count,
            params,
            ms_resample,
            rescale_min,
            rescale_max,
        } => {
            let [r_plane, g_plane, b_plane] =
                sampler.eval_pansharpen_planes(bands_1based, *band_count, params, *ms_resample);
            paint_rgb_planes_strict(&mut rgba, [&r_plane, &g_plane, &b_plane], *rescale_min, *rescale_max);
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
                colorizer_for((rescale_min[0], rescale_max[0]), *colormap)
                    .colorize_into(&mut rgba, &planes[0][..npix]);
                formula_applied = true;
            } else if planes.len() >= 3 {
                let inv = inv_rgb(*rescale_min, *rescale_max);
                for (i, dst) in rgba[..npix * 4].chunks_exact_mut(4).enumerate() {
                    let (r, g, b) = (planes[0][i], planes[1][i], planes[2][i]);
                    if !(r.is_nan() && g.is_nan() && b.is_nan()) {
                        let ch = |v: f32, c: usize| {
                            if v.is_nan() { 0 } else { ((v - rescale_min[c]) * inv[c]).clamp(0.0, 255.0) as u8 }
                        };
                        dst.copy_from_slice(&[ch(r, 0), ch(g, 1), ch(b, 2), 255]);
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
            colorizer_for(*rescale, *colormap).colorize_into(&mut rgba, &plane[..npix]);
            formula_applied = true;
        }
        RenderStyle::ComplexCoherence {
            bands_1based,
            window,
            rescale,
            colormap,
        } => {
            let plane = sampler.eval_complex_coherence_plane(*bands_1based, *window);
            colorizer_for(*rescale, *colormap).colorize_into(&mut rgba, &plane[..npix]);
            formula_applied = true;
        }
    }

    if !formula_applied
        && let Some(cf) = color_formula
    {
        cf.apply_rgba(rgba.as_chunks_mut::<4>().0, cogzilla_kernel::color_formula::Transparent::Skip);
        if let Some(fill) = bands.terrain_nodata_fill() {
            crate::encode::fill_clear_pixels(&mut rgba, fill);
        }
    }

    if let Some(alpha) = continuous_alpha {
        cogzilla_kernel::apply_continuous_alpha_to_rgba(&mut rgba, alpha);
    }

    probe.check()?;
    Ok(encode_rgba_output(w, h, &rgba, format, return_mask))
}

#[cfg(test)]
mod tests;
