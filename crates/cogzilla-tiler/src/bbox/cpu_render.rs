//! CPU rendering for RawF32/Npy and styled RGBA bbox outputs.

use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_kernel::{
    BandSource, ColorFormula, CustomColormap, OutputFormat, fast_db_from_power,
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
    progs: &[cogzilla_kernel::ExprProgram; 3],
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
    let mut scratch: Vec<[f32; RUN]> = Vec::new();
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
    math: Option<&cogzilla_kernel::ExprProgram>,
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
        RenderStyle::SingleBand { band_1based, .. } => write_band_f32(sampler, &mut out, *band_1based),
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
            let (s0, s1, s2) = (sampler.make_src(&r0), sampler.make_src(&r1), sampler.make_src(&r2));
            let mut w3 = ThreePlaneWriter::new(&mut out, npix);
            sampler.coord_map.for_each_uv(sampler.w, sampler.h, |_, u, v| {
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
            });
            w3.finish();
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
            let mut w3 = ThreePlaneWriter::new(&mut out, npix);
            sampler.coord_map.for_each_uv(sampler.w, sampler.h, |_, u, v| {
                let vv = fast_db_from_power(sampler.sample(&s0, u, v));
                let vh = fast_db_from_power(sampler.sample(&s1, u, v));
                w3.push([vv, vh, vv - vh]);
            });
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
    out.freeze()
}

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
                sampler.coord_map.for_each_uv(w, h, |i, u, v| {
                    rgba[i * 4..i * 4 + 4].copy_from_slice(&colorizer.rgba(sampler.sample(&src, u, v)));
                });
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
                    write_rgb_px(&mut rgba[i * 4..i * 4 + 4], [vv, vh, vv - vh], *rescale_min, inv);
                }
            });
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
        cf.apply_buffer_in_place(&mut rgba, 4);
        if let Some(fill) = bands.terrain_nodata_fill() {
            crate::encode::fill_clear_pixels(&mut rgba, fill);
        }
    }

    if let Some(alpha) = continuous_alpha {
        cogzilla_kernel::apply_continuous_alpha_to_rgba(&mut rgba, alpha);
    }

    encode_rgba_output(w, h, &rgba, format, return_mask)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cogzilla_codec::{DecodedBand, DecodedTile};
    use cogzilla_kernel::{
        ColorFormula, ColormapName, CustomColormap, DemAlgorithm, ExprProgram, LuptonParams,
        OutputFormat, PansharpenParams, ResampleMode, SpeckleAlgorithm, SpectralExpr,
        fast_db_from_power,
    };
    use cogzilla_raster::{AlignedF32Slab, BandData, BlockStats, ComplexMode};

    use super::*;
    use crate::bbox::coord_map::BboxCoordMap;
    use crate::bbox::sampler::BboxSamplerParams;
    use crate::plan::{ContourExtractSpec, VectorExtractMode};

    fn make_f32_band(w: u32, h: u32, values: &[f32]) -> DecodedBand {
        assert_eq!(values.len(), (w * h) as usize);
        let mut slab = AlignedF32Slab::filled(values.len(), 0.0);
        slab.as_mut_slice().copy_from_slice(values);
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut any_nan = false;
        let mut any_fin = false;
        for &v in values {
            if v.is_nan() {
                any_nan = true;
            } else {
                any_fin = true;
                min = min.min(v);
                max = max.max(v);
            }
        }
        DecodedBand {
            data: BandData::F32(slab),
            width: w,
            height: h,
            stats: BlockStats {
                all_nodata: !any_fin,
                no_nodata: !any_nan,
                min: if any_fin { min } else { 0.0 },
                max: if any_fin { max } else { 0.0 },
            },
        }
    }

    fn make_complex_band(w: u32, h: u32, re_vals: &[f32], im_vals: &[f32]) -> DecodedBand {
        assert_eq!(re_vals.len(), (w * h) as usize);
        assert_eq!(im_vals.len(), (w * h) as usize);
        let mut re = AlignedF32Slab::filled(re_vals.len(), 0.0);
        let mut im = AlignedF32Slab::filled(im_vals.len(), 0.0);
        re.as_mut_slice().copy_from_slice(re_vals);
        im.as_mut_slice().copy_from_slice(im_vals);
        DecodedBand {
            data: BandData::ComplexF32 { re, im },
            width: w,
            height: h,
            stats: BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: 0.0,
                max: 1.0,
            },
        }
    }

    fn make_tile(bands: Vec<DecodedBand>) -> Vec<Vec<Option<Arc<DecodedTile>>>> {
        vec![vec![Some(Arc::new(DecodedTile { bands }))]]
    }

    fn identity_separable(w: usize, h: usize) -> BboxCoordMap {
        BboxCoordMap::Separable {
            u_cols: (0..w).map(|x| x as f32).collect(),
            v_rows: (0..h).map(|y| y as f32).collect(),
        }
    }

    fn identity_exact2d(w: usize, h: usize) -> BboxCoordMap {
        let mut u_map = Vec::with_capacity(w * h);
        let mut v_map = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                u_map.push(x as f32);
                v_map.push(y as f32);
            }
        }
        BboxCoordMap::Exact2D { u_map, v_map }
    }

    fn sampler_params<'a>(
        w: usize,
        h: usize,
        coord_map: &'a BboxCoordMap,
        cog_tiles: &'a [Vec<Option<Arc<DecodedTile>>>],
    ) -> BboxSamplerParams<'a> {
        BboxSamplerParams {
            w,
            h,
            ifd_width: w as u32,
            ifd_height: h as u32,
            ifd_tile_width: w as u32,
            ifd_tile_height: h as u32,
            tx0: 0,
            ty0: 0,
            grid_w: 1,
            grid_h: 1,
            num_cogs: cog_tiles.len(),
            is_single_planar: false,
            planar_bands: &[],
            band_scale_offsets: &[],
            apply_source_unscale: false,
            nodata_override: None,
            resample: ResampleMode::Nearest,
            footprint_sx: 1.0,
            footprint_sy: 1.0,
            oblique: None,
            widen_kernel: false,
            native_dem_dxy: None,
            dlx: 1.0,
            dly: 1.0,
            ground_meters_scale: None,
            is_geographic_crs: false,
            coord_map,
            cog_tiles,
        }
    }

    fn bytes_to_f32s(bytes: &[u8]) -> Vec<f32> {
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn sample_shaded_relief() -> DemAlgorithm {
        DemAlgorithm::ShadedRelief {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0,
            blend_intensity: 0.5,
            multidirectional: false,
            cast_shadows: false,
            ambient_svf: 0.0,
            shadow_radius: 0,
            penumbra_deg: 0.53,
        }
    }

    #[test]
    fn inv_rgb_handles_normal_and_degenerate_ranges() {
        let inv = inv_rgb([0.0, 10.0, 5.0], [255.0, 20.0, 5.0]);
        assert!((inv[0] - 1.0).abs() < 1e-5);
        assert!((inv[1] - 25.5).abs() < 1e-4);
        assert!(inv[2].is_finite());
    }

    #[test]
    fn render_cpu_raw_f32_single_multi_rgb_and_vector_styles() {
        let b1 = make_f32_band(2, 2, &[1.0, 2.0, 3.0, f32::NAN]);
        let b2 = make_f32_band(2, 2, &[10.0, 20.0, 30.0, 40.0]);
        let b3 = make_f32_band(2, 2, &[100.0, 200.0, 300.0, 400.0]);
        let tiles = make_tile(vec![b1, b2, b3]);

        // Separable hits plane_of fast path; Exact2D exercises fallback loop.
        for coord_map in [identity_separable(2, 2), identity_exact2d(2, 2)] {
            let sampler = BboxSampler::new(sampler_params(2, 2, &coord_map, &tiles));

            let single = RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (0.0, 10.0),
                colormap: ColormapName::Grayscale,
            };
            let vals = bytes_to_f32s(&render_cpu_raw_f32(&sampler, &single, None));
            assert_eq!(vals.len(), 4);
            assert_eq!(vals[..3], [1.0, 2.0, 3.0]);
            assert!(vals[3].is_nan());

            let rgb = RenderStyle::Rgb {
                bands_1based: [1, 2, 3],
                rescale_min: [0.0; 3],
                rescale_max: [255.0; 3],
            };
            let rgb_vals = bytes_to_f32s(&render_cpu_raw_f32(&sampler, &rgb, None));
            assert_eq!(rgb_vals.len(), 12);
            assert_eq!(rgb_vals[4..8], [10.0, 20.0, 30.0, 40.0]);
            assert_eq!(rgb_vals[8..12], [100.0, 200.0, 300.0, 400.0]);

            let multi = RenderStyle::MultiBand {
                bands_1based: vec![3, 2],
            };
            let multi_vals = bytes_to_f32s(&render_cpu_raw_f32(&sampler, &multi, None));
            assert_eq!(multi_vals, vec![100.0, 200.0, 300.0, 400.0, 10.0, 20.0, 30.0, 40.0]);

            let vec_style = RenderStyle::Vector {
                band_1based: 1,
                math: None,
                mode: VectorExtractMode::Contours,
                spec: ContourExtractSpec {
                    increment: 10.0,
                    minz: None,
                    maxz: None,
                    max_levels: 64,
                },
                mvt_extent: 4096,
                mvt_buffer: 64,
                corner_lattice: false,
            };
            assert!(render_cpu_raw_f32(&sampler, &vec_style, None).is_empty());
        }
    }

    #[test]
    fn render_cpu_raw_f32_dem_scalar_shaded_and_terrain_with_math() {
        let elev = make_f32_band(2, 2, &[100.0, 110.0, 120.0, f32::NAN]);
        let tiles = make_tile(vec![elev]);
        let coord_map = identity_separable(2, 2);
        let sampler = BboxSampler::new(sampler_params(2, 2, &coord_map, &tiles));

        // Scalar DEM (Slope) -> 1 plane
        let dem_scalar = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let slope_vals = bytes_to_f32s(&render_cpu_raw_f32(&sampler, &dem_scalar, None));
        assert_eq!(slope_vals.len(), 4);
        assert!(slope_vals[0].is_finite());

        // Colorized DEM (ShadedRelief) -> 3 planes, transparent pixel becomes NaN in all 3
        let dem_shaded = RenderStyle::Dem {
            band_1based: 1,
            algorithm: sample_shaded_relief(),
            rescale: (0.0, 200.0),
            colormap: ColormapName::Terrain,
            math: Some(ExprProgram::compile("b1 + 10").unwrap()),
        };
        let shaded_vals = bytes_to_f32s(&render_cpu_raw_f32(&sampler, &dem_shaded, None));
        assert_eq!(shaded_vals.len(), 12);
        assert!(shaded_vals[0].is_finite());
        assert!(shaded_vals[3].is_nan());
        assert!(shaded_vals[7].is_nan());
        assert!(shaded_vals[11].is_nan());

        // Terrain (Terrarium) -> 3 planes; valid matches encode_terrain_pixel, NaN matches terrain_missing_planes
        let alg = DemAlgorithm::Terrarium {
            nodata_height: None,
        };
        let terrain = RenderStyle::Terrain {
            band_1based: 1,
            algorithm: alg,
            math: None,
        };
        let t_vals = bytes_to_f32s(&render_cpu_raw_f32(&sampler, &terrain, None));
        assert_eq!(t_vals.len(), 12);
        let [er, eg, eb] = cogzilla_kernel::encode_terrain_pixel(alg, 100.0);
        assert_eq!([t_vals[0], t_vals[4], t_vals[8]], [er as f32, eg as f32, eb as f32]);
        let [mr, mg, mb] = cogzilla_kernel::terrain_missing_planes(alg);
        assert!(t_vals[3].to_bits() == mr.to_bits() || (t_vals[3].is_nan() && mr.is_nan()));
        assert!(t_vals[7].to_bits() == mg.to_bits() || (t_vals[7].is_nan() && mg.is_nan()));
        assert!(t_vals[11].to_bits() == mb.to_bits() || (t_vals[11].is_nan() && mb.is_nan()));

        // Terrain with math (b1 * 2.0) on a fresh sampler (dem_math_cell is cached per sampler)
        let sampler_tm = BboxSampler::new(sampler_params(2, 2, &coord_map, &tiles));
        let terrain_math = RenderStyle::Terrain {
            band_1based: 1,
            algorithm: alg,
            math: Some(ExprProgram::compile("b1 * 2").unwrap()),
        };
        let tm_vals = bytes_to_f32s(&render_cpu_raw_f32(&sampler_tm, &terrain_math, None));
        let [mr2, mg2, mb2] = cogzilla_kernel::encode_terrain_pixel(alg, 200.0);
        assert_eq!([tm_vals[0], tm_vals[4], tm_vals[8]], [mr2 as f32, mg2 as f32, mb2 as f32]);
    }

    #[test]
    fn render_cpu_raw_f32_expr_spectral_lupton_sar_speckle_pansharpen_and_complex() {
        let b1 = make_f32_band(2, 2, &[10.0, 20.0, f32::NAN, f32::NAN]);
        let b2 = make_f32_band(2, 2, &[30.0, 40.0, 50.0, f32::NAN]);
        let b3 = make_f32_band(2, 2, &[50.0, 60.0, 70.0, f32::NAN]);
        let b4 = make_f32_band(2, 2, &[40.0, 50.0, 60.0, 70.0]);
        let tiles = make_tile(vec![b1, b2, b3, b4]);
        let coord_map = identity_separable(2, 2);
        let sampler = BboxSampler::new(sampler_params(2, 2, &coord_map, &tiles));

        // ExprVm
        let evm = RenderStyle::ExprVm {
            prog: ExprProgram::compile("b1 + b2").unwrap(),
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let evm_vals = bytes_to_f32s(&render_cpu_raw_f32(&sampler, &evm, None));
        assert_eq!(evm_vals[0], 40.0);
        assert_eq!(evm_vals[1], 60.0);
        assert!(evm_vals[2].is_nan());

        // ExprRgb & ExprMulti
        let ergb = RenderStyle::ExprRgb {
            progs: [
                ExprProgram::compile("b1").unwrap(),
                ExprProgram::compile("b2").unwrap(),
                ExprProgram::compile("b3").unwrap(),
            ],
            rescale_min: [0.0; 3],
            rescale_max: [100.0; 3],
        };
        let ergb_vals = bytes_to_f32s(&render_cpu_raw_f32(&sampler, &ergb, None));
        assert_eq!(ergb_vals.len(), 12);
        assert_eq!([ergb_vals[0], ergb_vals[4], ergb_vals[8]], [10.0, 30.0, 50.0]);

        let emulti = RenderStyle::ExprMulti {
            progs: vec![
                ExprProgram::compile("b2 - b1").unwrap(),
                ExprProgram::compile("b4").unwrap(),
            ],
        };
        let em_vals = bytes_to_f32s(&render_cpu_raw_f32(&sampler, &emulti, None));
        assert_eq!(em_vals.len(), 8);
        assert_eq!(em_vals[0], 20.0);
        assert_eq!(em_vals[4], 40.0);

        // Spectral (NDVI: (b2 - b1) / (b2 + b1))
        let spec = RenderStyle::Spectral {
            expr: SpectralExpr::NormalizedDiff,
            bands_1based: [2, 1, 0, 0],
            rescale: (-1.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let spec_vals = bytes_to_f32s(&render_cpu_raw_f32(&sampler, &spec, None));
        assert!((spec_vals[0] - 0.5).abs() < 1e-5);

        // LuptonRgb: pixel 2 is partially finite, pixel 3 is all NaN
        let lupton = RenderStyle::LuptonRgb {
            bands_1based: [1, 2, 3],
            params: LuptonParams::default(),
        };
        let lup_vals = bytes_to_f32s(&render_cpu_raw_f32(&sampler, &lupton, None));
        assert_eq!(lup_vals.len(), 12);
        assert!(lup_vals[0].is_finite());
        assert!(lup_vals[2].is_finite()); // partial NaN filled with nodata_fill
        assert!(lup_vals[3].is_nan() && lup_vals[7].is_nan() && lup_vals[11].is_nan());

        // SarRgb: [vv_db, vh_db, vv_db - vh_db]
        let sar = RenderStyle::SarRgb {
            bands_1based: [1, 2],
            rescale_min: [-25.0; 3],
            rescale_max: [5.0; 3],
        };
        let sar_vals = bytes_to_f32s(&render_cpu_raw_f32(&sampler, &sar, None));
        assert_eq!(sar_vals.len(), 12);
        let vv0 = fast_db_from_power(10.0);
        let vh0 = fast_db_from_power(30.0);
        assert!((sar_vals[0] - vv0).abs() < 1e-4);
        assert!((sar_vals[4] - vh0).abs() < 1e-4);
        assert!((sar_vals[8] - (vv0 - vh0)).abs() < 1e-4);

        // Speckle (1-band)
        let speckle = RenderStyle::Speckle {
            bands_1based: vec![4],
            algorithm: SpeckleAlgorithm::Lee {
                window: 3,
                looks: 1.0,
                to_db: false,
            },
            post: None,
            rescale_min: [0.0; 3],
            rescale_max: [100.0; 3],
            colormap: ColormapName::Grayscale,
        };
        let sp_vals = bytes_to_f32s(&render_cpu_raw_f32(&sampler, &speckle, None));
        assert_eq!(sp_vals.len(), 4);
        assert!(sp_vals[0].is_finite());

        // Pansharpen (4-band)
        let pan = RenderStyle::Pansharpen {
            bands_1based: [1, 2, 3, 4, 0],
            band_count: 4,
            params: PansharpenParams::default(),
            ms_resample: ResampleMode::Nearest,
            rescale_min: [0.0; 3],
            rescale_max: [100.0; 3],
        };
        let pan_vals = bytes_to_f32s(&render_cpu_raw_f32(&sampler, &pan, None));
        assert_eq!(pan_vals.len(), 12);
        assert!(pan_vals[0].is_finite());

        // Complex & ComplexCoherence
        let c1 = make_complex_band(2, 2, &[3.0, 0.0, 3.0, 0.0], &[4.0, 5.0, 4.0, 5.0]);
        let c2 = make_complex_band(2, 2, &[3.0, 0.0, 3.0, 0.0], &[4.0, 5.0, 4.0, 5.0]);
        let c_tiles = make_tile(vec![c1, c2]);
        let c_sampler = BboxSampler::new(sampler_params(2, 2, &coord_map, &c_tiles));

        let c_style = RenderStyle::Complex {
            band_1based: 1,
            mode: ComplexMode::Amplitude,
            rescale: (0.0, 10.0),
            colormap: ColormapName::Grayscale,
        };
        let c_vals = bytes_to_f32s(&render_cpu_raw_f32(&c_sampler, &c_style, None));
        assert!((c_vals[0] - 5.0).abs() < 1e-4);

        let coh_style = RenderStyle::ComplexCoherence {
            bands_1based: [1, 2],
            window: 3,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let coh_vals = bytes_to_f32s(&render_cpu_raw_f32(&c_sampler, &coh_style, None));
        assert_eq!(coh_vals.len(), 4);
        assert!((coh_vals[0] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn render_cpu_rgba_single_band_custom_lut_color_formula_and_continuous_alpha() {
        let b1 = make_f32_band(2, 2, &[0.0, 50.0, 100.0, f32::NAN]);
        let tiles = make_tile(vec![b1]);
        let style = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };

        // 1. Separable (plane_of path) basic grayscale + NaN transparency
        let sep = identity_separable(2, 2);
        let sampler = BboxSampler::new(sampler_params(2, 2, &sep, &tiles));
        let raw = render_cpu_rgba(&sampler, &style, OutputFormat::RawRgba, true, None, None, None);
        assert_eq!(&raw[0..4], &[0, 0, 0, 255]);
        assert!(raw[4] >= 127 && raw[4] <= 128 && raw[7] == 255);
        assert_eq!(&raw[8..12], &[255, 255, 255, 255]);
        assert_eq!(&raw[12..16], &[0, 0, 0, 0]);

        // 2. Exact2D fallback path with a NaN coordinate
        let exact = BboxCoordMap::Exact2D {
            u_map: vec![0.0, f32::NAN, 0.0, 1.0],
            v_map: vec![0.0, 0.0, 1.0, 1.0],
        };
        let exact_sampler = BboxSampler::new(sampler_params(2, 2, &exact, &tiles));
        let exact_raw = render_cpu_rgba(
            &exact_sampler,
            &style,
            OutputFormat::RawRgba,
            true,
            None,
            None,
            None,
        );
        assert_eq!(&exact_raw[0..4], &[0, 0, 0, 255]);
        assert_eq!(&exact_raw[4..8], &[0, 0, 0, 0]); // NaN coord

        // 3. ColorFormula (MapAfterFormula via cf_single_lut) changes midtone before colormap
        let cf = ColorFormula::parse("gamma rgb 2").unwrap();
        let cf_raw = render_cpu_rgba(
            &sampler,
            &style,
            OutputFormat::RawRgba,
            true,
            None,
            Some(&cf),
            None,
        );
        assert_ne!(cf_raw[4], raw[4], "gamma 2 should shift midtone");

        // 4. CustomColormap + ColorFormula (post-render path since cf_single_lut is None)
        let custom_lut = CustomColormap::from_json_str(
            r#"{"0":[10,20,30,255],"255":[200,100,50,255]}"#,
            true,
        )
        .unwrap();
        let lut_raw = render_cpu_rgba(
            &sampler,
            &style,
            OutputFormat::RawRgba,
            true,
            Some(&custom_lut),
            None,
            None,
        );
        assert_eq!(&lut_raw[0..4], &[10, 20, 30, 255]);
        assert_eq!(&lut_raw[8..12], &[200, 100, 50, 255]);
        assert_eq!(&lut_raw[12..16], &[0, 0, 0, 0]);

        // 5. Continuous alpha modulates alpha channel (values in 0..=255)
        let alpha = [0.0f32, 128.0, 255.0, 255.0];
        let a_raw = render_cpu_rgba(
            &sampler,
            &style,
            OutputFormat::RawRgba,
            true,
            None,
            None,
            Some(&alpha),
        );
        assert_eq!(a_raw[3], 0);
        assert_eq!(a_raw[7], 128);
        assert_eq!(a_raw[11], 255);
        assert_eq!(a_raw[15], 0); // NaN stays transparent
    }

    #[test]
    fn render_cpu_rgba_rgb_sar_lupton_terrain_and_dem() {
        let b1 = make_f32_band(2, 2, &[255.0, f32::NAN, 10.0, f32::NAN]);
        let b2 = make_f32_band(2, 2, &[128.0, 255.0, 20.0, f32::NAN]);
        let b3 = make_f32_band(2, 2, &[0.0, 0.0, 30.0, f32::NAN]);
        let tiles = make_tile(vec![b1, b2, b3]);
        let rgb = RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        };

        // Both Separable (plane_of) and Exact2D (fallback) produce identical RGB RGBA bytes.
        let sep = identity_separable(2, 2);
        let ex = identity_exact2d(2, 2);
        let s_sep = BboxSampler::new(sampler_params(2, 2, &sep, &tiles));
        let s_ex = BboxSampler::new(sampler_params(2, 2, &ex, &tiles));
        let r_sep = render_cpu_rgba(&s_sep, &rgb, OutputFormat::RawRgba, true, None, None, None);
        let r_ex = render_cpu_rgba(&s_ex, &rgb, OutputFormat::RawRgba, true, None, None, None);
        assert_eq!(r_sep, r_ex);
        assert_eq!(&r_sep[0..4], &[255, 128, 0, 255]);
        assert_eq!(&r_sep[4..8], &[0, 255, 0, 255]); // partial NaN fills 0 and alpha=255
        assert_eq!(&r_sep[12..16], &[0, 0, 0, 0]); // all NaN stays transparent

        // SarRgb: pixel 0 has positive power -> opaque; pixel 3 is NaN -> transparent
        let sar = RenderStyle::SarRgb {
            bands_1based: [1, 2],
            rescale_min: [-25.0; 3],
            rescale_max: [30.0; 3],
        };
        let sar_rgba = render_cpu_rgba(&s_sep, &sar, OutputFormat::RawRgba, true, None, None, None);
        assert_eq!(sar_rgba[3], 255);
        assert_eq!(sar_rgba[7], 0); // vv is NaN
        assert_eq!(sar_rgba[15], 0);

        // LuptonRgb: partial finite -> opaque, all NaN -> transparent
        let lupton = RenderStyle::LuptonRgb {
            bands_1based: [1, 2, 3],
            params: LuptonParams::default(),
        };
        let lup_rgba =
            render_cpu_rgba(&s_sep, &lupton, OutputFormat::RawRgba, true, None, None, None);
        assert_eq!(lup_rgba[3], 255);
        assert_eq!(lup_rgba[7], 255);
        assert_eq!(lup_rgba[15], 0);

        // Terrain with and without nodata_height fill
        let t_clear = RenderStyle::Terrain {
            band_1based: 1,
            algorithm: DemAlgorithm::Terrarium {
                nodata_height: None,
            },
            math: None,
        };
        let tc_rgba =
            render_cpu_rgba(&s_sep, &t_clear, OutputFormat::RawRgba, true, None, None, None);
        assert_eq!(tc_rgba[3], 255);
        assert_eq!(tc_rgba[7], 0); // NaN stays clear

        let t_fill = RenderStyle::Terrain {
            band_1based: 1,
            algorithm: DemAlgorithm::Terrarium {
                nodata_height: Some(0.0),
            },
            math: None,
        };
        let tf_rgba =
            render_cpu_rgba(&s_sep, &t_fill, OutputFormat::RawRgba, true, None, None, None);
        let [fr, fg, fb] = cogzilla_kernel::encode_terrain_pixel(
            DemAlgorithm::Terrarium {
                nodata_height: Some(0.0),
            },
            0.0,
        );
        assert_eq!(&tf_rgba[4..8], &[fr, fg, fb, 255]);

        // DEM scalar & colorized shaded relief
        let dem_scalar = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let ds_rgba =
            render_cpu_rgba(&s_sep, &dem_scalar, OutputFormat::RawRgba, true, None, None, None);
        assert_eq!(ds_rgba[3], 255);

        let dem_shaded = RenderStyle::Dem {
            band_1based: 1,
            algorithm: sample_shaded_relief(),
            rescale: (0.0, 300.0),
            colormap: ColormapName::Terrain,
            math: None,
        };
        let dr_rgba =
            render_cpu_rgba(&s_sep, &dem_shaded, OutputFormat::RawRgba, true, None, None, None);
        assert_eq!(dr_rgba[3], 255);
        assert_eq!(dr_rgba[15], 0);
    }

    #[test]
    fn render_cpu_rgba_expr_rgb_multi_run_halo_and_remaining_styles() {
        // 10x8 = 80 pixels (> RUN=64) to exercise multiple chunks in paint_rgb_band_math.
        let (w, h) = (10usize, 8usize);
        let mut v1 = vec![50.0f32; w * h];
        let v2 = vec![100.0f32; w * h];
        let v3 = vec![200.0f32; w * h];
        v1[70] = f32::NAN; // NaN in second RUN chunk
        let tiles = make_tile(vec![
            make_f32_band(w as u32, h as u32, &v1),
            make_f32_band(w as u32, h as u32, &v2),
            make_f32_band(w as u32, h as u32, &v3),
            make_f32_band(w as u32, h as u32, &vec![150.0f32; w * h]),
        ]);

        let mut u_map = Vec::with_capacity(w * h);
        let mut v_map = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                u_map.push(x as f32);
                v_map.push(y as f32);
            }
        }
        u_map[5] = f32::NAN; // NaN coordinate in first RUN chunk
        let coord_map = BboxCoordMap::Exact2D { u_map, v_map };
        let sampler = BboxSampler::new(sampler_params(w, h, &coord_map, &tiles));

        // 1. ExprRgb without halo (paint_rgb_band_math)
        let expr_rgb = RenderStyle::ExprRgb {
            progs: [
                ExprProgram::compile("b1").unwrap(),
                ExprProgram::compile("b2").unwrap(),
                ExprProgram::compile("b3").unwrap(),
            ],
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        };
        let rgba =
            render_cpu_rgba(&sampler, &expr_rgb, OutputFormat::RawRgba, true, None, None, None);
        assert_eq!(&rgba[0..4], &[50, 100, 200, 255]);
        assert_eq!(&rgba[5 * 4..5 * 4 + 4], &[0, 0, 0, 0]); // NaN coord skipped
        assert_eq!(&rgba[70 * 4..70 * 4 + 4], &[0, 0, 0, 0]); // NaN band value skipped
        assert_eq!(&rgba[79 * 4..79 * 4 + 4], &[50, 100, 200, 255]); // second chunk valid

        // 2. ExprRgb with halo (focal_mean triggers halo_pixels() > 0 branch)
        let sep = identity_separable(w, h);
        let sep_sampler = BboxSampler::new(sampler_params(w, h, &sep, &tiles));
        let expr_rgb_halo = RenderStyle::ExprRgb {
            progs: [
                ExprProgram::compile("focal_mean(b1, 1)").unwrap(),
                ExprProgram::compile("b2").unwrap(),
                ExprProgram::compile("b3").unwrap(),
            ],
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        };
        let halo_rgba = render_cpu_rgba(
            &sep_sampler,
            &expr_rgb_halo,
            OutputFormat::RawRgba,
            true,
            None,
            None,
            None,
        );
        assert_eq!(&halo_rgba[0..4], &[50, 100, 200, 255]);

        // 3. ExprVm, Spectral, Pansharpen, Speckle (1-band and 3-band), and no-op styles
        let evm = RenderStyle::ExprVm {
            prog: ExprProgram::compile("b2").unwrap(),
            rescale: (0.0, 200.0),
            colormap: ColormapName::Grayscale,
        };
        let evm_rgba =
            render_cpu_rgba(&sep_sampler, &evm, OutputFormat::RawRgba, true, None, None, None);
        assert!(evm_rgba[0] >= 127 && evm_rgba[0] <= 128 && evm_rgba[3] == 255);

        let spec = RenderStyle::Spectral {
            expr: SpectralExpr::NormalizedDiff,
            bands_1based: [2, 1, 0, 0],
            rescale: (-1.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let spec_rgba =
            render_cpu_rgba(&sep_sampler, &spec, OutputFormat::RawRgba, true, None, None, None);
        assert_eq!(spec_rgba[3], 255);

        let pan = RenderStyle::Pansharpen {
            bands_1based: [1, 2, 3, 4, 0],
            band_count: 4,
            params: PansharpenParams::default(),
            ms_resample: ResampleMode::Nearest,
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        };
        let pan_rgba =
            render_cpu_rgba(&sep_sampler, &pan, OutputFormat::RawRgba, true, None, None, None);
        assert_eq!(pan_rgba[3], 255);

        let sp1 = RenderStyle::Speckle {
            bands_1based: vec![2],
            algorithm: SpeckleAlgorithm::Lee {
                window: 3,
                looks: 1.0,
                to_db: false,
            },
            post: None,
            rescale_min: [0.0; 3],
            rescale_max: [200.0; 3],
            colormap: ColormapName::Grayscale,
        };
        let sp1_rgba =
            render_cpu_rgba(&sep_sampler, &sp1, OutputFormat::RawRgba, true, None, None, None);
        assert_eq!(sp1_rgba[3], 255);

        let sp3 = RenderStyle::Speckle {
            bands_1based: vec![1, 2, 3],
            algorithm: SpeckleAlgorithm::Lee {
                window: 3,
                looks: 1.0,
                to_db: false,
            },
            post: None,
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
            colormap: ColormapName::Grayscale,
        };
        let sp3_rgba =
            render_cpu_rgba(&sep_sampler, &sp3, OutputFormat::RawRgba, true, None, None, None);
        assert_eq!(sp3_rgba[3], 255);

        // MultiBand / ExprMulti / Vector leave RGBA buffer untouched (all zeros)
        let multi = RenderStyle::MultiBand {
            bands_1based: vec![1, 2],
        };
        let multi_rgba =
            render_cpu_rgba(&sep_sampler, &multi, OutputFormat::RawRgba, true, None, None, None);
        assert!(multi_rgba.iter().all(|&b| b == 0));

        // Complex & ComplexCoherence RGBA
        let c1 = make_complex_band(2, 2, &[3.0; 4], &[4.0; 4]);
        let c2 = make_complex_band(2, 2, &[3.0; 4], &[4.0; 4]);
        let c_tiles = make_tile(vec![c1, c2]);
        let c_sep = identity_separable(2, 2);
        let c_sampler = BboxSampler::new(sampler_params(2, 2, &c_sep, &c_tiles));

        let c_rgba = render_cpu_rgba(
            &c_sampler,
            &RenderStyle::Complex {
                band_1based: 1,
                mode: ComplexMode::Amplitude,
                rescale: (0.0, 10.0),
                colormap: ColormapName::Grayscale,
            },
            OutputFormat::RawRgba,
            true,
            None,
            None,
            None,
        );
        assert!(c_rgba[0] >= 127 && c_rgba[0] <= 128 && c_rgba[3] == 255);

        let coh_rgba = render_cpu_rgba(
            &c_sampler,
            &RenderStyle::ComplexCoherence {
                bands_1based: [1, 2],
                window: 3,
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
            },
            OutputFormat::RawRgba,
            true,
            None,
            None,
            None,
        );
        assert_eq!(&coh_rgba[0..4], &[255, 255, 255, 255]);
    }

    #[test]
    fn nearest_separable_matches_exact2d_for_raw_rgba_alpha_and_terrain() {
        // 4x4 4-band tile (R, G, B with partial NaNs, plus intermediate alpha band)
        let r = make_f32_band(
            4,
            4,
            &[
                10.0, f32::NAN, 30.0, 40.0,
                50.0, 60.0, 70.0, 80.0,
                90.0, 100.0, f32::NAN, 120.0,
                130.0, 140.0, 150.0, 160.0,
            ],
        );
        let g = make_f32_band(
            4,
            4,
            &[
                20.0, 25.0, f32::NAN, 45.0,
                55.0, 65.0, 75.0, 85.0,
                95.0, 105.0, f32::NAN, 125.0,
                135.0, 145.0, 155.0, 165.0,
            ],
        );
        let b = make_f32_band(
            4,
            4,
            &[
                30.0, f32::NAN, 35.0, 50.0,
                60.0, 70.0, 80.0, 90.0,
                100.0, 110.0, f32::NAN, 130.0,
                140.0, 150.0, 160.0, 170.0,
            ],
        );
        let alpha = make_f32_band(
            4,
            4,
            &[
                128.0, 255.0, 0.0, 64.0,
                200.0, f32::NAN, 100.0, 255.0,
                50.0, 150.0, 250.0, 0.0,
                255.0, 128.0, 64.0, 32.0,
            ],
        );
        let tiles = make_tile(vec![r, g, b, alpha]);

        let u_cols = vec![-0.6, 0.0, 0.6, 1.4, 2.2, 3.0, 3.6];
        let v_rows = vec![-0.5, 0.2, 1.0, 1.0, 2.2, 3.5];
        let w = u_cols.len();
        let h = v_rows.len();

        let sep_cmap = BboxCoordMap::Separable {
            u_cols: u_cols.clone(),
            v_rows: v_rows.clone(),
        };
        let mut u_map = Vec::with_capacity(w * h);
        let mut v_map = Vec::with_capacity(w * h);
        for &vv in &v_rows {
            for &uu in &u_cols {
                u_map.push(uu);
                v_map.push(vv);
            }
        }
        let exact_cmap = BboxCoordMap::Exact2D { u_map, v_map };

        let mut p_sep = sampler_params(w, h, &sep_cmap, &tiles);
        p_sep.ifd_width = 4;
        p_sep.ifd_height = 4;
        p_sep.ifd_tile_width = 4;
        p_sep.ifd_tile_height = 4;
        p_sep.resample = ResampleMode::Nearest;
        let s_sep = BboxSampler::new(p_sep);

        let mut p_ex = sampler_params(w, h, &exact_cmap, &tiles);
        p_ex.ifd_width = 4;
        p_ex.ifd_height = 4;
        p_ex.ifd_tile_width = 4;
        p_ex.ifd_tile_height = 4;
        p_ex.resample = ResampleMode::Nearest;
        let s_ex = BboxSampler::new(p_ex);

        // Continuous alpha parity (non-finite / OOB pixels become 0.0 in both)
        let alpha_sep = s_sep.sample_continuous_alpha(Some((4, 255.0))).unwrap();
        let alpha_ex = s_ex.sample_continuous_alpha(Some((4, 255.0))).unwrap();
        assert_eq!(
            alpha_sep.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            alpha_ex.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );

        let styles = [
            RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (0.0, 200.0),
                colormap: ColormapName::Grayscale,
            },
            RenderStyle::Rgb {
                bands_1based: [1, 2, 3],
                rescale_min: [0.0; 3],
                rescale_max: [200.0; 3],
            },
            RenderStyle::MultiBand {
                bands_1based: vec![1, 2, 3],
            },
            RenderStyle::Terrain {
                band_1based: 1,
                algorithm: DemAlgorithm::Terrarium {
                    nodata_height: None,
                },
                math: None,
            },
        ];

        for style in &styles {
            let raw_sep = render_cpu_raw_f32(&s_sep, style, None);
            let raw_ex = render_cpu_raw_f32(&s_ex, style, None);
            assert_eq!(raw_sep, raw_ex, "RawF32 mismatch for {style:?}");

            let rgba_sep = render_cpu_rgba(
                &s_sep,
                style,
                OutputFormat::RawRgba,
                true,
                None,
                None,
                Some(&alpha_sep),
            );
            let rgba_ex = render_cpu_rgba(
                &s_ex,
                style,
                OutputFormat::RawRgba,
                true,
                None,
                None,
                Some(&alpha_ex),
            );
            assert_eq!(rgba_sep, rgba_ex, "RGBA mismatch for {style:?}");
        }
    }
}
