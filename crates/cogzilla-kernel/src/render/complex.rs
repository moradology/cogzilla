//! Complex SAR / InSAR Cartesian `(re, im)` resampling, projection (`amplitude`, `intensity`,
//! `db`, `phase`, `real`, `imag`), and two-band interferometric `coherence`.
//!
//! Spatial resampling and multi-looking ALWAYS interpolate `(re, im)` (or linear power for
//! incoherent multi-looking) BEFORE evaluating nonlinear `atan2(im, re)` phase or `10 * log10`
//! decibels so `±π` branch cuts never interpolate to false `0.0` fringes.

use bytes::Bytes;
pub use cogzilla_raster::ComplexMode;
use cogzilla_proj::CoordPlan;

use crate::source::BandSource;

use super::{
    ResampleMode, SingleBandStyle, coord_plan_scale, ResampleFloat,
    empty_tile_bytes, nearest_index, for_each_pixel_in_row, kernel_widens,
    render_plane_single,
};

/// Project a single interpolated `(re, im)` pair to the requested scalar [`ComplexMode`].
#[inline(always)]
pub fn project_complex(re: f32, im: f32, mode: ComplexMode) -> f32 {
    if !re.is_finite() || !im.is_finite() {
        return f32::NAN;
    }
    match mode {
        ComplexMode::Amplitude | ComplexMode::Coherence => re.hypot(im),
        ComplexMode::Intensity => re * re + im * im,
        ComplexMode::Db => project_complex_f64(re.into(), im.into(), mode) as f32,
        ComplexMode::Phase => crate::expr_vm::fast_atan2_f32(im, re),
        ComplexMode::Real => re,
        ComplexMode::Imag => im,
    }
}

/// Exact `f64` projection of `(re, im)` to the requested scalar [`ComplexMode`].
#[inline(always)]
pub fn project_complex_f64(re: f64, im: f64, mode: ComplexMode) -> f64 {
    if !re.is_finite() || !im.is_finite() {
        return f64::NAN;
    }
    match mode {
        ComplexMode::Amplitude | ComplexMode::Coherence => re.hypot(im),
        ComplexMode::Intensity => re * re + im * im,
        ComplexMode::Db => {
            let hi = re.abs().max(im.abs());
            if hi == 0.0 {
                return f64::NAN;
            }
            let ratio = re.abs().min(im.abs()) / hi;
            20.0 * hi.log10() + 10.0 * (ratio * ratio).ln_1p() * std::f64::consts::LOG10_E
        }
        ComplexMode::Phase => im.atan2(re),
        ComplexMode::Real => re,
        ComplexMode::Imag => im,
    }
}

/// Call `on_sample(re, im, overlap_area)` for every finite source pixel under the footprint of
/// output pixel `(u, v)` and return the summed overlap area, plus the pixel itself when the
/// footprint lies inside a single source pixel.
#[inline(always)]
fn visit_footprint(
    src: &BandSource<'_>,
    u: f32,
    v: f32,
    scale_x: f32,
    scale_y: f32,
    mut on_sample: impl FnMut(f64, f64, f64),
) -> (f64, Option<(f64, f64)>) {
    let sx = f64::from(scale_x).abs().max(1e-6);
    let sy = f64::from(scale_y).abs().max(1e-6);
    let cx = f64::from(u) + 0.5;
    let cy = f64::from(v) + 0.5;
    let x0 = (cx - 0.5 * sx).clamp(0.0, f64::from(src.ifd_w()));
    let x1 = (cx + 0.5 * sx).clamp(0.0, f64::from(src.ifd_w()));
    let y0 = (cy - 0.5 * sy).clamp(0.0, f64::from(src.ifd_h()));
    let y1 = (cy + 0.5 * sy).clamp(0.0, f64::from(src.ifd_h()));
    if x1 <= x0 + 1e-12 || y1 <= y0 + 1e-12 {
        return (0.0, None);
    }
    let ix0 = x0.floor() as i32;
    let ix1 = x1.next_down().floor() as i32;
    let iy0 = y0.floor() as i32;
    let iy1 = y1.next_down().floor() as i32;
    // Fast 1-pixel path (overzoom or exact 1:1): the footprint lies inside one source pixel, so
    // its overlap is exactly `(x1 - x0) * (y1 - y0)` and the result matches the loop bit for bit.
    if ix0 == ix1 && iy0 == iy1 {
        let (re, im) = src.sample_complex_f64_checked(ix0, iy0);
        if !(re.is_finite() && im.is_finite()) {
            return (0.0, None);
        }
        let area = (x1 - x0) * (y1 - y0);
        on_sample(re, im, area);
        return (area, Some((re, im)));
    }
    let mut wsum = 0.0f64;
    for iy in iy0..=iy1 {
        let oy = ((iy + 1) as f64).min(y1) - (iy as f64).max(y0);
        if oy <= 0.0 {
            continue;
        }
        for ix in ix0..=ix1 {
            let ox = ((ix + 1) as f64).min(x1) - (ix as f64).max(x0);
            if ox <= 0.0 {
                continue;
            }
            let (re, im) = src.sample_complex_f64_checked(ix, iy);
            if re.is_finite() && im.is_finite() {
                let area = ox * oy;
                on_sample(re, im, area);
                wsum += area;
            }
        }
    }
    (wsum, None)
}

#[inline(always)]
fn eval_footprint_pair(
    src: &BandSource<'_>,
    u: f32,
    v: f32,
    scale_x: f32,
    scale_y: f32,
    mode: ResampleMode,
) -> (f64, f64) {
    let (mut sre, mut sim) = (0.0, 0.0);
    let (weight, single) = visit_footprint(src, u, v, scale_x, scale_y, |re, im, area| {
        if mode == ResampleMode::Rms {
            sre += re * re * area;
            sim += im * im * area;
        } else {
            sre += re * area;
            sim += im * area;
        }
    });
    if weight == 0.0 {
        (f64::NAN, f64::NAN)
    } else if mode == ResampleMode::Sum {
        (sre, sim)
    } else if mode == ResampleMode::Rms {
        ((sre / weight).sqrt(), (sim / weight).sqrt())
    } else if let Some((re, im)) = single {
        (re + 0.0, im + 0.0)
    } else {
        (sre / weight, sim / weight)
    }
}

/// Resample a complex [`BandSource`] in Cartesian `(re, im)` coordinates
/// before nonlinear projection. Min, Max and quantiles return a NaN pair because complex
/// samples have no ordering. Mode retains its historical footprint-average behavior.
#[inline]
pub fn sample_complex_pair_scaled(
    src: &BandSource<'_>,
    u: f32,
    v: f32,
    scale_x: f32,
    scale_y: f32,
    mode: ResampleMode,
) -> (f32, f32) {
    let (re, im) = sample_pair_f64(src, u, v, scale_x, scale_y, mode);
    (re as f32, im as f32)
}

#[inline]
fn sample_pair_f64(
    src: &BandSource<'_>,
    u: f32,
    v: f32,
    scale_x: f32,
    scale_y: f32,
    mode: ResampleMode,
) -> (f64, f64) {
    if !u.is_finite() || !v.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let radius = match mode {
        ResampleMode::Average | ResampleMode::Mode | ResampleMode::Rms | ResampleMode::Sum => {
            return eval_footprint_pair(src, u, v, scale_x, scale_y, mode);
        }
        ResampleMode::Min | ResampleMode::Max | ResampleMode::Med | ResampleMode::Q1 | ResampleMode::Q3 => {
            return (f64::NAN, f64::NAN);
        }
        ResampleMode::Nearest if src.contains_sample(u, v) => {
            return src.sample_complex_f64_checked(nearest_index(u), nearest_index(v));
        }
        ResampleMode::Nearest => return (f64::NAN, f64::NAN),
        ResampleMode::Bilinear | ResampleMode::Gauss => 1.0,
        ResampleMode::Cubic | ResampleMode::CubicSpline => 2.0,
        ResampleMode::Lanczos => 3.0,
    };
    let widened = kernel_widens(mode, scale_x, scale_y);
    if !widened && !src.contains_sample(u, v) {
        return (f64::NAN, f64::NAN);
    }
    let (sx, sy) = if widened {
        (f64::from(scale_x.abs().max(1.0)), f64::from(scale_y.abs().max(1.0)))
    } else {
        (1.0, 1.0)
    };
    let rx = (radius * sx).ceil() as i32;
    let ry = (radius * sy).ceil() as i32;
    let (cx, cy) = if mode == ResampleMode::Gauss {
        (u.round() as i32, v.round() as i32)
    } else {
        (u.floor() as i32, v.floor() as i32)
    };
    let (sample_x, sample_y) = (f64::from(u), f64::from(v));
    let weight_fn = |d: f64| -> f64 {
        let ad = d.abs();
        match mode {
            ResampleMode::Bilinear => (1.0 - ad).max(0.0),
            ResampleMode::Cubic => {
                if ad < 1.0 {
                    (1.5 * ad - 2.5) * ad * ad + 1.0
                } else if ad < 2.0 {
                    ((-0.5 * ad + 2.5) * ad - 4.0) * ad + 2.0
                } else {
                    0.0
                }
            }
            ResampleMode::CubicSpline => {
                if ad < 1.0 {
                    (3.0 * ad * ad * ad - 6.0 * ad * ad + 4.0) / 6.0
                } else if ad < 2.0 {
                    let omt = 2.0 - ad;
                    (omt * omt * omt) / 6.0
                } else {
                    0.0
                }
            }
            ResampleMode::Lanczos => f64::lanczos3_weight(ad),
            ResampleMode::Gauss => (-(8.0 / 9.0) * d * d).exp(),
            _ => unreachable!(),
        }
    };
    let mut sre = 0.0f64;
    let mut sim = 0.0f64;
    let mut wsum = 0.0f64;
    let mut wtot = 0.0f64;
    for j in -ry..=ry {
        let py = cy + j;
        let wy = weight_fn((py as f64 - sample_y) / sy);
        if wy == 0.0 {
            continue;
        }
        for i in -rx..=rx {
            let px = cx + i;
            let wx = weight_fn((px as f64 - sample_x) / sx);
            if wx == 0.0 {
                continue;
            }
            let w = wx * wy;
            wtot += w;
            let (re, im) = src.sample_complex_f64_checked(px, py);
            if re.is_finite() && im.is_finite() {
                sre += re * w;
                sim += im * w;
                wsum += w;
            } else if mode == ResampleMode::Cubic && !widened {
                return sample_pair_f64(src, u, v, 1.0, 1.0, ResampleMode::Bilinear);
            }
        }
    }
    if wsum > 1e-12 && ((!widened && mode == ResampleMode::Bilinear) || wsum >= 0.5 * wtot) {
        (sre / wsum, sim / wsum)
    } else if mode == ResampleMode::Lanczos && !widened {
        sample_pair_f64(src, u, v, 1.0, 1.0, ResampleMode::Bilinear)
    } else {
        (f64::NAN, f64::NAN)
    }
}

/// Sample a complex [`BandSource`] in Cartesian `(re, im)` and project to `f32` via [`ComplexMode`].
#[inline]
pub fn sample_complex_general_scaled(
    src: &BandSource<'_>,
    u: f32,
    v: f32,
    scale_x: f32,
    scale_y: f32,
    mode: ResampleMode,
    complex_mode: ComplexMode,
) -> f32 {
    sample_complex_f64_general_scaled(src, u, v, scale_x, scale_y, mode, complex_mode) as f32
}

/// Sample a complex [`BandSource`] in exact `f64` Cartesian `(re, im)` and project to `f64`.
#[inline]
pub fn sample_complex_f64_general_scaled(
    src: &BandSource<'_>,
    u: f32,
    v: f32,
    scale_x: f32,
    scale_y: f32,
    mode: ResampleMode,
    complex_mode: ComplexMode,
) -> f64 {
    // Incoherent multi-look when footprint-averaging intensity/dB over >= 1.25 px footprints.
    if matches!(complex_mode, ComplexMode::Intensity | ComplexMode::Db)
        && matches!(mode, ResampleMode::Average | ResampleMode::Rms | ResampleMode::Sum)
        && (scale_x.abs() > 1.25 || scale_y.abs() > 1.25)
    {
        let mut spow = 0.0f64;
        let (wsum, _) = visit_footprint(src, u, v, scale_x, scale_y, |re, im, area| {
            spow += (re * re + im * im) * area;
        });
        if wsum <= 1e-12 {
            return f64::NAN;
        }
        let p = if matches!(mode, ResampleMode::Sum) { spow } else { spow / wsum };
        return if matches!(complex_mode, ComplexMode::Db) {
            if p > 0.0 { 10.0 * p.log10() } else { f64::NAN }
        } else {
            p
        };
    }

    let (re, im) = sample_pair_f64(src, u, v, scale_x, scale_y, mode);
    project_complex_f64(re, im, complex_mode)
}

/// Separable $O(1)/\text{px}$ box-sum helper over a halo-padded `(out_w + 2*halo) x (out_h + 2*halo)` plane.
fn box_sum_halo(src: &[f64], out_w: usize, out_h: usize, halo: usize, h_sum: &mut [f64]) -> Vec<f64> {
    let pw = out_w + 2 * halo;
    let win = 2 * halo + 1;
    let inter_h = out_h + 2 * halo;
    for y in 0..inter_h {
        let srow = y * pw;
        let drow = y * out_w;
        let mut acc = 0.0f64;
        for dx in 0..win {
            acc += src[srow + dx];
        }
        h_sum[drow] = acc;
        for x in 1..out_w {
            acc += src[srow + x + win - 1] - src[srow + x - 1];
            h_sum[drow + x] = acc;
        }
    }
    let mut out = vec![0.0f64; out_w * out_h];
    for x in 0..out_w {
        let mut vs = 0.0f64;
        for y in 0..win {
            vs += h_sum[y * out_w + x];
        }
        out[x] = vs;
        for y in 1..out_h {
            vs += h_sum[(y + win - 1) * out_w + x] - h_sum[(y - 1) * out_w + x];
            out[y * out_w + x] = vs;
        }
    }
    out
}

/// Evaluate two-band complex interferometric coherence
/// $\gamma = |\sum z_1 \overline{z_2}| / \sqrt{\sum |z_1|^2 \sum |z_2|^2} \in [0, 1]$
/// in $O(1)/\text{px}$ over `(out_w + 2*halo) x (out_h + 2*halo)` Cartesian `(re, im)` planes.
pub fn eval_coherence_plane(
    re1: &[f32],
    im1: &[f32],
    re2: &[f32],
    im2: &[f32],
    out_w: usize,
    out_h: usize,
    halo: usize,
) -> Vec<f32> {
    let Some(nout) = out_w.checked_mul(out_h) else {
        return Vec::new();
    };
    if nout == 0 {
        return Vec::new();
    }
    let Some((pw, _ph, npad)) = super::checked_halo_dims(out_w, out_h, halo) else {
        return vec![f32::NAN; nout];
    };
    if re1.len() < npad || im1.len() < npad || re2.len() < npad || im2.len() < npad {
        return vec![f32::NAN; nout];
    }
    let mut c_re = vec![0.0f64; npad];
    let mut c_im = vec![0.0f64; npad];
    let mut p1 = vec![0.0f64; npad];
    let mut p2 = vec![0.0f64; npad];
    for i in 0..npad {
        let (r1, i1, r2, i2) = (re1[i], im1[i], re2[i], im2[i]);
        if r1.is_finite() && i1.is_finite() && r2.is_finite() && i2.is_finite() {
            let (r1, i1, r2, i2) = (f64::from(r1), f64::from(i1), f64::from(r2), f64::from(i2));
            c_re[i] = r1 * r2 + i1 * i2;
            c_im[i] = i1 * r2 - r1 * i2;
            p1[i] = r1 * r1 + i1 * i1;
            p2[i] = r2 * r2 + i2 * i2;
        }
    }
    let mut h_sum = vec![0.0f64; (out_h + 2 * halo) * out_w];
    let s_re = box_sum_halo(&c_re, out_w, out_h, halo, &mut h_sum);
    let s_im = box_sum_halo(&c_im, out_w, out_h, halo, &mut h_sum);
    let s_p1 = box_sum_halo(&p1, out_w, out_h, halo, &mut h_sum);
    let s_p2 = box_sum_halo(&p2, out_w, out_h, halo, &mut h_sum);

    let mut out = vec![f32::NAN; nout];
    for y in 0..out_h {
        let pad_row = (y + halo) * pw + halo;
        let out_row = y * out_w;
        for x in 0..out_w {
            let pi = pad_row + x;
            if !(re1[pi].is_finite()
                && im1[pi].is_finite()
                && re2[pi].is_finite()
                && im2[pi].is_finite())
            {
                continue;
            }
            let oi = out_row + x;
            out[oi] = if s_p1[oi] <= 0.0 || s_p2[oi] <= 0.0 {
                0.0
            } else {
                (s_re[oi].hypot(s_im[oi]) / (s_p1[oi].sqrt() * s_p2[oi].sqrt())).clamp(0.0, 1.0) as f32
            };
        }
    }
    out
}

/// Render a single complex [`BandSource`] tile (`N x N`) by resampling `(re, im)` in Cartesian
/// space BEFORE evaluating [`ComplexMode`].
pub fn render_complex_tile<const N: usize>(
    plan: &CoordPlan<N>,
    src: &BandSource<'_>,
    style: &SingleBandStyle,
    complex_mode: ComplexMode,
) -> Bytes {
    if src.all_nodata() {
        return empty_tile_bytes(N as u32, style.format, 1);
    }
    let (sx, sy) = coord_plan_scale(plan);
    if matches!(
        style.format,
        super::OutputFormat::RawF64 | super::OutputFormat::NpyF64 | super::OutputFormat::Npy
    ) {
        return super::rgb::encode_sampled_planes(plan, style.format, |_, _, u, v| {
            [sample_complex_f64_general_scaled(src, u, v, sx, sy, style.resample, complex_mode)]
        });
    }
    let mut plane = vec![f32::NAN; N * N];
    for py in 0..N {
        let row_off = py * N;
        for_each_pixel_in_row(plan, py, |px, u, v| {
            plane[row_off + px] = sample_complex_general_scaled(
                src,
                u,
                v,
                sx,
                sy,
                style.resample,
                complex_mode,
            );
        });
    }
    render_plane_single::<N>(&plane, style)
}

/// Render a two-band interferometric complex coherence tile (`N x N`) over `(src1, src2)` by
/// resampling both bands in Cartesian `(re, im)` onto a halo-padded grid before computing
/// Hermitian box coherence.
pub fn render_complex_coherence_tile<const N: usize>(
    plan: &CoordPlan<N>,
    src1: &BandSource<'_>,
    src2: &BandSource<'_>,
    window: u8,
    style: &SingleBandStyle,
) -> Bytes {
    if src1.all_nodata() || src2.all_nodata() {
        return empty_tile_bytes(N as u32, style.format, 1);
    }
    let w = window.clamp(3, 15);
    let halo = (w as usize) / 2;
    let pad = N + 2 * halo;
    let (sx, sy) = coord_plan_scale(plan);
    let mut re1 = vec![f32::NAN; pad * pad];
    let mut im1 = vec![f32::NAN; pad * pad];
    let mut re2 = vec![f32::NAN; pad * pad];
    let mut im2 = vec![f32::NAN; pad * pad];

    let mut u_rows = vec![[0.0f32; N]; N];
    let mut v_rows = vec![[0.0f32; N]; N];
    for py in 0..N {
        for_each_pixel_in_row(plan, py, |px, u, v| {
            u_rows[py][px] = u;
            v_rows[py][px] = v;
        });
    }
    for oy in 0..pad {
        let py = (oy as isize - halo as isize).clamp(0, N as isize - 1) as usize;
        let dy = (oy as isize - halo as isize) - py as isize;
        let py_nb = if dy < 0 { 1.min(N - 1) } else { N.saturating_sub(2) };
        for ox in 0..pad {
            let px = (ox as isize - halo as isize).clamp(0, N as isize - 1) as usize;
            let dx = (ox as isize - halo as isize) - px as isize;
            let px_nb = if dx < 0 { 1.min(N - 1) } else { N.saturating_sub(2) };
            let extrapolate = |rows: &[[f32; N]]| {
                let edge = rows[py][px];
                let mut value = edge;
                if dx != 0 {
                    value += dx.unsigned_abs() as f32 * (edge - rows[py][px_nb]);
                }
                if dy != 0 {
                    value += dy.unsigned_abs() as f32 * (edge - rows[py_nb][px]);
                }
                value
            };
            let u = extrapolate(&u_rows);
            let v = extrapolate(&v_rows);
            let idx = oy * pad + ox;
            let (r1, i1) = sample_complex_pair_scaled(src1, u, v, sx, sy, style.resample);
            let (r2, i2) = sample_complex_pair_scaled(src2, u, v, sx, sy, style.resample);
            re1[idx] = r1;
            im1[idx] = i1;
            re2[idx] = r2;
            im2[idx] = i2;
        }
    }
    let plane = eval_coherence_plane(&re1, &im1, &re2, &im2, N, N, halo);
    if matches!(
        style.format,
        super::OutputFormat::RawF64 | super::OutputFormat::NpyF64 | super::OutputFormat::Npy
    ) {
        return super::rgb::encode_sampled_planes(plan, style.format, |x, y, _, _| [plane[y * N + x]]);
    }
    render_plane_single::<N>(&plane, style)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};
    use std::f32::consts::PI;

    fn make_complex_src<'a>(ptrs: &'a [Option<&'a DecodedBand>], w: u32, h: u32) -> BandSource<'a> {
        BandSource::new(w, h, w, h, 0, 0, 1, 1, ptrs)
    }

    #[test]
    fn decibels_and_coherence_preserve_finite_amplitude_scales() {
        for exp in [-80, 80] {
            let got = project_complex(2.0_f32.powi(exp), 0.0, ComplexMode::Db);
            assert!((got - exp as f32 * 20.0 * 2.0_f32.log10()).abs() < 1e-4);
        }
        let patch = [2.0_f32.powi(-44); 9];
        assert_eq!(eval_coherence_plane(&patch, &[0.0; 9], &patch, &[0.0; 9], 1, 1, 1), [1.0]);
        assert_eq!(eval_coherence_plane(&patch, &[0.0; 9], &[0.0; 9], &[0.0; 9], 1, 1, 1), [0.0]);
    }

    #[test]
    fn phase_branch_cut_bilinear_and_cubic_interpolate_re_im_without_zero_wrap_spikes() {
        // Construct a 16x4 wrapped phase ramp crossing the ±π branch cut:
        // phase(x) = -PI + 0.1 + x * 0.4 wrapped into [-π, π].
        let w = 16usize;
        let h = 4usize;
        let mut re = AlignedF32Slab::new_uninit(w * h);
        let mut im = AlignedF32Slab::new_uninit(w * h);
        let true_phase = |x: f32| -> f32 {
            let a = 2.6 + x * 0.25;
            a.sin().atan2(a.cos())
        };
        for y in 0..h {
            for x in 0..w {
                let phi = 2.6 + (x as f32) * 0.25;
                re[y * w + x] = phi.cos();
                im[y * w + x] = phi.sin();
            }
        }
        let blk = DecodedBand {
            data: BandData::ComplexF32 { re, im },
            width: w as u32,
            height: h as u32,
            stats: BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: 1.0,
                max: 1.0,
            },
        };
        let ptrs = [Some(&blk)];
        let src = make_complex_src(&ptrs, w as u32, h as u32);

        // Resample at 2x fractional positions across the wrap point (where a passes π ≈ 3.14159, x ≈ 2.16)
        for mode in [ResampleMode::Bilinear, ResampleMode::Cubic] {
            for step in 0..((w - 2) * 2) {
                let u = 0.5 + (step as f32) * 0.5;
                let got_phase = sample_complex_general_scaled(
                    &src,
                    u,
                    1.5,
                    0.5,
                    0.5,
                    mode,
                    ComplexMode::Phase,
                );
                let want_phase = true_phase(u);
                // Shortest angular distance on S^1:
                let diff = (got_phase - want_phase + PI).rem_euclid(2.0 * PI) - PI;
                assert!(
                    diff.abs() < 1e-3,
                    "{mode:?} u={u}: got_phase={got_phase}, want={want_phase}, diff={diff}"
                );
            }
        }
    }

    #[test]
    fn two_band_coherence_yields_one_for_identical_and_near_zero_for_uncorrelated() {
        let w = 24usize;
        let h = 24usize;
        let halo = 3usize;
        let pw = w + 2 * halo;
        let ph = h + 2 * halo;
        let mut re1 = vec![0.0f32; pw * ph];
        let mut im1 = vec![0.0f32; pw * ph];
        let mut re2 = vec![0.0f32; pw * ph];
        let mut im2 = vec![0.0f32; pw * ph];
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0) as f32
        };
        for i in 0..pw * ph {
            re1[i] = next_f();
            im1[i] = next_f();
            re2[i] = next_f();
            im2[i] = next_f();
        }

        let coh_same = eval_coherence_plane(&re1, &im1, &re1, &im1, w, h, halo);
        assert!(coh_same.iter().all(|&g| (g - 1.0).abs() < 1e-5));

        let coh_uncorr = eval_coherence_plane(&re1, &im1, &re2, &im2, w, h, halo);
        let mean_uncorr = coh_uncorr.iter().sum::<f32>() / (coh_uncorr.len() as f32);
        assert!(mean_uncorr < 0.25, "expected low coherence for uncorrelated noise, got {mean_uncorr}");
    }

    #[test]
    fn single_pixel_footprint_averages_to_the_pixel_and_sums_by_overlap_area() {
        let (w, h) = (4usize, 4usize);
        let mut re = AlignedF32Slab::new_uninit(w * h);
        let mut im = AlignedF32Slab::new_uninit(w * h);
        for i in 0..w * h {
            re[i] = 1.5 + i as f32;
            im[i] = -0.25 * i as f32;
        }
        im[2 * w + 3] = f32::NAN;
        let blk = DecodedBand {
            data: BandData::ComplexF32 { re, im },
            width: w as u32,
            height: h as u32,
            stats: BlockStats { all_nodata: false, no_nodata: false, min: 0.0, max: 16.0 },
        };
        let ptrs = [Some(&blk)];
        let src = make_complex_src(&ptrs, w as u32, h as u32);
        // A 0.25 px footprint (4x overzoom) at fractional positions inside pixel (1, 2).
        for (u, v) in [(1.0, 2.0), (1.3, 1.7), (0.875, 2.375)] {
            let px = (1.5 + 9.0, -0.25 * 9.0);
            let avg = sample_complex_pair_scaled(&src, u, v, 0.25, 0.25, ResampleMode::Average);
            let sum = sample_complex_pair_scaled(&src, u, v, 0.25, 0.25, ResampleMode::Sum);
            assert_eq!(avg, px, "Average at ({u}, {v})");
            assert_eq!(sum, (px.0 * 0.0625, px.1 * 0.0625), "Sum at ({u}, {v})");
        }
        let (r, i) = sample_complex_pair_scaled(&src, 3.0, 2.0, 0.25, 0.25, ResampleMode::Average);
        assert!(r.is_nan() && i.is_nan());
        // Pixel (0, 0) has `im == -0.0`; the area-weighted average yields `+0.0`.
        let (_, i) = sample_complex_pair_scaled(&src, 0.0, 0.0, 0.25, 0.25, ResampleMode::Average);
        assert_eq!(i.to_bits(), 0.0f32.to_bits());
    }
}
