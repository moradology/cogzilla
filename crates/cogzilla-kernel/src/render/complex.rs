//! Complex SAR / InSAR Cartesian `(re, im)` resampling, projection (`amplitude`, `intensity`,
//! `db`, `phase`, `real`, `imag`), and two-band interferometric `coherence`.
//!
//! Spatial resampling and multi-looking ALWAYS interpolate `(re, im)` (or linear power for
//! incoherent multi-looking) BEFORE evaluating nonlinear `atan2(im, re)` phase or `10 * log10`
//! decibels so `±π` branch cuts never interpolate to false `0.0` fringes.

use bytes::Bytes;
pub use cogzilla_raster::ComplexMode;
use cogzilla_proj::CoordPlan;

use crate::bandmath::fast_db_from_power;
use crate::source::BandSource;

use super::{
    ResampleMode, SingleBandStyle, coord_plan_scale, cubic_spline_weights, cubic_weights,
    empty_tile_bytes, fast_floor_i32, for_each_pixel_in_row, kernel_widens, lanczos3_weight,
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
        ComplexMode::Db => fast_db_from_power(re * re + im * im),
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
            let p = re * re + im * im;
            if p > 0.0 { 10.0 * p.log10() } else { f64::NAN }
        }
        ComplexMode::Phase => im.atan2(re),
        ComplexMode::Real => re,
        ComplexMode::Imag => im,
    }
}

#[inline(always)]
fn eval_cubic_pair(src: &BandSource<'_>, u: f32, v: f32) -> (f32, f32) {
    if !src.contains_sample(u, v) {
        return (f32::NAN, f32::NAN);
    }
    let (x0, fx) = fast_floor_i32(u);
    let (y0, fy) = fast_floor_i32(v);
    let wx = cubic_weights(fx);
    let wy = cubic_weights(fy);
    let mut acc_re = 0.0f32;
    let mut acc_im = 0.0f32;
    for j in 0..4 {
        let mut row_re = 0.0f32;
        let mut row_im = 0.0f32;
        let ry = y0 + (j as i32) - 1;
        for i in 0..4 {
            let (re, im) = src.sample_complex_checked(x0 + (i as i32) - 1, ry);
            if !re.is_finite() || !im.is_finite() {
                return eval_bilinear_pair(src, u, v);
            }
            row_re += re * wx[i];
            row_im += im * wx[i];
        }
        acc_re += row_re * wy[j];
        acc_im += row_im * wy[j];
    }
    (acc_re, acc_im)
}

#[inline(always)]
fn eval_bilinear_pair(src: &BandSource<'_>, u: f32, v: f32) -> (f32, f32) {
    if !src.contains_sample(u, v) {
        return (f32::NAN, f32::NAN);
    }
    let (x0, fx) = fast_floor_i32(u);
    let (y0, fy) = fast_floor_i32(v);
    let (r00, i00) = src.sample_complex_checked(x0, y0);
    let (r10, i10) = src.sample_complex_checked(x0 + 1, y0);
    let (r01, i01) = src.sample_complex_checked(x0, y0 + 1);
    let (r11, i11) = src.sample_complex_checked(x0 + 1, y0 + 1);
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    let mut sre = 0.0f32;
    let mut sim = 0.0f32;
    let mut wsum = 0.0f32;
    for (r, i, w) in [
        (r00, i00, w00),
        (r10, i10, w10),
        (r01, i01, w01),
        (r11, i11, w11),
    ] {
        if r.is_finite() && i.is_finite() {
            sre += r * w;
            sim += i * w;
            wsum += w;
        }
    }
    if wsum > 1e-6 {
        let inv = 1.0 / wsum;
        (sre * inv, sim * inv)
    } else {
        (f32::NAN, f32::NAN)
    }
}

#[inline(always)]
fn eval_nearest_pair(src: &BandSource<'_>, u: f32, v: f32) -> (f32, f32) {
    if !src.contains_sample(u, v) {
        return (f32::NAN, f32::NAN);
    }
    let col = fast_floor_i32(u + 0.5).0;
    let row = fast_floor_i32(v + 0.5).0;
    src.sample_complex_checked(col, row)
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
    sum_only: bool,
) -> (f32, f32) {
    let (mut sre, mut sim) = (0.0f64, 0.0f64);
    let (wsum, single) = visit_footprint(src, u, v, scale_x, scale_y, |re, im, area| {
        sre += re * area;
        sim += im * area;
    });
    let f32_exact = |x: f64| f64::from(x as f32) == x;
    if wsum <= 1e-12 {
        (f32::NAN, f32::NAN)
    } else if sum_only {
        (sre as f32, sim as f32)
    } else if let Some((re, im)) = single
        && f32_exact(re)
        && f32_exact(im)
    {
        // For an f32 value, `(0.0 + re * area) / area` rounds back to `re` (with `-0.0` becoming
        // `0.0`, hence the `+ 0.0`), so the single-pixel average skips both divisions.
        (re as f32 + 0.0, im as f32 + 0.0)
    } else {
        ((sre / wsum) as f32, (sim / wsum) as f32)
    }
}

#[inline(always)]
fn eval_separable_pair<const N: usize>(
    src: &BandSource<'_>,
    x0: i32,
    y0: i32,
    offset: i32,
    wx: [f32; N],
    wy: [f32; N],
) -> Option<(f32, f32)> {
    let (mut sre, mut sim, mut wsum) = (0.0f32, 0.0f32, 0.0f32);
    for j in 0..N {
        let ry = y0 + (j as i32) - offset;
        for i in 0..N {
            let (re, im) = src.sample_complex_checked(x0 + (i as i32) - offset, ry);
            if re.is_finite() && im.is_finite() {
                let w = wx[i] * wy[j];
                sre += re * w;
                sim += im * w;
                wsum += w;
            }
        }
    }
    (wsum >= 0.5).then(|| (sre / wsum, sim / wsum))
}

/// Resample a complex [`BandSource`] in Cartesian `(re, im)` coordinates across any [`ResampleMode`]
/// before nonlinear projection.
#[inline]
pub fn sample_complex_pair_scaled(
    src: &BandSource<'_>,
    u: f32,
    v: f32,
    scale_x: f32,
    scale_y: f32,
    mode: ResampleMode,
) -> (f32, f32) {
    if !u.is_finite() || !v.is_finite() {
        return (f32::NAN, f32::NAN);
    }
    if kernel_widens(mode, scale_x, scale_y) {
        let sx = scale_x.abs().max(1.0);
        let sy = scale_y.abs().max(1.0);
        let base_r: f32 = match mode {
            ResampleMode::Bilinear => 1.0,
            ResampleMode::Cubic | ResampleMode::CubicSpline => 2.0,
            ResampleMode::Lanczos => 3.0,
            _ => 1.0,
        };
        let rx = (base_r * sx).ceil() as i32;
        let ry = (base_r * sy).ceil() as i32;
        let cx = u.floor() as i32;
        let cy = v.floor() as i32;
        let weight_fn = |d: f32| -> f32 {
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
                ResampleMode::Lanczos => lanczos3_weight(ad),
                _ => 0.0,
            }
        };
        let mut sre = 0.0f64;
        let mut sim = 0.0f64;
        let mut wsum = 0.0f64;
        let mut wtot = 0.0f64;
        for j in -ry..=ry {
            let py = cy + j;
            let wy = weight_fn((py as f32 - v) / sy);
            if wy == 0.0 {
                continue;
            }
            for i in -rx..=rx {
                let px = cx + i;
                let wx = weight_fn((px as f32 - u) / sx);
                if wx == 0.0 {
                    continue;
                }
                let w = f64::from(wx * wy);
                wtot += w;
                let (re, im) = src.sample_complex_f64_checked(px, py);
                if re.is_finite() && im.is_finite() {
                    sre += re * w;
                    sim += im * w;
                    wsum += w;
                }
            }
        }
        return if wsum >= 0.5 * wtot && wsum > 1e-12 {
            ((sre / wsum) as f32, (sim / wsum) as f32)
        } else {
            (f32::NAN, f32::NAN)
        };
    }

    match mode {
        ResampleMode::Nearest => eval_nearest_pair(src, u, v),
        ResampleMode::Bilinear => eval_bilinear_pair(src, u, v),
        ResampleMode::Cubic => eval_cubic_pair(src, u, v),
        ResampleMode::CubicSpline => {
            if !src.contains_sample(u, v) {
                return (f32::NAN, f32::NAN);
            }
            let (x0, fx) = fast_floor_i32(u);
            let (y0, fy) = fast_floor_i32(v);
            eval_separable_pair(src, x0, y0, 1, cubic_spline_weights(fx), cubic_spline_weights(fy))
                .unwrap_or((f32::NAN, f32::NAN))
        }
        ResampleMode::Lanczos => {
            if !src.contains_sample(u, v) {
                return (f32::NAN, f32::NAN);
            }
            let (x0, fx) = fast_floor_i32(u);
            let (y0, fy) = fast_floor_i32(v);
            let l6 = |f: f32| std::array::from_fn::<_, 6, _>(|i| lanczos3_weight((i as f32 - 2.0) - f));
            eval_separable_pair(src, x0, y0, 2, l6(fx), l6(fy))
                .unwrap_or_else(|| eval_bilinear_pair(src, u, v))
        }
        ResampleMode::Gauss => {
            if !src.contains_sample(u, v) {
                return (f32::NAN, f32::NAN);
            }
            let cx = u.round() as i32;
            let cy = v.round() as i32;
            let (mut sre, mut sim, mut wsum, mut wtot) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for dy in -1..=1 {
                let ry = cy + dy;
                let ydiff = ry as f32 - v;
                for dx in -1..=1 {
                    let rx = cx + dx;
                    let xdiff = rx as f32 - u;
                    let w = (-0.888_888_9 * (xdiff * xdiff + ydiff * ydiff)).exp();
                    wtot += w;
                    let (re, im) = src.sample_complex_checked(rx, ry);
                    if re.is_finite() && im.is_finite() {
                        sre += re * w;
                        sim += im * w;
                        wsum += w;
                    }
                }
            }
            if wsum >= 0.5 * wtot && wsum > 1e-6 {
                (sre / wsum, sim / wsum)
            } else {
                (f32::NAN, f32::NAN)
            }
        }
        ResampleMode::Sum => eval_footprint_pair(src, u, v, scale_x, scale_y, true),
        ResampleMode::Average
        | ResampleMode::Mode
        | ResampleMode::Rms
        | ResampleMode::Min
        | ResampleMode::Max
        | ResampleMode::Med
        | ResampleMode::Q1
        | ResampleMode::Q3 => eval_footprint_pair(src, u, v, scale_x, scale_y, false),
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
            return f32::NAN;
        }
        let p = if matches!(mode, ResampleMode::Sum) {
            spow as f32
        } else {
            (spow / wsum) as f32
        };
        return if matches!(complex_mode, ComplexMode::Db) {
            fast_db_from_power(p)
        } else {
            p
        };
    }

    let (re, im) = sample_complex_pair_scaled(src, u, v, scale_x, scale_y, mode);
    project_complex(re, im, complex_mode)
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
    if mode == ResampleMode::Nearest {
        if !u.is_finite() || !v.is_finite() || !src.contains_sample(u, v) {
            return f64::NAN;
        }
        let (re, im) = src.sample_complex_f64_checked(fast_floor_i32(u + 0.5).0, fast_floor_i32(v + 0.5).0);
        return project_complex_f64(re, im, complex_mode);
    }
    f64::from(sample_complex_general_scaled(
        src,
        u,
        v,
        scale_x,
        scale_y,
        mode,
        complex_mode,
    ))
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
            let denom = (s_p1[oi] * s_p2[oi]).sqrt();
            out[oi] = if denom <= 1e-24 {
                0.0
            } else {
                (s_re[oi].hypot(s_im[oi]) / denom).clamp(0.0, 1.0) as f32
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
            let du = if N >= 2 && dx != 0 {
                (u_rows[py][px] - u_rows[py][px_nb]) * (dx.signum() as f32)
            } else {
                0.0
            };
            let dv = if N >= 2 && dy != 0 {
                (v_rows[py_nb][px] - v_rows[py][px]) * (-dy.signum() as f32)
            } else {
                0.0
            };
            let u = u_rows[py][px] + (dx.abs() as f32) * du;
            let v = v_rows[py][px] + (dy.abs() as f32) * dv;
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
