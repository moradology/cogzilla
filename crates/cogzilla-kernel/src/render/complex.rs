//! Complex SAR / InSAR Cartesian `(re, im)` resampling, projection (`amplitude`, `intensity`,
//! `db`, `phase`, `real`, `imag`), and two-band interferometric `coherence`.
//!
//! Spatial resampling and multi-looking ALWAYS interpolate `(re, im)` (or linear power for
//! incoherent multi-looking) BEFORE evaluating nonlinear `atan2(im, re)` phase or `10 * log10`
//! decibels so `±π` branch cuts never interpolate to false `0.0` fringes.

use bytes::Bytes;
use cogzilla_proj::CoordPlan;
pub use cogzilla_raster::ComplexMode;

use crate::source::BandSource;

use super::{
    PlanScale, ResampleFloat, ResampleMode, SingleBandStyle, cubic_weights, empty_tile_bytes,
    for_each_pixel_in_row, kernel_widens, nearest_index_f64, render_plane_single,
    widened::{WIDE_MAX_TAPS, positive_share_valid, widened_axis_taps, widened_scale},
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
        ComplexMode::Phase => rastermath::math::fast_atan2_f32(im, re),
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

fn footprint_cells(
    src: &BandSource<'_>,
    u: f64,
    v: f64,
    sx: f64,
    sy: f64,
) -> impl Iterator<Item = (i32, i32, f64)> + use<> {
    super::NativeFootprint {
        x: super::support::horizontal_footprint(src, u, sx),
        y: super::support::footprint_axis(v, sy, src.ifd_h()),
    }
    .weighted_cells()
}

/// Reduce finite Cartesian pairs using source-cell overlap areas. Complex values
/// have no ordering, and Mode retains its historical average behavior.
pub fn sample_complex_footprint_f64(
    src: &BandSource<'_>,
    cells: impl Iterator<Item = (i32, i32, f64)>,
    mode: ResampleMode,
) -> (f64, f64) {
    if !matches!(
        mode,
        ResampleMode::Average | ResampleMode::Mode | ResampleMode::Rms | ResampleMode::Sum
    ) {
        return (f64::NAN, f64::NAN);
    }
    let (mut sre, mut sim, mut weight) = (0., 0., 0.);
    let (mut sre_sq, mut sim_sq) = (0., 0.);
    let mut single = None;
    for (x, y, area) in cells {
        let (re, im) = src.sample_complex_f64_checked(x, y);
        if !(re.is_finite() && im.is_finite()) {
            continue;
        }
        single = (weight == 0.).then_some((re, im));
        weight += area;
        sre += re * area;
        sim += im * area;
        if mode == ResampleMode::Rms {
            sre_sq += re * re * area;
            sim_sq += im * im * area;
        }
    }
    if weight == 0.0 {
        (f64::NAN, f64::NAN)
    } else if mode == ResampleMode::Sum {
        (sre, sim)
    } else if let Some((re, im)) = single {
        (re + 0.0, im + 0.0)
    } else if mode == ResampleMode::Rms {
        // Preserve mean power and use the component means to choose the phase quadrant.
        let signed_rms = |sum: f64, sum_sq: f64| {
            let rms = (sum_sq / weight).sqrt();
            if sum < 0.0 { -rms } else { rms }
        };
        (signed_rms(sre, sre_sq), signed_rms(sim, sim_sq))
    } else {
        (sre / weight, sim / weight)
    }
}

/// Resample a complex [`BandSource`] in Cartesian `(re, im)` coordinates
/// before nonlinear projection. Min, Max and quantiles return a NaN pair because complex
/// samples have no ordering. Mode retains its historical footprint-average behavior.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline)]
pub fn sample_complex_pair_scaled(
    src: &BandSource<'_>,
    u: f32,
    v: f32,
    scale_x: f32,
    scale_y: f32,
    mode: ResampleMode,
) -> (f32, f32) {
    let (re, im) = sample_complex_pair_f64_scaled(
        src,
        f64::from(u) + f64::from(src.origin().col),
        f64::from(v) + f64::from(src.origin().row),
        scale_x.into(),
        scale_y.into(),
        mode,
    );
    (re as f32, im as f32)
}

/// Resample Cartesian components at double-precision source coordinates.
#[inline]
pub fn sample_complex_pair_f64_scaled(
    src: &BandSource<'_>,
    u: f64,
    v: f64,
    scale_x: f64,
    scale_y: f64,
    mode: ResampleMode,
) -> (f64, f64) {
    if !u.is_finite() || !v.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    if mode.is_footprint() {
        return sample_complex_footprint_f64(
            src,
            footprint_cells(src, u, v, scale_x, scale_y),
            mode,
        );
    }
    let (scale_x, scale_y) = (scale_x as f32, scale_y as f32);
    match mode {
        _ if !src.contains_sample_f64(u, v) => (f64::NAN, f64::NAN),
        ResampleMode::Nearest => {
            src.sample_complex_f64_checked(nearest_index_f64(u), nearest_index_f64(v))
        }
        _ if kernel_widens(mode, scale_x, scale_y) => {
            pair_widened(src, u, v, scale_x, scale_y, mode)
        }
        _ => pair_unwidened(src, u, v, mode),
    }
}

/// Weighted `(re, im)` accumulator mirroring the scalar samplers' `(sum, valid_weight)` pair.
#[derive(Default)]
struct PairAcc {
    re: f64,
    im: f64,
    wsum: f64,
}

impl PairAcc {
    #[inline(always)]
    fn add(&mut self, src: &BandSource<'_>, x: i32, y: i32, w: f64) {
        let (re, im) = src.sample_complex_f64_checked(x, y);
        if re.is_finite() && im.is_finite() {
            self.re += re * w;
            self.im += im * w;
            self.wsum += w;
        }
    }

    #[inline(always)]
    fn normalized(&self) -> (f64, f64) {
        (self.re / self.wsum, self.im / self.wsum)
    }
}

#[inline(always)]
fn in_raster(src: &BandSource<'_>, x: i32, y: i32) -> bool {
    (src.periodic_x() || (0..src.ifd_w()).contains(&x)) && (0..src.ifd_h()).contains(&y)
}

/// `(re, im)` twin of the scalar `f64` bilinear stencil: at least half the in-raster weight must
/// be valid, so interior nodata collars do not bloat while raster corners stay intact.
fn pair_bilinear(src: &BandSource<'_>, u: f64, v: f64) -> (f64, f64) {
    let (x0, y0) = (u.floor(), v.floor());
    let (fx, fy) = (u - x0, v - y0);
    let (x0, y0) = (x0 as i32, y0 as i32);
    let mut acc = PairAcc::default();
    let mut in_wtot = 0.0f64;
    for (dy, wy) in [1.0 - fy, fy].into_iter().enumerate() {
        for (dx, wx) in [1.0 - fx, fx].into_iter().enumerate() {
            let (x, y) = (x0 + dx as i32, y0 + dy as i32);
            let w = wx * wy;
            if w != 0.0 && in_raster(src, x, y) {
                in_wtot += w;
                acc.add(src, x, y, w);
            }
        }
    }
    if acc.wsum >= 0.5 * in_wtot && acc.wsum > f64::POINT_WEIGHT_EPS {
        acc.normalized()
    } else {
        (f64::NAN, f64::NAN)
    }
}

/// `(re, im)` twin of `sample_general_unwidened_impl::<f64>` for the fixed point kernels.
fn pair_unwidened(src: &BandSource<'_>, u: f64, v: f64, mode: ResampleMode) -> (f64, f64) {
    let (x0, y0) = (u.floor() as i32, v.floor() as i32);
    let (fx, fy) = (u - u.floor(), v - v.floor());
    let mut acc = PairAcc::default();
    let mut in_wtot = 0.0f64;
    match mode {
        ResampleMode::Bilinear => pair_bilinear(src, u, v),
        ResampleMode::Cubic => {
            // Unnormalised Catmull–Rom; any missing or out-of-raster tap falls back to bilinear.
            let (wx, wy) = (cubic_weights(fx), cubic_weights(fy));
            for (dy, wy) in wy.into_iter().enumerate() {
                if wy == 0.0 {
                    continue;
                }
                for (dx, wx) in wx.into_iter().enumerate() {
                    if wx == 0.0 {
                        continue;
                    }
                    let (x, y) = (x0 + dx as i32 - 1, y0 + dy as i32 - 1);
                    let (re, im) = src.sample_complex_f64_checked(x, y);
                    if !(re.is_finite() && im.is_finite()) {
                        return pair_bilinear(src, u, v);
                    }
                    acc.re += re * (wx * wy);
                    acc.im += im * (wx * wy);
                }
            }
            (acc.re, acc.im)
        }
        ResampleMode::CubicSpline => {
            let (wx, wy) = (f64::cubic_spline_weights(fx), f64::cubic_spline_weights(fy));
            for (j, wyj) in wy.into_iter().enumerate() {
                for (i, wxi) in wx.into_iter().enumerate() {
                    let (x, y) = (x0 + i as i32 - 1, y0 + j as i32 - 1);
                    if in_raster(src, x, y) {
                        in_wtot += wxi * wyj;
                        acc.add(src, x, y, wxi * wyj);
                    }
                }
            }
            if acc.wsum >= 0.5 * in_wtot && acc.wsum > f64::POINT_WEIGHT_EPS {
                acc.normalized()
            } else {
                (f64::NAN, f64::NAN)
            }
        }
        ResampleMode::Lanczos => {
            let lanczos = |f: f64| {
                std::array::from_fn::<f64, 6, _>(|k| f64::lanczos3_weight(k as f64 - 2.0 - f))
            };
            let (wx, wy) = (lanczos(fx), lanczos(fy));
            for (j, wyj) in wy.into_iter().enumerate() {
                for (i, wxi) in wx.into_iter().enumerate() {
                    let w = wxi * wyj;
                    if w != 0.0 {
                        acc.add(src, x0 + i as i32 - 2, y0 + j as i32 - 2, w);
                    }
                }
            }
            // Like the scalar sampler, this needs half the full kernel weight on valid pixels and
            // otherwise falls back to bilinear.
            let wtot = wx.iter().sum::<f64>() * wy.iter().sum::<f64>();
            if acc.wsum >= f64::MIN_SIGNED_SHARE * wtot {
                acc.normalized()
            } else {
                pair_bilinear(src, u, v)
            }
        }
        ResampleMode::Gauss => {
            let (cx, cy) = (u.round() as i32, v.round() as i32);
            for y in cy - 1..=cy + 1 {
                for x in cx - 1..=cx + 1 {
                    if in_raster(src, x, y) {
                        let (dx, dy) = (f64::from(x) - u, f64::from(y) - v);
                        let w = (f64::GAUSS_NEG_COEFF * (dx * dx + dy * dy)).exp();
                        in_wtot += w;
                        acc.add(src, x, y, w);
                    }
                }
            }
            if acc.wsum >= 0.5 * in_wtot && acc.wsum > f64::POINT_WEIGHT_EPS {
                acc.normalized()
            } else {
                (f64::NAN, f64::NAN)
            }
        }
        _ => (f64::NAN, f64::NAN),
    }
}

/// `(re, im)` twin of the `f64` widened convolution sampler: GDAL kernel scale capped at
/// `WIDE_MAX_TAPS`, positive kernels (`Bilinear`, `CubicSpline`) need half the in-raster weight,
/// and negative-lobe kernels (`Cubic`, `Lanczos`) need half the full kernel weight or fall back to
/// the widened tent.
fn pair_widened(
    src: &BandSource<'_>,
    u: f64,
    v: f64,
    scale_x: f32,
    scale_y: f32,
    mode: ResampleMode,
) -> (f64, f64) {
    let mut wx = [0.0f64; WIDE_MAX_TAPS];
    let mut wy = [0.0f64; WIDE_MAX_TAPS];
    let (x0, nx) = widened_axis_taps(mode, u, widened_scale(mode, scale_x), &mut wx);
    let (y0, ny) = widened_axis_taps(mode, v, widened_scale(mode, scale_y), &mut wy);
    let (wx, wy) = (&wx[..nx], &wy[..ny]);
    let wtot = wx.iter().sum::<f64>() * wy.iter().sum::<f64>();
    let in_axis = |start: i32, w: &[f64], lim: i32| -> f64 {
        w.iter()
            .enumerate()
            .filter(|&(i, _)| (0..lim).contains(&(start + i as i32)))
            .map(|(_, &w)| w)
            .sum()
    };
    let in_wx = if src.periodic_x() {
        wx.iter().sum()
    } else {
        in_axis(x0, wx, src.ifd_w())
    };
    let in_wtot = in_wx * in_axis(y0, wy, src.ifd_h());
    let mut acc = PairAcc::default();
    for (j, &wyj) in wy.iter().enumerate() {
        let y = y0 + j as i32;
        if !(0..src.ifd_h()).contains(&y) {
            continue;
        }
        for (i, &wxi) in wx.iter().enumerate() {
            acc.add(src, x0 + i as i32, y, wxi * wyj);
        }
    }
    let positive = matches!(mode, ResampleMode::Bilinear | ResampleMode::CubicSpline);
    let valid = if positive {
        positive_share_valid(acc.wsum, in_wtot, || {
            let (re, im) =
                src.sample_complex_f64_checked(nearest_index_f64(u), nearest_index_f64(v));
            re.is_finite() && im.is_finite()
        })
    } else {
        acc.wsum >= f64::MIN_SIGNED_SHARE * wtot
    };
    if valid && acc.wsum > 1e-6 {
        acc.normalized()
    } else if positive {
        (f64::NAN, f64::NAN)
    } else {
        pair_widened(src, u, v, scale_x, scale_y, ResampleMode::Bilinear)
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
        && matches!(
            mode,
            ResampleMode::Average | ResampleMode::Rms | ResampleMode::Sum
        )
        && (scale_x.abs() > 1.25 || scale_y.abs() > 1.25)
    {
        let mut spow = 0.0f64;
        let mut wsum = 0.;
        for (x, y, area) in footprint_cells(
            src,
            f64::from(u) + f64::from(src.origin().col),
            f64::from(v) + f64::from(src.origin().row),
            scale_x.into(),
            scale_y.into(),
        ) {
            let (re, im) = src.sample_complex_f64_checked(x, y);
            if re.is_finite() && im.is_finite() {
                spow += (re * re + im * im) * area;
                wsum += area;
            }
        }
        if wsum <= 1e-12 {
            return f64::NAN;
        }
        let p = if matches!(mode, ResampleMode::Sum) {
            spow
        } else {
            spow / wsum
        };
        return if matches!(complex_mode, ComplexMode::Db) {
            if p > 0.0 { 10.0 * p.log10() } else { f64::NAN }
        } else {
            p
        };
    }

    let (re, im) = sample_complex_pair_f64_scaled(
        src,
        f64::from(u) + f64::from(src.origin().col),
        f64::from(v) + f64::from(src.origin().row),
        scale_x.into(),
        scale_y.into(),
        mode,
    );
    project_complex_f64(re, im, complex_mode)
}

/// Relative magnitude threshold below which a sliding-window running sum is
/// recomputed locally to prevent catastrophic cancellation from an earlier
/// high-magnitude element (losing at most ~20 of 53 `f64` significand bits
/// before refreshing, well above `f32`'s 24-bit precision).
const BOX_SUM_CANCEL_THRESHOLD: f64 = 1e-6;

/// Neumaier compensated sum over a single window, returning `(sum, peak_abs)`.
#[inline]
fn neumaier_sum_with_peak(iter: impl Iterator<Item = f64>) -> (f64, f64) {
    let mut sum = 0.0f64;
    let mut comp = 0.0f64;
    let mut peak = 0.0f64;
    for v in iter {
        let av = v.abs();
        if av > peak {
            peak = av;
        }
        let t = sum + v;
        if sum.abs() >= av {
            comp += (sum - t) + v;
        } else {
            comp += (v - t) + sum;
        }
        sum = t;
    }
    let total = sum + comp;
    (total, peak.max(total.abs()))
}

/// Separable $O(1)/\text{px}$ box-sum helper over a halo-padded `(out_w + 2*halo) x (out_h + 2*halo)` plane.
///
/// Tracks the peak magnitude touched by each running sum and refreshes the
/// current window via [`neumaier_sum_with_peak`] only when the running sum's
/// magnitude drops below [`BOX_SUM_CANCEL_THRESHOLD`] of that peak, preventing
/// catastrophic cancellation on high-dynamic-range inputs while staying $O(1)/\text{px}$
/// on ordinary rasters.
fn box_sum_halo(
    src: &[f64],
    out_w: usize,
    out_h: usize,
    halo: usize,
    h_sum: &mut [f64],
) -> Vec<f64> {
    let pw = out_w + 2 * halo;
    let win = 2 * halo + 1;
    let inter_h = out_h + 2 * halo;
    for y in 0..inter_h {
        let srow = y * pw;
        let drow = y * out_w;
        let (mut acc, mut peak) = neumaier_sum_with_peak(src[srow..srow + win].iter().copied());
        h_sum[drow] = acc;
        for x in 1..out_w {
            let enter = src[srow + x + win - 1];
            let leave = src[srow + x - 1];
            acc += enter - leave;
            peak = peak.max(enter.abs()).max(leave.abs()).max(acc.abs());
            if acc.abs() < peak * BOX_SUM_CANCEL_THRESHOLD {
                (acc, peak) = neumaier_sum_with_peak(src[srow + x..srow + x + win].iter().copied());
            }
            h_sum[drow + x] = acc;
        }
    }
    let mut out = vec![0.0f64; out_w * out_h];
    for x in 0..out_w {
        let (mut vs, mut peak) = neumaier_sum_with_peak((0..win).map(|y| h_sum[y * out_w + x]));
        out[x] = vs;
        for y in 1..out_h {
            let enter = h_sum[(y + win - 1) * out_w + x];
            let leave = h_sum[(y - 1) * out_w + x];
            vs += enter - leave;
            peak = peak.max(enter.abs()).max(leave.abs()).max(vs.abs());
            if vs.abs() < peak * BOX_SUM_CANCEL_THRESHOLD {
                (vs, peak) = neumaier_sum_with_peak((y..y + win).map(|ry| h_sum[ry * out_w + x]));
            }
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
                (s_re[oi].hypot(s_im[oi]) / (s_p1[oi].sqrt() * s_p2[oi].sqrt())).clamp(0.0, 1.0)
                    as f32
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
    debug_assert_eq!(src.origin(), plan.origin());
    if src.all_nodata() {
        return empty_tile_bytes(N as u32, style.format, 1);
    }
    let scale = PlanScale::new(plan, style.resample);
    if matches!(
        style.format,
        super::OutputFormat::RawF64 | super::OutputFormat::NpyF64 | super::OutputFormat::Npy
    ) {
        return super::rgb::encode_sampled_planes(plan, style.format, |_, _, u, v| {
            let (sx, sy) = scale.at(u, v);
            [sample_complex_f64_general_scaled(
                src,
                u,
                v,
                sx,
                sy,
                style.resample,
                complex_mode,
            )]
        });
    }
    let mut plane = vec![f32::NAN; N * N];
    for py in 0..N {
        let row_off = py * N;
        for_each_pixel_in_row(plan, py, |px, u, v| {
            let (sx, sy) = scale.at(u, v);
            plane[row_off + px] =
                sample_complex_general_scaled(src, u, v, sx, sy, style.resample, complex_mode);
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
    debug_assert_eq!(src1.origin(), plan.origin());
    debug_assert_eq!(src2.origin(), plan.origin());
    if src1.all_nodata() || src2.all_nodata() {
        return empty_tile_bytes(N as u32, style.format, 1);
    }
    let w = window.clamp(3, 15);
    let halo = (w as usize) / 2;
    let pad = N + 2 * halo;
    let scale = PlanScale::new(plan, style.resample);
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
        let py_nb = if dy < 0 {
            1.min(N - 1)
        } else {
            N.saturating_sub(2)
        };
        for ox in 0..pad {
            let px = (ox as isize - halo as isize).clamp(0, N as isize - 1) as usize;
            let dx = (ox as isize - halo as isize) - px as isize;
            let px_nb = if dx < 0 {
                1.min(N - 1)
            } else {
                N.saturating_sub(2)
            };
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
            let (sx, sy) = scale.at(u, v);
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
        return super::rgb::encode_sampled_planes(plan, style.format, |x, y, _, _| {
            [plane[y * N + x]]
        });
    }
    render_plane_single::<N>(&plane, style)
}

#[cfg(test)]
mod tests;
