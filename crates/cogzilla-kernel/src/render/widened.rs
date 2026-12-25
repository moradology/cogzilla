//! Widened convolution resampling (GDAL-compatible downsampling kernels).

use std::cell::RefCell;
use std::sync::LazyLock;

use cogzilla_proj::CoordPlan;
use cogzilla_raster::sanitize_inactive_tap;

use super::{
    ResampleFloat, ResampleMode, coord_plan_scale, for_each_pixel_in_row,
    sample_general_unwidened_impl,
};
use crate::source::BandSource;

const LANCZOS3_LUT_STEPS: usize = 2048;
const LANCZOS3_LUT_SCALE: f32 = LANCZOS3_LUT_STEPS as f32 / 3.0;

static LANCZOS3_LUT: LazyLock<[f32; LANCZOS3_LUT_STEPS + 2]> = LazyLock::new(|| {
    let mut lut = [0.0f32; LANCZOS3_LUT_STEPS + 2];
    lut[0] = 1.0;
    for i in 1..LANCZOS3_LUT_STEPS {
        let ax = (i as f64) * (3.0 / LANCZOS3_LUT_STEPS as f64);
        let t = std::f64::consts::FRAC_PI_3 * ax;
        let s = t.sin();
        lut[i] = ((3.0 - 4.0 * s * s) * s * s / (3.0 * t * t)) as f32;
    }
    lut[LANCZOS3_LUT_STEPS] = 0.0;
    lut[LANCZOS3_LUT_STEPS + 1] = 0.0;
    lut
});

/// Fast Lanczos-3 kernel weight `sinc(x) * sinc(x / 3)` via 2048-entry linear-interpolated LUT
/// on `[0, 3]` (max error `< 1e-6`, zero `sin()` calls).
#[inline(always)]
pub(super) fn lanczos3_lut(ax: f32) -> f32 {
    if ax < 1e-6 {
        return 1.0;
    }
    if ax == 1.0 || ax == 2.0 || ax >= 3.0 {
        return 0.0;
    }
    let lut = &*LANCZOS3_LUT;
    let f = ax * LANCZOS3_LUT_SCALE;
    let idx = f as usize;
    let frac = f - idx as f32;
    // SAFETY: `ax < 3.0` implies `f < 2048.0`, so `idx <= 2047` and `idx + 1 <= 2048 < 2050`.
    let (v0, v1) = unsafe { (*lut.get_unchecked(idx), *lut.get_unchecked(idx + 1)) };
    v0 + frac * (v1 - v0)
}

// GDAL resamples with bilinear, cubic, cubicspline and lanczos as convolution kernels. When the
// output is coarser than the source (both in the warper, `GWKResample`, and in RasterIO's
// `GDALResampleChunk_Convolution`), it stretches the kernel by the shrink factor: with `s` source
// pixels per output pixel, the support grows from `r` to `r * s` source pixels and each tap at
// distance `d` from the sample point weighs `K(d / s)`, normalised by the sum of the weights. The
// fixed 2x2 / 4x4 / 6x6 samplers above only see the pixels next to the sample point, which aliases
// when zoomed out. Upsampling (`s <= 1`) keeps the fixed kernels.

/// Most taps per axis the widened sampler evaluates. Beyond this (only reachable when a COG
/// without overviews is shrunk more than ~20x) the kernel stops widening.
pub(super) const WIDE_MAX_TAPS: usize = 128;

#[inline(always)]
fn conv_kernel_radius(mode: ResampleMode) -> f32 {
    f32::from(mode.convolution_radius())
}

pub use cogzilla_raster::coord_scale::gdal_kernel_scale;

/// Kernel scale actually used by the widened sampler (GDAL's scale, capped at `WIDE_MAX_TAPS`).
#[inline(always)]
pub(super) fn widened_scale(mode: ResampleMode, s: f32) -> f32 {
    let r = conv_kernel_radius(mode).max(1.0);
    gdal_kernel_scale(s).min((WIDE_MAX_TAPS as f32 - 2.0) / (2.0 * r))
}

/// True when `mode` is one of GDAL's convolution kernels and the source-pixel footprint
/// `(scale_x, scale_y)` shrinks the image on either axis, so the kernel must widen.
#[inline]
pub fn kernel_widens(mode: ResampleMode, scale_x: f32, scale_y: f32) -> bool {
    mode.convolution_radius() != 0
        && (gdal_kernel_scale(scale_x) > 1.0 || gdal_kernel_scale(scale_y) > 1.0)
}

/// Support radius, in source pixels, of `mode` at the source-pixel footprint `scale` (for fetch
/// margins). `0` for modes that are not convolution kernels.
#[inline]
pub fn widened_kernel_radius(mode: ResampleMode, scale: f32) -> f32 {
    conv_kernel_radius(mode) * widened_scale(mode, scale)
}

/// GDAL's kernel functions: `GWKBilinear` (tent), `GWKCubic` (Keys, `a = -0.5`), `GWKBSpline`
/// (cubic B-spline) and `GWKLanczosSinc` (radius 3).
#[inline(always)]
fn conv_kernel_weight<T: ResampleFloat>(mode: ResampleMode, x: T) -> T {
    let ax = x.abs();
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    match mode {
        ResampleMode::Bilinear if ax < one => one - ax,
        ResampleMode::Cubic if ax < one => {
            (T::from_f64(1.5) * ax - T::from_f64(2.5)) * ax * ax + one
        }
        ResampleMode::Cubic if ax < two => {
            ((T::from_f64(-0.5) * ax + T::from_f64(2.5)) * ax - T::from_f64(4.0)) * ax + two
        }
        ResampleMode::CubicSpline if ax < one => {
            (T::from_f64(0.5) * ax - one) * ax * ax + T::from_f64(2.0 / 3.0)
        }
        ResampleMode::CubicSpline if ax < two => {
            let t = two - ax;
            t * t * t * T::from_f64(1.0 / 6.0)
        }
        ResampleMode::Lanczos => T::lanczos3_weight(ax),
        _ => T::ZERO,
    }
}

/// Sealed float specialization (`f32` / `f64`) for widened convolution resampling.
pub(super) trait WidenedFloat: ResampleFloat {
    const ROW_GROUPED_ACCUM: bool;

    fn fill_axis_weights(mode: ResampleMode, c: Self, s: Self, start: i32, w: &mut [Self]);
    fn accumulate_fast_block(
        src: &BandSource<'_>,
        x0: i32,
        wx: &[Self],
        y0: i32,
        wy: &[Self],
        wtot: Self,
    ) -> Option<(Self, Self, Self, Self)>;
}

impl WidenedFloat for f32 {
    const ROW_GROUPED_ACCUM: bool = true;

    #[inline(always)]
    fn fill_axis_weights(mode: ResampleMode, c: Self, s: Self, start: i32, w: &mut [Self]) {
        let inv = 1.0 / s;
        for (i, wk) in w.iter_mut().enumerate() {
            let j = start + i as i32;
            *wk = conv_kernel_weight(mode, (j as f32 - c) * inv);
        }
    }

    #[inline(always)]
    fn accumulate_fast_block(
        src: &BandSource<'_>,
        x0: i32,
        wx: &[Self],
        y0: i32,
        wy: &[Self],
        wtot: Self,
    ) -> Option<(Self, Self, Self, Self)> {
        let nx = wx.len();
        let ny = wy.len();
        // Clean f32 block, kernel up to 4 or 8 columns wide: pad the columns with zero weights to a
        // fixed width so each source row is one vector multiply-add.
        if src.is_unscaled_no_nodata() && nx <= 8 {
            let k = if nx <= 4 { 4 } else { 8 };
            if let Some((band, base, stride)) = src.rect_in_block(x0, y0, k as u32, ny as u32)
                && let Some(sl) = band.data.as_f32_slice()
            {
                let acc = if k == 4 {
                    widened_accumulate_fixed::<4>(sl, base, stride, wx, wy)
                } else {
                    widened_accumulate_fixed::<8>(sl, base, stride, wx, wy)
                };
                return Some((acc, wtot, wtot, wtot));
            }
        }
        let block = src.rect_in_block(x0, y0, nx as u32, ny as u32);
        if let Some((band, base, stride)) = block
            && !src.no_nodata()
            && src.nodata_override().is_none()
            && src.scale_offset().is_none()
        {
            // One block that may hold nodata (`NaN` once read as f32): skip those taps.
            let mut sum = 0.0f32;
            let mut wsum = 0.0f32;
            for (j, &wyj) in wy.iter().enumerate() {
                if wyj == 0.0 {
                    continue;
                }
                let off = base + j * stride;
                let mut rs = 0.0f32;
                let mut rw = 0.0f32;
                for (i, &wxi) in wx.iter().enumerate() {
                    // SAFETY: rect_in_block confirmed all nx by ny taps fit this validated band.
                    let s = unsafe { band.data.get_f32_unchecked(off + i) };
                    if wxi != 0.0 && !s.is_nan() {
                        rs += s * wxi;
                        rw += wxi;
                    }
                }
                sum += rs * wyj;
                wsum += rw * wyj;
            }
            return Some((sum, wsum, wtot, wtot));
        }
        if let Some((band, base, stride)) = block
            && src.is_unscaled_no_nodata()
        {
            let mut acc = 0.0f32;
            if let Some(sl) = band.data.as_f32_slice() {
                for (j, &wyj) in wy.iter().enumerate() {
                    if wyj == 0.0 {
                        continue;
                    }
                    let row = &sl[base + j * stride..base + j * stride + nx];
                    let mut r = 0.0f32;
                    for (a, b) in row.iter().zip(wx) {
                        r += sanitize_inactive_tap(*a, *b) * b;
                    }
                    acc += r * wyj;
                }
            } else {
                for (j, &wyj) in wy.iter().enumerate() {
                    if wyj == 0.0 {
                        continue;
                    }
                    let off = base + j * stride;
                    let mut r = 0.0f32;
                    for (i, &wxi) in wx.iter().enumerate() {
                        // SAFETY: rect_in_block confirmed all nx by ny taps fit this validated band.
                        let v = unsafe { band.data.get_f32_unchecked(off + i) };
                        r += sanitize_inactive_tap(v, wxi) * wxi;
                    }
                    acc += r * wyj;
                }
            }
            return Some((acc, wtot, wtot, wtot));
        }
        None
    }
}

impl WidenedFloat for f64 {
    const ROW_GROUPED_ACCUM: bool = false;

    #[inline(always)]
    fn fill_axis_weights(mode: ResampleMode, c: Self, s: Self, start: i32, w: &mut [Self]) {
        for (i, wk) in w.iter_mut().enumerate() {
            let j = start + i as i32;
            *wk = conv_kernel_weight(mode, (j as f64 - c) / s);
        }
    }

    #[inline(always)]
    fn accumulate_fast_block(
        _: &BandSource<'_>,
        _: i32,
        _: &[Self],
        _: i32,
        _: &[Self],
        _: Self,
    ) -> Option<(Self, Self, Self, Self)> {
        None
    }
}

/// Taps of the widened kernel along one axis for sample position `c` (source pixel-centre
/// coordinates) at kernel scale `s`: every source pixel `j` with `|j - c| < radius * s`, weighed
/// `K((j - c) / s)`. Writes the weights into `w` and returns `(first_pixel, tap_count)`.
#[inline(always)]
pub(super) fn widened_axis_taps<T: WidenedFloat>(
    mode: ResampleMode,
    c: T,
    s: f32,
    w: &mut [T],
) -> (i32, usize) {
    let s_t = T::from_f64(s as f64);
    let r = T::from_f64(conv_kernel_radius(mode) as f64) * s_t;
    let start = (c - r).to_f64().floor() as i32 + 1;
    let stop = (c + r).to_f64().ceil() as i32 - 1;
    let n = ((stop - start + 1).max(0) as usize).min(w.len());
    T::fill_axis_weights(mode, c, s_t, start, &mut w[..n]);
    (start, n)
}

/// `sum_j wy[j] * sum_i wx[i] * sl[base + j * stride + i]` over `K` columns (`wx` zero-padded).
#[inline(always)]
fn widened_accumulate_fixed<const K: usize>(
    sl: &[f32],
    base: usize,
    stride: usize,
    wx: &[f32],
    wy: &[f32],
) -> f32 {
    let mut wk = [0.0f32; K];
    wk[..wx.len()].copy_from_slice(wx);
    let mut col = [0.0f32; K];
    for (j, &wyj) in wy.iter().enumerate() {
        if wyj == 0.0 {
            continue;
        }
        let off = base + j * stride;
        if let Some(row) = sl[off..].first_chunk::<K>() {
            for k in 0..K {
                col[k] += row[k] * wyj;
            }
        }
    }
    let mut acc = 0.0f32;
    for k in 0..K {
        acc += sanitize_inactive_tap(col[k], wk[k]) * wk[k];
    }
    acc
}

/// [`widened_accumulate_fixed`] skipping `NaN` (nodata) values: `(sum, valid_weight)`.
#[inline(always)]
fn widened_accumulate_fixed_nan<const K: usize>(
    sl: &[f32],
    base: usize,
    stride: usize,
    wx: &[f32],
    wy: &[f32],
) -> (f32, f32) {
    let mut col = [0.0f32; K];
    let mut colw = [0.0f32; K];
    for (j, &wyj) in wy.iter().enumerate() {
        if wyj == 0.0 {
            continue;
        }
        let off = base + j * stride;
        if let Some(row) = sl[off..].first_chunk::<K>() {
            for k in 0..K {
                let ok = !row[k].is_nan();
                col[k] += if ok { row[k] * wyj } else { 0.0 };
                colw[k] += if ok { wyj } else { 0.0 };
            }
        }
    }
    let mut sum = 0.0f32;
    let mut wsum = 0.0f32;
    for k in 0..K {
        sum += sanitize_inactive_tap(col[k], wx[k]) * wx[k];
        wsum += colw[k] * wx[k];
    }
    (sum, wsum)
}

/// Sum of `w[i] * value` over the valid taps of the `wx.len() x wy.len()` footprint at `(x0, y0)`,
/// with the valid, full-kernel, and in-raster weights: `(sum, valid_weight, total_weight, in_raster_weight)`.
#[inline(always)]
fn widened_accumulate<T: WidenedFloat>(
    src: &BandSource<'_>,
    x0: i32,
    wx: &[T],
    y0: i32,
    wy: &[T],
) -> (T, T, T, T) {
    let mut wxs = T::ZERO;
    for &w in wx {
        wxs += w;
    }
    let mut wys = T::ZERO;
    for &w in wy {
        wys += w;
    }
    let wtot = wxs * wys;
    if let Some(fast) = T::accumulate_fast_block(src, x0, wx, y0, wy, wtot) {
        return fast;
    }
    let w_lim = src.ifd_w();
    let h_lim = src.ifd_h();
    let mut in_wx = T::ZERO;
    for (i, &wxi) in wx.iter().enumerate() {
        let rx = x0 + i as i32;
        if src.periodic_x() || (rx >= 0 && rx < w_lim) {
            in_wx += wxi;
        }
    }
    let mut in_wy = T::ZERO;
    let mut sum = T::ZERO;
    let mut wsum = T::ZERO;
    for (j, &wyj) in wy.iter().enumerate() {
        let ry = y0 + j as i32;
        if wyj == T::ZERO || ry < 0 || ry >= h_lim {
            continue;
        }
        in_wy += wyj;
        if T::ROW_GROUPED_ACCUM {
            let mut rs = T::ZERO;
            let mut rw = T::ZERO;
            for (i, &wxi) in wx.iter().enumerate() {
                let s = T::sample_checked(src, x0 + i as i32, ry);
                if wxi != T::ZERO && !s.is_nan() {
                    rs += s * wxi;
                    rw += wxi;
                }
            }
            sum += rs * wyj;
            wsum += rw * wyj;
        } else {
            for (i, &wxi) in wx.iter().enumerate() {
                let s = T::sample_checked(src, x0 + i as i32, ry);
                if wxi != T::ZERO && !s.is_nan() {
                    sum += s * wxi * wyj;
                    wsum += wxi * wyj;
                }
            }
        }
    }
    (sum, wsum, wtot, in_wx * in_wy)
}

/// Half-weight test of a positive kernel: `valid` of `total` weight lies on valid pixels.
#[inline(always)]
pub(super) fn positive_share_valid<T: ResampleFloat>(
    valid: T,
    total: T,
    centre_valid: impl FnOnce() -> bool,
) -> bool {
    let excess = valid - T::from_f64(0.5) * total;
    let tol = T::SHARE_TOL * total;
    excess > tol || (excess >= -tol && centre_valid())
}

/// Normalise a widened-kernel accumulation. Kernels with negative lobes (cubic, lanczos) fall back
/// to the widened tent when less than half the full kernel weight lands on valid pixels (raster
/// edges, nodata); positive kernels (bilinear, cubic_spline) require at least half of the
/// in-raster kernel weight (`in_wtot`) to be valid so raster corners stay intact while interior
/// nodata collars do not bloat.
///
/// Symmetric footprints often split into exact halves, which rounding must not decide (#3279). There
/// a positive kernel takes the validity of the source pixel under the sample point
/// (`centre_valid`), the pixel whose validity GDAL's warper requires.
#[inline(always)]
fn widened_finish<T: WidenedFloat>(
    mode: ResampleMode,
    sum: T,
    wsum: T,
    wtot: T,
    in_wtot: T,
    centre_valid: impl FnOnce() -> bool,
) -> Option<T> {
    let positive = matches!(mode, ResampleMode::Bilinear | ResampleMode::CubicSpline);
    let eps = T::from_f64(1e-6);
    if positive {
        if positive_share_valid(wsum, in_wtot, centre_valid) && wsum > eps {
            Some(sum / wsum)
        } else {
            Some(T::NAN)
        }
    } else if wsum >= T::MIN_SIGNED_SHARE * wtot && wsum > eps {
        Some(sum / wsum)
    } else {
        None
    }
}

/// The value that every valid tap of a footprint shares, `None` when two differ. Normalised weights
/// can miss it by an ULP, which would tilt flat terrain (#3160).
#[inline(always)]
fn flat_value<T: WidenedFloat>(
    src: &BandSource<'_>,
    x0: i32,
    wx: &[T],
    y0: i32,
    wy: &[T],
) -> Option<T> {
    let mut flat = None;
    for (ry, _) in (y0..).zip(wy).filter(|(_, w)| **w != T::ZERO) {
        for (rx, _) in (x0..).zip(wx).filter(|(_, w)| **w != T::ZERO) {
            let s = T::sample_checked(src, rx, ry);
            if !s.is_nan() && *flat.get_or_insert(s) != s {
                return None;
            }
        }
    }
    flat
}

/// GDAL-style widened convolution sample at `(u, v)` for `Bilinear` / `Cubic` / `CubicSpline` /
/// `Lanczos` with source-pixel footprint `(scale_x, scale_y)` (see the section comment). An axis
/// whose scale is `<= 1` keeps the fixed kernel on that axis; when neither axis widens this is the
/// fixed point sampler, with its own edge and nodata rules.
pub fn sample_kernel_widened(
    src: &BandSource<'_>,
    u: f32,
    v: f32,
    scale_x: f32,
    scale_y: f32,
    mode: ResampleMode,
) -> f32 {
    sample_kernel_widened_impl(src, u, v, scale_x, scale_y, mode)
}

#[inline(never)]
fn sample_unwidened<T: ResampleFloat>(
    src: &BandSource<'_>,
    u: T,
    v: T,
    scale_x: f32,
    scale_y: f32,
    mode: ResampleMode,
) -> T {
    sample_general_unwidened_impl(src, u, v, scale_x.into(), scale_y.into(), mode)
}

#[inline(always)]
fn sample_kernel_widened_impl<T: WidenedFloat>(
    src: &BandSource<'_>,
    u: T,
    v: T,
    scale_x: f32,
    scale_y: f32,
    mode: ResampleMode,
) -> T {
    if !kernel_widens(mode, scale_x, scale_y) {
        return sample_unwidened(src, u, v, scale_x, scale_y, mode);
    }
    if !T::contains_sample(src, u, v) {
        return T::NAN;
    }
    let sx = widened_scale(mode, scale_x);
    let sy = widened_scale(mode, scale_y);
    // Size the tap buffers to the kernel so the common small kernels don't clear 1 KiB per sample.
    let need = (2.0 * conv_kernel_radius(mode) * sx.max(sy)).ceil() as usize + 1;
    let val = if need <= 8 {
        sample_kernel_widened_taps::<T, 8>(src, u, v, sx, sy, mode)
    } else if need <= 24 {
        sample_kernel_widened_taps::<T, 24>(src, u, v, sx, sy, mode)
    } else {
        sample_kernel_widened_taps::<T, WIDE_MAX_TAPS>(src, u, v, sx, sy, mode)
    };
    match val {
        Some(val) => val,
        None => sample_kernel_widened_impl(src, u, v, scale_x, scale_y, ResampleMode::Bilinear),
    }
}

#[inline(always)]
fn sample_kernel_widened_taps<T: WidenedFloat, const M: usize>(
    src: &BandSource<'_>,
    u: T,
    v: T,
    sx: f32,
    sy: f32,
    mode: ResampleMode,
) -> Option<T> {
    let mut wx = [T::ZERO; M];
    let mut wy = [T::ZERO; M];
    let (x0, nx) = widened_axis_taps(mode, u, sx, &mut wx);
    let (y0, ny) = widened_axis_taps(mode, v, sy, &mut wy);
    let x0 = x0.saturating_add(T::origin(src).col);
    let y0 = y0.saturating_add(T::origin(src).row);
    let (sum, wsum, wtot, in_wtot) = widened_accumulate(src, x0, &wx[..nx], y0, &wy[..ny]);
    let val = widened_finish(mode, sum, wsum, wtot, in_wtot, || {
        !T::sample_nearest_point(src, u, v).is_nan()
    })?;
    if mode == ResampleMode::Bilinear
        && !val.is_nan()
        && let Some(flat) = flat_value(src, x0, &wx[..nx], y0, &wy[..ny])
    {
        return Some(flat);
    }
    Some(val)
}

/// Most taps per axis [`WidenedSampler`] caches; wider kernels go straight to
/// [`sample_kernel_widened`].
const WIDE_CACHE_TAPS: usize = 16;
/// Entries in [`WidenedSampler`]'s direct-mapped column-weight cache.
const WIDE_CACHE_COLS: usize = 4096;

/// Cached taps of one axis position: key (`f32` bits of the coordinate), first pixel, tap count
/// and the weights normalised to sum to 1, zero-padded to `WIDE_CACHE_TAPS`.
#[derive(Clone, Copy)]
struct CachedTaps {
    key: u32,
    first: i32,
    count: u32,
    w: [f32; WIDE_CACHE_TAPS],
}

impl CachedTaps {
    const EMPTY: Self = Self {
        // A NaN key never matches a finite coordinate.
        key: 0x7fc0_0000,
        first: 0,
        count: 0,
        w: [0.0; WIDE_CACHE_TAPS],
    };

    #[inline(always)]
    fn fill(&mut self, mode: ResampleMode, c: f32, s: f32) {
        let (first, n) = widened_axis_taps(mode, c, s, &mut self.w);
        let sum: f32 = self.w[..n].iter().sum();
        let inv = if sum.abs() > 1e-12 { 1.0 / sum } else { 0.0 };
        for w in &mut self.w[..n] {
            *w *= inv;
        }
        self.w[n..].fill(0.0);
        self.key = c.to_bits();
        self.first = first;
        self.count = n as u32;
    }
}

/// [`sample_kernel_widened`] for one request (fixed mode and footprint) sampled pixel by pixel from
/// coordinate maps. It remembers the row weights of the last `v` and the column weights of recent
/// `u` values, so maps whose rows share `v` and whose columns repeat `u` (every same-CRS bbox and
/// preview) compute each kernel weight once instead of once per pixel, and it reads clean blocks
/// with fixed-width (4, 8 or 16 column) multiply-adds. Not `Sync`: one per thread.
pub struct WidenedSampler {
    mode: ResampleMode,
    scale_x: f32,
    scale_y: f32,
    sx: f32,
    sy: f32,
    /// Padded column width (4, 8 or 16), or 0 when the kernel is too wide to cache or not widened.
    width: usize,
    row: std::cell::UnsafeCell<CachedTaps>,
    cols: std::cell::UnsafeCell<Vec<CachedTaps>>,
    grid: Option<std::cell::UnsafeCell<GridPlanes>>,
}

impl std::fmt::Debug for WidenedSampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WidenedSampler")
            .field("mode", &self.mode)
            .field("scale_x", &self.scale_x)
            .field("scale_y", &self.scale_y)
            .field("width", &self.width)
            .finish_non_exhaustive()
    }
}

/// Most output pixels for which [`WidenedSampler::with_grid`] keeps whole planes (16 MiB each).
const WIDE_GRID_MAX_PIXELS: usize = 4 << 20;
/// Most source bands whose planes one [`WidenedSampler`] keeps.
const WIDE_GRID_MAX_PLANES: usize = 16;

/// Source instance and the mutable parts of its sampling configuration.
type PlaneKey = (
    u64,
    cogzilla_proj::PlanOrigin,
    Option<u64>,
    Option<(u64, u64)>,
);

/// Separable source grid of a [`WidenedSampler`] with the planes computed on it so far.
struct GridPlanes {
    us: Vec<f32>,
    vs: Vec<f32>,
    planes: Vec<GridPlane>,
}

struct GridPlane {
    key: PlaneKey,
    data: std::rc::Rc<[f32]>,
}

impl WidenedSampler {
    /// A sampler that also knows the maps are the separable source grid `us` x `vs`:
    /// [`Self::grid_plane`] then gives a band's whole plane, computed once with
    /// [`widened_plane_separable`]. `None` when the grid exceeds `WIDE_GRID_MAX_PIXELS`.
    pub fn with_grid(
        mode: ResampleMode,
        scale_x: f32,
        scale_y: f32,
        us: Vec<f32>,
        vs: Vec<f32>,
    ) -> Option<Self> {
        if us.is_empty()
            || vs.is_empty()
            || us.len().saturating_mul(vs.len()) > WIDE_GRID_MAX_PIXELS
        {
            return None;
        }
        let mut s = Self::new(mode, scale_x, scale_y);
        s.grid = Some(std::cell::UnsafeCell::new(GridPlanes {
            us,
            vs,
            planes: Vec::new(),
        }));
        Some(s)
    }

    /// A sampler without the column-tap cache, for maps whose columns do not repeat `u`
    /// (reprojections), where every lookup would miss.
    pub fn new_uncached(mode: ResampleMode, scale_x: f32, scale_y: f32) -> Self {
        let mut s = Self::new(mode, scale_x, scale_y);
        s.cols = std::cell::UnsafeCell::new(Vec::new());
        s
    }

    /// `src`'s widened plane on the grid (row-major, `us.len()` wide): at each output pixel the
    /// value [`Self::sample`] gives at that pixel's grid coordinates. Computed on first use per
    /// band; `None` without a grid or when the band cannot be keyed or cached.
    pub fn grid_plane(&self, src: &BandSource<'_>) -> Option<std::rc::Rc<[f32]>> {
        // SAFETY: as in `sample`, the sampler is `!Sync` and never re-entered.
        let g = unsafe { &mut *self.grid.as_ref()?.get() };
        let key = (
            src.grid_id,
            src.origin(),
            src.nodata_override().map(f64::to_bits),
            src.scale_offset_f64()
                .map(|(s, o)| (s.to_bits(), o.to_bits())),
        );
        if let Some(p) = g.planes.iter().find(|p| p.key == key) {
            return Some(p.data.clone());
        }
        if g.planes.len() >= WIDE_GRID_MAX_PLANES
            || (src.all_nodata() && src.blocks().iter().all(Option::is_none))
        {
            return None;
        }
        let data: std::rc::Rc<[f32]> =
            widened_plane_separable(&g.us, &g.vs, src, self.mode, self.scale_x, self.scale_y)
                .into();
        g.planes.push(GridPlane {
            key,
            data: data.clone(),
        });
        Some(data)
    }

    pub fn new(mode: ResampleMode, scale_x: f32, scale_y: f32) -> Self {
        let sx = widened_scale(mode, scale_x);
        let sy = widened_scale(mode, scale_y);
        let need = (2.0 * conv_kernel_radius(mode) * sx.max(sy)).ceil() as usize + 1;
        let width = match need {
            // `sample_kernel_widened` hands these to the fixed point sampler.
            _ if !kernel_widens(mode, scale_x, scale_y) => 0,
            0..=4 => 4,
            5..=8 => 8,
            9..=WIDE_CACHE_TAPS => WIDE_CACHE_TAPS,
            _ => 0,
        };
        let slots = if width > 0 { WIDE_CACHE_COLS } else { 0 };
        Self {
            mode,
            scale_x,
            scale_y,
            sx,
            sy,
            width,
            row: std::cell::UnsafeCell::new(CachedTaps::EMPTY),
            cols: std::cell::UnsafeCell::new(vec![CachedTaps::EMPTY; slots]),
            grid: None,
        }
    }

    /// Same value as `sample_kernel_widened(src, u, v, scale_x, scale_y, mode)`.
    #[inline]
    pub fn sample(&self, src: &BandSource<'_>, u: f32, v: f32) -> f32 {
        if self.width == 0 {
            return sample_kernel_widened(src, u, v, self.scale_x, self.scale_y, self.mode);
        }
        if !src.contains_sample(u, v) {
            return f32::NAN;
        }
        // SAFETY: `WidenedSampler` is `!Sync` (it holds `UnsafeCell`s) and `sample` never re-enters
        // itself, so these are the only live references to the caches.
        let row = unsafe { &mut *self.row.get() };
        // SAFETY: The column cell is distinct from row and shares the same non-reentrancy guarantee.
        let cols = unsafe { &mut *self.cols.get() };
        if row.key != v.to_bits() {
            row.fill(self.mode, v, self.sy);
        }
        let mut fresh = CachedTaps::EMPTY;
        let col: &CachedTaps = if cols.is_empty() {
            fresh.fill(self.mode, u, self.sx);
            &fresh
        } else {
            let ub = u.to_bits();
            let col = &mut cols[((ub ^ (ub >> 13)) as usize) & (WIDE_CACHE_COLS - 1)];
            if col.key != ub {
                col.fill(self.mode, u, self.sx);
            }
            col
        };
        let (x0, y0, ny) = (
            col.first.saturating_add(src.origin().col),
            row.first.saturating_add(src.origin().row),
            row.count as usize,
        );
        let wy = &row.w[..ny];
        let keep_flat = |val: f32| {
            if self.mode == ResampleMode::Bilinear && !val.is_nan() {
                let wx = &col.w[..col.count as usize];
                flat_value(src, x0, wx, y0, wy).unwrap_or(val)
            } else {
                val
            }
        };
        let block = if src.nodata_override().is_none() && src.scale_offset().is_none() {
            src.rect_in_block(x0, y0, self.width as u32, ny as u32)
                .and_then(|(band, base, stride)| Some((band.data.as_f32_slice()?, base, stride)))
        } else {
            None
        };
        let (sum, wsum, wtot, in_wtot) = match block {
            // Weights are normalised and zero-padded: on clean data the sum is the value.
            Some((sl, base, stride)) if src.no_nodata() => {
                return keep_flat(match self.width {
                    4 => widened_accumulate_fixed::<4>(sl, base, stride, &col.w[..4], wy),
                    8 => widened_accumulate_fixed::<8>(sl, base, stride, &col.w[..8], wy),
                    _ => widened_accumulate_fixed::<WIDE_CACHE_TAPS>(sl, base, stride, &col.w, wy),
                });
            }
            Some((sl, base, stride)) => {
                let (sum, wsum) = match self.width {
                    4 => widened_accumulate_fixed_nan::<4>(sl, base, stride, &col.w[..4], wy),
                    8 => widened_accumulate_fixed_nan::<8>(sl, base, stride, &col.w[..8], wy),
                    _ => widened_accumulate_fixed_nan::<WIDE_CACHE_TAPS>(
                        sl, base, stride, &col.w, wy,
                    ),
                };
                (sum, wsum, 1.0, 1.0)
            }
            None => widened_accumulate(src, x0, &col.w[..col.count as usize], y0, wy),
        };
        // Pre-normalized cached weights can differ from raw `wsum / in_wtot` by ~1 ULP; near
        // the half-weight boundary delegate to the canonical per-pixel sampler so CPU and GPU agree.
        if matches!(
            self.mode,
            ResampleMode::Bilinear | ResampleMode::CubicSpline
        ) && (wsum - 0.5 * in_wtot).abs() <= 4.0 * f32::SHARE_TOL * in_wtot
        {
            return sample_kernel_widened(src, u, v, self.scale_x, self.scale_y, self.mode);
        }
        let centre_valid = || !f32::sample_nearest_point(src, u, v).is_nan();
        match widened_finish(self.mode, sum, wsum, wtot, in_wtot, centre_valid) {
            Some(val) => keep_flat(val),
            None => sample_kernel_widened(
                src,
                u,
                v,
                self.scale_x,
                self.scale_y,
                ResampleMode::Bilinear,
            ),
        }
    }
}

/// `f64` twin of [`sample_kernel_widened`] for wide dtypes (`Uint32`, `Int32`, `Float64`, ...).
pub fn sample_f64_kernel_widened(
    src: &BandSource<'_>,
    u: f64,
    v: f64,
    scale_x: f32,
    scale_y: f32,
    mode: ResampleMode,
) -> f64 {
    sample_kernel_widened_impl(src, u, v, scale_x, scale_y, mode)
}

/// Scratch for [`widened_plane_separable`]: source row segment, ring of horizontal-pass rows
/// (sums and, on data with nodata, valid weights), the source row held by each ring slot, and a
/// row of vertical-pass valid weights.
struct WideScratch {
    seg: Vec<f32>,
    hs: Vec<f32>,
    hw: Vec<f32>,
    /// On bilinear data with nodata, a ring of [`tap_ranges_nan`] rows for each bound.
    hlo: Vec<f32>,
    hhi: Vec<f32>,
    /// The range of the output row, as `[lo, hi]` halves.
    range: Vec<f32>,
    tags: Vec<i32>,
    wrow: Vec<f32>,
    col_ok: Vec<bool>,
    row_ok: Vec<bool>,
}

impl WideScratch {
    fn prepare(
        &mut self,
        us: &[f32],
        vs: &[f32],
        src: &BandSource<'_>,
        tbl: SeparableTables<'_>,
        seg_w: usize,
        need_inbounds: bool,
    ) -> bool {
        for (mask, coords, taps, size, horizontal) in [
            (&mut self.col_ok, us, tbl.cols, src.ifd_w(), true),
            (&mut self.row_ok, vs, tbl.rows, src.ifd_h(), false),
        ] {
            mask.clear();
            mask.extend(coords.iter().enumerate().map(|(k, &coord)| {
                let (start, weights) = taps.taps(k);
                (if horizontal {
                    src.contains_x(coord)
                } else {
                    src.contains_y(coord)
                }) && (!need_inbounds || (start >= 0 && start + weights.len() as i32 <= size))
            }));
        }
        // Fixed-width dots may read past the segment into this zero-weight tail.
        let end = seg_w + tbl.cols.stride;
        if self.seg.len() < end {
            self.seg.resize(end, 0.0);
        }
        self.seg[seg_w..end].fill(0.0);
        self.tags.clear();
        self.tags.resize(tbl.rows.stride + 1, i32::MIN);
        self.col_ok.iter().all(|&ok| ok)
    }

    #[inline]
    fn trim_oversized(&mut self) {
        super::trim_tls_vec(&mut self.hs, 64 * 1024);
        super::trim_tls_vec(&mut self.hw, 64 * 1024);
        super::trim_tls_vec(&mut self.hlo, 64 * 1024);
        super::trim_tls_vec(&mut self.hhi, 64 * 1024);
        super::trim_tls_vec(&mut self.range, 16 * 1024);
        super::trim_tls_vec(&mut self.seg, 16 * 1024);
        super::trim_tls_vec(&mut self.tags, 1024);
        super::trim_tls_vec(&mut self.wrow, 16 * 1024);
        super::trim_tls_vec(&mut self.col_ok, 16 * 1024);
        super::trim_tls_vec(&mut self.row_ok, 16 * 1024);
    }

    #[cfg(test)]
    fn retained_bytes(&self) -> usize {
        (self.seg.capacity()
            + self.hs.capacity()
            + self.hw.capacity()
            + self.wrow.capacity()
            + self.hlo.capacity()
            + self.hhi.capacity()
            + self.range.capacity())
            * std::mem::size_of::<f32>()
            + self.tags.capacity() * std::mem::size_of::<i32>()
            + (self.col_ok.capacity() + self.row_ok.capacity()) * std::mem::size_of::<bool>()
    }
}

struct WideScratchGuard<'a>(std::cell::RefMut<'a, WideScratch>);

impl Drop for WideScratchGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.trim_oversized();
    }
}

thread_local! {
    static WIDE_SCRATCH: RefCell<WideScratch> = const {
        RefCell::new(WideScratch {
            seg: Vec::new(),
            hs: Vec::new(),
            hw: Vec::new(),
            hlo: Vec::new(),
            hhi: Vec::new(),
            range: Vec::new(),
            tags: Vec::new(),
            wrow: Vec::new(),
            col_ok: Vec::new(),
            row_ok: Vec::new(),
        })
    };
}

/// Precomputed widened-kernel taps for every output column (or row) of a separable plan.
#[derive(Debug)]
pub(super) struct AxisTapTable {
    start: Vec<i32>,
    count: Vec<u32>,
    stride: usize,
    /// `len * stride` weights, normalised to sum to 1 per entry.
    weights: Vec<f32>,
    /// Bilinear entries hold only nonzero weights, and their passes keep the value of equal taps:
    /// rounded weights would tilt flat terrain (#3160).
    bilinear: bool,
}

impl AxisTapTable {
    pub(super) fn build(
        mode: ResampleMode,
        coords: &[f32],
        scale: f32,
        lim: i32,
        org: i32,
        fixed_cubic: bool,
    ) -> Self {
        let s = widened_scale(mode, scale);
        let bound = ((2.0 * conv_kernel_radius(mode) * s).ceil() as usize + 1).min(WIDE_MAX_TAPS);
        let mut start = Vec::with_capacity(coords.len());
        let mut count = Vec::with_capacity(coords.len());
        let mut packed = vec![0.0f32; coords.len() * bound];
        let mut tmp = [0.0f32; WIDE_MAX_TAPS];
        let mut most = 0usize;
        let bilinear = mode == ResampleMode::Bilinear;
        for (k, &c) in coords.iter().enumerate() {
            let (st, n) =
                if BandSource::axis_contains_sample_f64(f64::from(c) + f64::from(org), lim) {
                    if fixed_cubic {
                        let base = c.floor();
                        let w4 = super::cubic_weights(c - base);
                        tmp[..4].copy_from_slice(&w4);
                        ((base as i32).saturating_sub(1), 4)
                    } else {
                        widened_axis_taps(mode, c, s, &mut tmp[..bound])
                    }
                } else {
                    (0, 0)
                };
            // A tent weight can round to zero at either end.
            let lead = if bilinear {
                tmp[..n].iter().take_while(|w| **w == 0.0).count()
            } else {
                0
            };
            let mut n = n - lead;
            while bilinear && n > 0 && tmp[lead + n - 1] == 0.0 {
                n -= 1;
            }
            let (st, tmp) = (st + lead as i32, &tmp[lead..]);
            let sum: f32 = tmp[..n].iter().sum();
            let inv = if sum.abs() > 1e-12 { 1.0 / sum } else { 0.0 };
            for i in 0..n {
                packed[k * bound + i] = tmp[i] * inv;
            }
            if bilinear && n == 1 {
                packed[k * bound] = 1.0;
            }
            start.push(st.saturating_add(org));
            count.push(n as u32);
            most = most.max(n);
        }
        // The widest entry rounded up to a multiple of 4, so short kernels run as fixed-width,
        // zero-padded dots.
        let stride = (most.max(1).div_ceil(4) * 4).min(bound.div_ceil(4) * 4);
        let mut weights = vec![0.0f32; coords.len() * stride];
        for (k, &n) in count.iter().enumerate() {
            let n = n as usize;
            weights[k * stride..k * stride + n].copy_from_slice(&packed[k * bound..k * bound + n]);
        }
        Self {
            start,
            count,
            stride,
            weights,
            bilinear,
        }
    }

    /// All `stride` weights of entry `k`, zero past its taps.
    #[inline(always)]
    fn taps_padded(&self, k: usize) -> &[f32] {
        &self.weights[k * self.stride..(k + 1) * self.stride]
    }

    #[inline(always)]
    fn taps(&self, k: usize) -> (i32, &[f32]) {
        let n = self.count[k] as usize;
        (
            self.start[k],
            &self.weights[k * self.stride..k * self.stride + n],
        )
    }

    /// The opaque RGB streaming path needs every output sample to have taps,
    /// and every tap (including widened support) to be available in every band.
    pub(super) fn all_taps_in_bounds(&self, rows: &Self, srcs: &[BandSource<'_>]) -> bool {
        !self.count.contains(&0)
            && !rows.count.contains(&0)
            && self
                .span()
                .zip(rows.span())
                .is_some_and(|((c0, c1), (r0, r1))| {
                    srcs.iter().all(|src| src.is_clean_inbounds(c0, c1, r0, r1))
                })
    }

    /// Inclusive range of source pixels touched by any entry, or `None` when no entry has taps.
    fn span(&self) -> Option<(i32, i32)> {
        let mut lo = i32::MAX;
        let mut hi = i32::MIN;
        for (k, &st) in self.start.iter().enumerate() {
            let n = self.count[k] as i32;
            if n > 0 {
                lo = lo.min(st);
                hi = hi.max(st + n - 1);
            }
        }
        (lo <= hi).then_some((lo, hi))
    }
}

/// Render the `N x N` widened-kernel plane of `src` for a plan, as row-major `f32` (`NaN` = no
/// data): [`widened_plane_separable`] for separable plans, [`sample_kernel_widened`] per pixel
/// otherwise.
pub fn widened_plane<const N: usize>(
    plan: &CoordPlan<N>,
    src: &BandSource<'_>,
    mode: ResampleMode,
    scale_x: f32,
    scale_y: f32,
) -> Vec<f32> {
    debug_assert_eq!(src.origin(), plan.origin());
    if let CoordPlan::Separable1D { u, v, .. } = plan {
        return widened_plane_separable(&u[..], &v[..], src, mode, scale_x, scale_y);
    }
    let mut out = vec![f32::NAN; N * N];
    let sampler = WidenedSampler::new_uncached(mode, scale_x, scale_y);
    for py in 0..N {
        for_each_pixel_in_row(plan, py, |px, uu, vv| {
            out[py * N + px] = sampler.sample(src, uu, vv);
        });
    }
    out
}

/// Vector equivalent of `sanitize_inactive_tap`. A nonzero negative lobe
/// is active just like a positive weight.
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
unsafe fn masked_taps(
    a: *const f32,
    b: *const f32,
) -> (crate::simd_f32::ops::V, crate::simd_f32::ops::V) {
    use crate::simd_f32::ops;
    // SAFETY: Both tap pointers address four readable f32 values on this SIMD target.
    unsafe {
        let w = ops::load(b);
        let zero = ops::splat(0.0);
        let inactive = ops::le(ops::abs_and_sign(w).0, zero);
        (ops::select(inactive, zero, ops::load(a)), w)
    }
}

/// SIMD dot product of `K` f32 taps (`K` is 4, 8, 12, or 16).
/// Uses 4-wide `simd_f32::ops` on `aarch64` NEON and `wasm32` `simd128`, and 4-wide tree-reduced
/// accumulators on other targets (breaking the serial FP32 dependency chain for LLVM).
#[inline(always)]
unsafe fn dot_fixed<const K: usize>(a: *const f32, b: *const f32) -> f32 {
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    {
        use crate::simd_f32::ops;
        // SAFETY: K is a multiple of four and the caller supplies K values and weights.
        unsafe {
            let mul = |k| {
                let (v, w) = masked_taps(a.add(k), b.add(k));
                ops::mul(v, w)
            };
            let fma = |k, acc| {
                let (v, w) = masked_taps(a.add(k), b.add(k));
                ops::fma(v, w, acc)
            };
            let sum = match K {
                4 => mul(0),
                8 => fma(4, mul(0)),
                12 => ops::add(fma(8, mul(0)), mul(4)),
                16 => ops::add(fma(8, mul(0)), fma(12, mul(4))),
                _ => unreachable!(),
            };
            ops::hsum(sum)
        }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let mut acc = [0.0f32; 4];
        let mut k = 0;
        while k < K {
            // SAFETY: K is a multiple of four and both inputs contain K elements.
            unsafe {
                for (i, lane) in acc.iter_mut().enumerate() {
                    let w = *b.add(k + i);
                    *lane += sanitize_inactive_tap(*a.add(k + i), w) * w;
                }
            }
            k += 4;
        }
        (acc[0] + acc[1]) + (acc[2] + acc[3])
    }
}

/// `x86_64` AVX2+FMA horizontal pass for `K = 4, 8, 12, 16`: processes 8 taps per `_mm256_fmadd_ps`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn h_pass_fixed_avx2<const K: usize>(
    seg: &[f32],
    gc0: i32,
    cols: &AxisTapTable,
    col_ok: &[bool],
    all_cols_ok: bool,
    hs_row: &mut [f32],
) {
    use std::arch::x86_64::{
        __m128, __m256, _CMP_EQ_OQ, _mm_add_ps, _mm_add_ss, _mm_andnot_ps, _mm_cmpeq_ps,
        _mm_cvtss_f32, _mm_loadu_ps, _mm_movehl_ps, _mm_mul_ps, _mm_setzero_ps, _mm_shuffle_ps,
        _mm256_andnot_ps, _mm256_castps256_ps128, _mm256_cmp_ps, _mm256_extractf128_ps,
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_setzero_ps,
    };
    #[inline(always)]
    unsafe fn hsum128(v: __m128) -> f32 {
        // SAFETY: `h_pass_fixed_avx2` has `#[target_feature(enable = "avx2,fma")]` (implies SSE).
        unsafe {
            let hi = _mm_movehl_ps(v, v);
            let s = _mm_add_ps(v, hi);
            let shuf = _mm_shuffle_ps(s, s, 0x55);
            _mm_cvtss_f32(_mm_add_ss(s, shuf))
        }
    }
    #[inline(always)]
    unsafe fn hsum256(v: __m256) -> f32 {
        // SAFETY: `h_pass_fixed_avx2` has `#[target_feature(enable = "avx2,fma")]` (implies AVX/SSE).
        unsafe {
            let lo = _mm256_castps256_ps128(v);
            let hi = _mm256_extractf128_ps(v, 1);
            hsum128(_mm_add_ps(lo, hi))
        }
    }
    let seg_ptr = seg.as_ptr();
    let w_ptr = cols.weights.as_ptr();
    let starts = &cols.start;
    for (px, out) in hs_row.iter_mut().enumerate() {
        if all_cols_ok || col_ok[px] {
            let off = (starts[px] - gc0) as usize;
            // SAFETY: The column check guarantees K readable samples at off.
            let a = unsafe { seg_ptr.add(off) };
            // SAFETY: Each output column has K padded weights.
            let b = unsafe { w_ptr.add(px * K) };
            // SAFETY: These two K-element spans cover every four- or eight-lane load.
            *out = unsafe {
                let mul4 = |k| {
                    let w = _mm_loadu_ps(b.add(k));
                    let v =
                        _mm_andnot_ps(_mm_cmpeq_ps(w, _mm_setzero_ps()), _mm_loadu_ps(a.add(k)));
                    _mm_mul_ps(v, w)
                };
                let taps8 = |k| {
                    let w = _mm256_loadu_ps(b.add(k));
                    let inactive = _mm256_cmp_ps::<_CMP_EQ_OQ>(w, _mm256_setzero_ps());
                    (_mm256_andnot_ps(inactive, _mm256_loadu_ps(a.add(k))), w)
                };
                let mul8 = || {
                    let (v, w) = taps8(0);
                    _mm256_mul_ps(v, w)
                };
                match K {
                    4 => hsum128(mul4(0)),
                    8 => hsum256(mul8()),
                    12 => {
                        let v8 = mul8();
                        let lo = _mm256_castps256_ps128(v8);
                        let hi = _mm256_extractf128_ps(v8, 1);
                        hsum128(_mm_add_ps(_mm_add_ps(lo, hi), mul4(8)))
                    }
                    16 => {
                        let (v, w) = taps8(8);
                        hsum256(_mm256_fmadd_ps(v, w, mul8()))
                    }
                    _ => unreachable!(),
                }
            };
        }
    }
}

/// Clean horizontal pass with `K`-wide zero-padded taps: `hs_row[px] = sum_i w_i * seg[off + i]`.
#[inline(always)]
fn h_pass_fixed<const K: usize>(
    seg: &[f32],
    gc0: i32,
    cols: &AxisTapTable,
    col_ok: &[bool],
    all_cols_ok: bool,
    hs_row: &mut [f32],
) {
    debug_assert_eq!(cols.stride, K);
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: runtime CPUID check verified AVX2 + FMA support.
            unsafe { h_pass_fixed_avx2::<K>(seg, gc0, cols, col_ok, all_cols_ok, hs_row) };
            return;
        }
    }
    let seg_ptr = seg.as_ptr();
    let w_ptr = cols.weights.as_ptr();
    let starts = &cols.start;
    if all_cols_ok {
        for (px, out) in hs_row.iter_mut().enumerate() {
            let off = (starts[px] - gc0) as usize;
            debug_assert!(off + K <= seg.len());
            // SAFETY: `all_cols_ok` guarantees `starts[px] >= gc0` and `off + K <= seg.len()`,
            // and `cols.weights.len() == hs_row.len() * K`.
            *out = unsafe { dot_fixed::<K>(seg_ptr.add(off), w_ptr.add(px * K)) };
        }
    } else {
        for (px, out) in hs_row.iter_mut().enumerate() {
            if col_ok[px] {
                let off = (starts[px] - gc0) as usize;
                debug_assert!(off + K <= seg.len());
                // SAFETY: col_ok guarantees K samples from off and column px has K padded weights.
                *out = unsafe { dot_fixed::<K>(seg_ptr.add(off), w_ptr.add(px * K)) };
            }
        }
    }
}

/// Clean horizontal pass for arbitrary multiple-of-4 strides (`> 16`): processes 4-wide chunks so
/// LLVM emits NEON/AVX2 FMAs even for heavily widened Lanczos kernels.
#[inline(always)]
fn h_pass_chunks4(
    seg: &[f32],
    gc0: i32,
    cols: &AxisTapTable,
    col_ok: &[bool],
    all_cols_ok: bool,
    hs_row: &mut [f32],
) {
    let stride = cols.stride;
    for (px, out) in hs_row.iter_mut().enumerate() {
        if all_cols_ok || col_ok[px] {
            let off = (cols.start[px] - gc0) as usize;
            let src_sl = &seg[off..off + stride];
            let tap_sl = cols.taps_padded(px);
            // SAFETY: Both slices hold `stride` elements, a multiple of four.
            if cols.bilinear && unsafe { taps_are_flat(src_sl.as_ptr(), tap_sl.as_ptr(), stride) } {
                *out = src_sl[0];
                continue;
            }
            #[cfg(any(
                target_arch = "aarch64",
                all(target_arch = "wasm32", target_feature = "simd128")
            ))]
            {
                use crate::simd_f32::ops;
                // SAFETY: Both slices have stride elements, padded to a multiple of LANES.
                unsafe {
                    let mut v = ops::splat(0.0);
                    let mut k = 0;
                    while k < stride {
                        let (value, weight) =
                            masked_taps(src_sl.as_ptr().add(k), tap_sl.as_ptr().add(k));
                        v = ops::fma(value, weight, v);
                        k += ops::LANES;
                    }
                    *out = ops::hsum(v);
                }
            }
            #[cfg(not(any(
                target_arch = "aarch64",
                all(target_arch = "wasm32", target_feature = "simd128")
            )))]
            {
                let mut acc = [0.0f32; 4];
                for (ac, bc) in src_sl.chunks_exact(4).zip(tap_sl.chunks_exact(4)) {
                    for i in 0..4 {
                        acc[i] += sanitize_inactive_tap(ac[i], bc[i]) * bc[i];
                    }
                }
                *out = (acc[0] + acc[1]) + (acc[2] + acc[3]);
            }
        }
    }
}

/// [`h_pass_fixed`] skipping `NaN` (nodata) values, with the valid weight in `hw_row`.
#[inline(always)]
fn h_pass_fixed_nan<const K: usize>(
    seg: &[f32],
    gc0: i32,
    cols: &AxisTapTable,
    col_ok: &[bool],
    hs_row: &mut [f32],
    hw_row: &mut [f32],
) {
    for (px, (out, wout)) in hs_row.iter_mut().zip(hw_row.iter_mut()).enumerate() {
        if col_ok[px] {
            let off = (cols.start[px] - gc0) as usize;
            if let (Some(a), Some(b)) = (
                seg[off..].first_chunk::<K>(),
                cols.taps_padded(px).first_chunk::<K>(),
            ) {
                let (mut acc, mut wacc) = (0.0f32, 0.0f32);
                for k in 0..K {
                    let ok = b[k] != 0.0 && !a[k].is_nan();
                    acc += if ok { a[k] * b[k] } else { 0.0 };
                    wacc += if ok { b[k] } else { 0.0 };
                }
                *out = acc;
                *wout = wacc;
            }
        }
    }
}

/// [`h_pass_fixed`] for bilinear weights: columns of equal taps are exact.
#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn h_pass_bilinear<const K: usize>(
    seg: &[f32],
    gc0: i32,
    cols: &AxisTapTable,
    col_ok: &[bool],
    hs_row: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: runtime CPUID check verified AVX2 + FMA support.
            unsafe { h_pass_bilinear_avx2::<K>(seg, gc0, cols, col_ok, hs_row) };
            return;
        }
    }
    h_pass_bilinear_each::<K>(seg, gc0, cols, col_ok, 0, hs_row);
}

/// [`h_pass_bilinear`] one column at a time, for the columns of `hs_row` starting at `first`.
#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn h_pass_bilinear_each<const K: usize>(
    seg: &[f32],
    gc0: i32,
    cols: &AxisTapTable,
    col_ok: &[bool],
    first: usize,
    hs_row: &mut [f32],
) {
    for (px, out) in (first..).zip(hs_row) {
        if col_ok[px] {
            let off = (cols.start[px] - gc0) as usize;
            let (a, b) = (seg[off..off + K].as_ptr(), cols.taps_padded(px).as_ptr());
            // SAFETY: Both spans hold K elements.
            *out = unsafe {
                if taps_are_flat(a, b, K) {
                    *a
                } else {
                    dot_fixed::<K>(a, b)
                }
            };
        }
    }
}

/// [`h_pass_bilinear`] eight columns at a time, rounding as [`h_pass_fixed_avx2`] does.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn h_pass_bilinear_avx2<const K: usize>(
    seg: &[f32],
    gc0: i32,
    cols: &AxisTapTable,
    col_ok: &[bool],
    hs_row: &mut [f32],
) {
    use std::arch::x86_64::{
        __m256, _CMP_NEQ_UQ, _mm256_add_ps, _mm256_and_ps, _mm256_blendv_ps, _mm256_castps_si256,
        _mm256_castsi256_ps, _mm256_cmp_ps, _mm256_cmpeq_epi32, _mm256_fmadd_ps, _mm256_hadd_ps,
        _mm256_loadu2_m128, _mm256_mul_ps, _mm256_or_ps, _mm256_packs_epi16, _mm256_packs_epi32,
        _mm256_setzero_ps, _mm256_setzero_si256, _mm256_shuffle_ps, _mm256_storeu_ps,
        _mm256_unpacklo_ps,
    };
    let zero = _mm256_setzero_ps();
    let mut px = 0;
    while px + 8 <= hs_row.len() {
        if col_ok[px..px + 8] != [true; 8] {
            h_pass_bilinear_each::<K>(seg, gc0, cols, col_ok, px, &mut hs_row[px..px + 8]);
            px += 8;
            continue;
        }
        let mut first = [zero; 4];
        let mut differs = [zero; 4];
        let mut sums = [zero; 4];
        // Vector `i` holds columns `px + i` and `px + i + 4`, and the steps below keep to its halves.
        for i in 0..4 {
            let [(a0, b0), (a1, b1)] = [px + i, px + i + 4].map(|px| {
                let off = (cols.start[px] - gc0) as usize;
                debug_assert!(off + K <= seg.len());
                // SAFETY: `col_ok` guarantees K samples from `off`, and each column has K weights.
                unsafe { (seg.as_ptr().add(off), cols.weights.as_ptr().add(px * K)) }
            });
            // SAFETY: The callers below stay within the K values and weights.
            let load = |k: usize| unsafe {
                (
                    _mm256_loadu2_m128(a1.add(k), a0.add(k)),
                    _mm256_loadu2_m128(b1.add(k), b0.add(k)),
                )
            };
            let start = load(0).0;
            first[i] = start;
            let start = _mm256_shuffle_ps::<0>(start, start);
            // The four taps from `k`, those of zero weight as zero, with their weights.
            let mut taps = |k: usize| -> (__m256, __m256) {
                let (v, w) = load(k);
                let active = _mm256_cmp_ps::<_CMP_NEQ_UQ>(w, zero);
                let other = _mm256_and_ps(_mm256_cmp_ps::<_CMP_NEQ_UQ>(v, start), active);
                differs[i] = _mm256_or_ps(differs[i], other);
                (_mm256_and_ps(v, active), w)
            };
            let (v, w) = taps(0);
            let mut sum = _mm256_mul_ps(v, w);
            if K > 4 {
                let (v, w) = taps(4);
                let mut high = _mm256_mul_ps(v, w);
                if K == 16 {
                    let (v, w) = taps(8);
                    sum = _mm256_fmadd_ps(v, w, sum);
                    let (v, w) = taps(12);
                    high = _mm256_fmadd_ps(v, w, high);
                }
                sum = _mm256_add_ps(sum, high);
                if K == 12 {
                    let (v, w) = taps(8);
                    sum = _mm256_add_ps(sum, _mm256_mul_ps(v, w));
                }
            }
            sums[i] = sum;
        }
        let low = |a, b| _mm256_shuffle_ps::<0b01_00_01_00>(a, b);
        let halves = |a, b| _mm256_add_ps(low(a, b), _mm256_shuffle_ps::<0b11_10_11_10>(a, b));
        let sum = _mm256_hadd_ps(halves(sums[0], sums[1]), halves(sums[2], sums[3]));
        let first = low(
            _mm256_unpacklo_ps(first[0], first[1]),
            _mm256_unpacklo_ps(first[2], first[3]),
        );
        // One lane per column, zero where none of its taps differs.
        let differs = differs.map(|d| _mm256_castps_si256(d));
        let differs = _mm256_packs_epi16(
            _mm256_packs_epi32(differs[0], differs[1]),
            _mm256_packs_epi32(differs[2], differs[3]),
        );
        let flat = _mm256_castsi256_ps(_mm256_cmpeq_epi32(differs, _mm256_setzero_si256()));
        let out: &mut [f32] = &mut hs_row[px..px + 8];
        // SAFETY: `out` holds eight values.
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), _mm256_blendv_ps(sum, first, flat)) };
        px += 8;
    }
    h_pass_bilinear_each::<K>(seg, gc0, cols, col_ok, px, &mut hs_row[px..]);
}

/// Whether the `n` taps at `a` with a nonzero weight at `b` all equal the first. `n` is a multiple
/// of four, and data that is not flat stops at the first four.
// SAFETY: The caller supplies `n` readable values and weights.
#[inline(always)]
unsafe fn taps_are_flat(a: *const f32, b: *const f32, n: usize) -> bool {
    (0..n).step_by(4).all(|k| {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{
                _mm_and_ps, _mm_cmpneq_ps, _mm_loadu_ps, _mm_movemask_ps, _mm_set1_ps,
                _mm_setzero_ps,
            };
            // SAFETY: SSE2 is part of x86_64, and k leaves four values and weights.
            unsafe {
                let differs = _mm_cmpneq_ps(_mm_loadu_ps(a.add(k)), _mm_set1_ps(*a));
                let active = _mm_cmpneq_ps(_mm_loadu_ps(b.add(k)), _mm_setzero_ps());
                _mm_movemask_ps(_mm_and_ps(differs, active)) == 0
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            // SAFETY: k leaves four values and weights.
            unsafe {
                (k..k + 4).fold(true, |flat, i| {
                    flat & ((*b.add(i) == 0.0) | (*a.add(i) == *a))
                })
            }
        }
    })
}

/// Least and greatest valid tap of each column, `+Inf` and `-Inf` where none is valid.
#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn tap_ranges_nan<const K: usize>(
    seg: &[f32],
    gc0: i32,
    cols: &AxisTapTable,
    col_ok: &[bool],
    lo_row: &mut [f32],
    hi_row: &mut [f32],
) {
    let (weights, _) = cols.weights.as_chunks::<K>();
    for (px, ((lo_out, hi_out), w)) in lo_row.iter_mut().zip(hi_row).zip(weights).enumerate() {
        if col_ok[px] {
            let off = (cols.start[px] - gc0) as usize;
            (*lo_out, *hi_out) = tap_range(&seg[off..off + K], w);
        }
    }
}

/// Range of the valid `taps` with a nonzero weight, in groups of four.
#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn tap_range(taps: &[f32], weights: &[f32]) -> (f32, f32) {
    let groups = taps.as_chunks::<4>().0.iter().zip(weights.as_chunks().0);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is part of x86_64, and both arrays of a group hold four values.
    unsafe {
        use std::arch::x86_64::{
            _mm_and_ps, _mm_andnot_ps, _mm_cmpneq_ps, _mm_cvtss_f32, _mm_loadu_ps, _mm_max_ps,
            _mm_min_ps, _mm_movehl_ps, _mm_or_ps, _mm_set1_ps, _mm_setzero_ps, _mm_shuffle_ps,
        };
        let (inf, neg_inf) = (_mm_set1_ps(f32::INFINITY), _mm_set1_ps(f32::NEG_INFINITY));
        let (mut lo, mut hi) = (inf, neg_inf);
        for (v, w) in groups {
            let w: &[f32; 4] = w;
            let active = _mm_cmpneq_ps(_mm_loadu_ps(w.as_ptr()), _mm_setzero_ps());
            let v = _mm_and_ps(active, _mm_loadu_ps(v.as_ptr()));
            // Both return their second operand when the first is `NaN`.
            lo = _mm_min_ps(_mm_or_ps(v, _mm_andnot_ps(active, inf)), lo);
            hi = _mm_max_ps(_mm_or_ps(v, _mm_andnot_ps(active, neg_inf)), hi);
        }
        lo = _mm_min_ps(lo, _mm_movehl_ps(lo, lo));
        hi = _mm_max_ps(hi, _mm_movehl_ps(hi, hi));
        (
            _mm_cvtss_f32(_mm_min_ps(lo, _mm_shuffle_ps::<1>(lo, lo))),
            _mm_cvtss_f32(_mm_max_ps(hi, _mm_shuffle_ps::<1>(hi, hi))),
        )
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for (v, w) in groups {
            let w: &[f32; 4] = w;
            for (&v, _) in v.iter().zip(w).filter(|(_, w)| **w != 0.0) {
                widen_range(&mut lo, &mut hi, v, v);
            }
        }
        (lo, hi)
    }
}

/// [`tap_ranges_nan`] for any number of taps.
fn tap_ranges_wide(
    seg: &[f32],
    gc0: i32,
    cols: &AxisTapTable,
    col_ok: &[bool],
    lo_row: &mut [f32],
    hi_row: &mut [f32],
) {
    for (px, (lo, hi)) in lo_row.iter_mut().zip(hi_row).enumerate() {
        if col_ok[px] {
            let off = (cols.start[px] - gc0) as usize;
            (*lo, *hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for &v in &seg[off..off + cols.count[px] as usize] {
                widen_range(lo, hi, v, v);
            }
        }
    }
}

/// [`widen_range`] for each column.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn widen_ranges(lo: &mut [f32], hi: &mut [f32], v_lo: &[f32], v_hi: &[f32]) {
    for (((lo, hi), &v_lo), &v_hi) in lo.iter_mut().zip(hi).zip(v_lo).zip(v_hi) {
        widen_range(lo, hi, v_lo, v_hi);
    }
}

/// Whether a valid share is too close to one half to decide from normalised weights.
#[inline(always)]
fn near_half_share(ws: f32) -> bool {
    (ws - 0.5).abs() <= 4.0 * f32::SHARE_TOL
}

/// Turn weighted sums into the mean of the valid taps, exact where those are all equal, and `NaN`
/// where they carry under half the weight. Returns whether any share is [`near_half_share`].
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn finish_bilinear_row(sums: &mut [f32], weights: &[f32], lo: &[f32], hi: &[f32]) -> bool {
    let mut near = 0u32;
    for (((sum, &ws), &lo), &hi) in sums.iter_mut().zip(weights).zip(lo).zip(hi) {
        let mean = *sum / ws;
        let mean = if lo == hi { lo } else { mean };
        *sum = if ws >= 0.5 { mean } else { f32::NAN };
        near |= u32::from(near_half_share(ws));
    }
    near != 0
}

/// `NaN` fails both comparisons and leaves the range alone.
#[inline(always)]
fn widen_range(lo: &mut f32, hi: &mut f32, v_lo: f32, v_hi: f32) {
    *lo = if v_lo < *lo { v_lo } else { *lo };
    *hi = if v_hi > *hi { v_hi } else { *hi };
}

/// [`v_pass_clean`] for bilinear weights, none of them zero: columns of equal rows are exact.
#[cfg(target_arch = "wasm32")]
fn v_pass_bilinear(hs: &[f32], w: usize, ring: usize, st: i32, wy: &[f32], row_out: &mut [f32]) {
    v_pass_clean(hs, w, ring, st, wy, row_out);
    let row = |j: usize| {
        let start = (st + j as i32).rem_euclid(ring as i32) as usize * w;
        &hs[start..start + w]
    };
    if wy.len() >= 2 {
        let first = row(0);
        for (px, out) in row_out.iter_mut().enumerate() {
            let a = first[px];
            if (1..wy.len()).all(|j| row(j)[px] == a) {
                *out = a;
            }
        }
    }
}

/// [`v_pass_clean`] for bilinear weights, none of them zero: columns of equal rows are exact.
#[cfg(not(target_arch = "wasm32"))]
fn v_pass_bilinear(hs: &[f32], w: usize, ring: usize, st: i32, wy: &[f32], row_out: &mut [f32]) {
    let row = |j: usize| {
        let start = (st + j as i32).rem_euclid(ring as i32) as usize * w;
        &hs[start..start + w]
    };
    match *wy {
        [_] => row_out.copy_from_slice(row(0)),
        [w0, w1] => {
            for ((out, &a), &b) in row_out.iter_mut().zip(row(0)).zip(row(1)) {
                let sum = a * w0 + b * w1;
                *out = if a == b { a } else { sum };
            }
        }
        _ => {
            v_pass_clean(hs, w, ring, st, wy, row_out);
            if wy.len() > 2 {
                keep_flat_rows(w, wy.len(), row, row_out);
            }
        }
    }
}

/// Give each column of `row_out` whose `n` rows are all equal their exact value. Stretches where
/// no column has two equal rows, almost all data that is not flat, cost one comparison.
#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn keep_flat_rows<'a>(w: usize, n: usize, row: impl Fn(usize) -> &'a [f32], row_out: &mut [f32]) {
    const CHUNK: usize = 64;
    let first = row(0);
    for at in (0..w).step_by(CHUNK) {
        let end = w.min(at + CHUNK);
        let first = &first[at..end];
        let mut flat = [1u32; CHUNK];
        for j in 1..n {
            let mut any = 0;
            for ((flat, a), b) in flat.iter_mut().zip(first).zip(&row(j)[at..end]) {
                *flat &= u32::from(a == b);
                any |= *flat;
            }
            if any == 0 {
                break;
            }
            if j == n - 1 {
                for ((out, a), flat) in row_out[at..end].iter_mut().zip(first).zip(flat) {
                    *out = if flat == 1 { *a } else { *out };
                }
            }
        }
    }
}

/// Clean vertical pass over `wy` taps from ring buffer `hs`, unrolled for 4-tap (Cubic/CubicSpline)
/// and 6-tap (1:1/upsampled Lanczos3) so `row_out` is written once per pixel instead of `K` times.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn v_pass_clean(hs: &[f32], w: usize, ring: usize, st: i32, wy: &[f32], row_out: &mut [f32]) {
    let slot_of = |j: usize| (st + j as i32).rem_euclid(ring as i32) as usize * w;
    // Skip inactive rows once per output row, outside the inner pixel loop.
    if wy.contains(&0.0) {
        row_out.fill(0.0);
        for (j, &weight) in wy.iter().enumerate() {
            if weight != 0.0 {
                let start = slot_of(j);
                for (dst, &v) in row_out.iter_mut().zip(&hs[start..start + w]) {
                    *dst += v * weight;
                }
            }
        }
        return;
    }
    match wy.len() {
        4 => {
            let (w0, w1, w2, w3) = (wy[0], wy[1], wy[2], wy[3]);
            let r0 = &hs[slot_of(0)..slot_of(0) + w];
            let r1 = &hs[slot_of(1)..slot_of(1) + w];
            let r2 = &hs[slot_of(2)..slot_of(2) + w];
            let r3 = &hs[slot_of(3)..slot_of(3) + w];
            for px in 0..w {
                row_out[px] = (r0[px] * w0 + r1[px] * w1) + (r2[px] * w2 + r3[px] * w3);
            }
        }
        6 => {
            let (w0, w1, w2, w3, w4, w5) = (wy[0], wy[1], wy[2], wy[3], wy[4], wy[5]);
            let r0 = &hs[slot_of(0)..slot_of(0) + w];
            let r1 = &hs[slot_of(1)..slot_of(1) + w];
            let r2 = &hs[slot_of(2)..slot_of(2) + w];
            let r3 = &hs[slot_of(3)..slot_of(3) + w];
            let r4 = &hs[slot_of(4)..slot_of(4) + w];
            let r5 = &hs[slot_of(5)..slot_of(5) + w];
            for px in 0..w {
                row_out[px] = ((r0[px] * w0 + r1[px] * w1) + (r2[px] * w2 + r3[px] * w3))
                    + (r4[px] * w4 + r5[px] * w5);
            }
        }
        0 => row_out.fill(0.0),
        _ => {
            // Strip-mine in 64-float L1/register chunks so `row_out` is written ONCE for any
            // tap count (`wy.len() = 8, 9, 10, 12, 16, ...`).
            const CHUNK: usize = 64;
            let mut acc = [0.0f32; CHUNK];
            let mut base = 0;
            while base + CHUNK <= w {
                let w0 = wy[0];
                let r0 = &hs[slot_of(0) + base..slot_of(0) + base + CHUNK];
                for i in 0..CHUNK {
                    acc[i] = r0[i] * w0;
                }
                for (j, &wj) in wy.iter().enumerate().skip(1) {
                    let rj = &hs[slot_of(j) + base..slot_of(j) + base + CHUNK];
                    for i in 0..CHUNK {
                        acc[i] += rj[i] * wj;
                    }
                }
                row_out[base..base + CHUNK].copy_from_slice(&acc);
                base += CHUNK;
            }
            if base < w {
                let rem = w - base;
                let w0 = wy[0];
                let r0 = &hs[slot_of(0) + base..slot_of(0) + w];
                for i in 0..rem {
                    acc[i] = r0[i] * w0;
                }
                for (j, &wj) in wy.iter().enumerate().skip(1) {
                    let rj = &hs[slot_of(j) + base..slot_of(j) + w];
                    for i in 0..rem {
                        acc[i] += rj[i] * wj;
                    }
                }
                row_out[base..w].copy_from_slice(&acc[..rem]);
            }
        }
    }
}

/// Widened-kernel plane of `src` on the separable grid `us` (column coordinates) x `vs` (row
/// coordinates), row-major `vs.len() x us.len()` (`NaN` = no data); every value equals
/// [`sample_kernel_widened`] at `(us[px], vs[py])`. Runs as two passes over precomputed
/// per-column / per-row taps: each source row is filtered horizontally once (into a small ring,
/// as consecutive output rows share source rows), then each output row is a vertical blend of
/// those. On clean data (and for the fixed cubic) the passes skip validity bookkeeping and the few
/// columns / rows whose footprint leaves the raster are sampled per pixel; with nodata (or `NaN`)
/// the passes carry the valid weight and renormalise like the per-pixel sampler.
pub fn widened_plane_separable(
    us: &[f32],
    vs: &[f32],
    src: &BandSource<'_>,
    mode: ResampleMode,
    scale_x: f32,
    scale_y: f32,
) -> Vec<f32> {
    let fixed_cubic = mode == ResampleMode::Cubic && !kernel_widens(mode, scale_x, scale_y);
    let cols = AxisTapTable::build(
        mode,
        us,
        scale_x,
        src.ifd_w(),
        src.origin().col,
        fixed_cubic,
    );
    let rows = AxisTapTable::build(
        mode,
        vs,
        scale_y,
        src.ifd_h(),
        src.origin().row,
        fixed_cubic,
    );
    widened_plane_separable_with_tables(us, vs, src, mode, scale_x, scale_y, &cols, &rows)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn widened_plane_separable_with_tables(
    us: &[f32],
    vs: &[f32],
    src: &BandSource<'_>,
    mode: ResampleMode,
    scale_x: f32,
    scale_y: f32,
    cols: &AxisTapTable,
    rows: &AxisTapTable,
) -> Vec<f32> {
    let mut out = vec![f32::NAN; us.len() * vs.len()];
    widened_plane_separable_into_with_tables(
        us,
        vs,
        src,
        SeparableTables {
            mode,
            scale_x,
            scale_y,
            cols,
            rows,
        },
        &mut out,
    );
    out
}

/// Zero-allocation twin of [`widened_plane_separable_with_tables`] writing into caller-provided
/// `out` (`out.len() == us.len() * vs.len()`).
#[derive(Debug, Clone, Copy)]
pub(super) struct SeparableTables<'a> {
    pub(super) mode: ResampleMode,
    pub(super) scale_x: f32,
    pub(super) scale_y: f32,
    pub(super) cols: &'a AxisTapTable,
    pub(super) rows: &'a AxisTapTable,
}

pub(super) fn widened_plane_separable_into_with_tables(
    us: &[f32],
    vs: &[f32],
    src: &BandSource<'_>,
    tbl: SeparableTables<'_>,
    out: &mut [f32],
) {
    let SeparableTables {
        mode,
        scale_x,
        scale_y,
        cols,
        rows,
    } = tbl;
    let (w, h) = (us.len(), vs.len());
    debug_assert_eq!(out.len(), w * h);
    let (Some((c_lo, c_hi)), Some((r_lo, r_hi))) = (cols.span(), rows.span()) else {
        out.fill(f32::NAN);
        return;
    };
    // The fixed cubic falls back to bilinear when any contributing tap is missing, however little it
    // weighs (#3279). So nodata also takes the clean pass: a missing tap makes the pixel NaN, and
    // NaN pixels and edge footprints are sampled again with the point sampler.
    let fixed_cubic = mode == ResampleMode::Cubic && !kernel_widens(mode, scale_x, scale_y);
    let clean = src.clean_interpolation() || fixed_cubic;
    let (gc0, gc1) = if clean {
        (c_lo.max(0), c_hi.min(src.ifd_w() - 1))
    } else {
        (c_lo, c_hi)
    };
    let known_complete = clean
        && gc0 <= gc1
        && src.is_clean_inbounds(gc0, gc1, r_lo.max(0), r_hi.min(src.ifd_h() - 1));
    let positive = matches!(mode, ResampleMode::Bilinear | ResampleMode::CubicSpline);
    let bilinear = cols.bilinear;
    let ring = rows.stride + 1;
    let mut fallback: Vec<usize> = Vec::new();
    WIDE_SCRATCH.with(|cell| {
        let mut guard = WideScratchGuard(cell.borrow_mut());
        let sc = &mut *guard.0;
        let seg_w = if gc0 <= gc1 {
            (gc1 - gc0 + 1) as usize
        } else {
            0
        };
        let pad = cols.stride;
        let all_cols_ok = sc.prepare(us, vs, src, tbl, seg_w, clean || positive);
        for buf in [&mut sc.hs, &mut sc.hw] {
            if buf.len() < ring * w {
                buf.resize(ring * w, 0.0);
            }
        }
        if sc.wrow.len() < w {
            sc.wrow.resize(w, 0.0);
        }
        if bilinear && !clean {
            if sc.hlo.len() < ring * w {
                sc.hlo.resize(ring * w, 0.0);
            }
            if sc.hhi.len() < ring * w {
                sc.hhi.resize(ring * w, 0.0);
            }
            if sc.range.len() < 2 * w {
                sc.range.resize(2 * w, 0.0);
            }
        }
        let WideScratch {
            seg,
            hs,
            hw,
            hlo,
            hhi,
            range,
            tags,
            wrow,
            col_ok,
            row_ok,
        } = sc;
        let seg = &mut seg[..seg_w + pad];
        let wrow = &mut wrow[..w];
        for py in 0..h {
            let row_out = &mut out[py * w..(py + 1) * w];
            let mut near_half = false;
            if row_ok[py] && seg_w > 0 {
                let (st, wy) = rows.taps(py);
                // Horizontal pass for the source rows this output row needs and the ring lacks.
                for j in 0..wy.len() {
                    let r = st + j as i32;
                    let slot = r.rem_euclid(ring as i32) as usize;
                    if tags[slot] == r {
                        continue;
                    }
                    tags[slot] = r;
                    let hs_row = &mut hs[slot * w..(slot + 1) * w];
                    if clean {
                        // Zero-copy slice into the decoded F32 block when the full padded span
                        // lies inside one block; falls back to `read_row_segment` at tile seams.
                        h_pass_clean_dispatch(
                            src,
                            r,
                            gc0,
                            seg_w,
                            pad,
                            seg,
                            cols,
                            col_ok,
                            all_cols_ok,
                            hs_row,
                        );
                    } else {
                        src.read_row_segment(r, gc0, &mut seg[..seg_w]);
                        let hw_row = &mut hw[slot * w..(slot + 1) * w];
                        if bilinear {
                            let lo = &mut hlo[slot * w..(slot + 1) * w];
                            let hi = &mut hhi[slot * w..(slot + 1) * w];
                            #[cfg(target_arch = "wasm32")]
                            tap_ranges_wide(seg, gc0, cols, col_ok, lo, hi);
                            #[cfg(not(target_arch = "wasm32"))]
                            match cols.stride {
                                4 => tap_ranges_nan::<4>(seg, gc0, cols, col_ok, lo, hi),
                                8 => tap_ranges_nan::<8>(seg, gc0, cols, col_ok, lo, hi),
                                12 => tap_ranges_nan::<12>(seg, gc0, cols, col_ok, lo, hi),
                                16 => tap_ranges_nan::<16>(seg, gc0, cols, col_ok, lo, hi),
                                _ => tap_ranges_wide(seg, gc0, cols, col_ok, lo, hi),
                            }
                        }
                        match cols.stride {
                            4 => h_pass_fixed_nan::<4>(seg, gc0, cols, col_ok, hs_row, hw_row),
                            8 => h_pass_fixed_nan::<8>(seg, gc0, cols, col_ok, hs_row, hw_row),
                            12 => h_pass_fixed_nan::<12>(seg, gc0, cols, col_ok, hs_row, hw_row),
                            16 => h_pass_fixed_nan::<16>(seg, gc0, cols, col_ok, hs_row, hw_row),
                            _ => {
                                for px in 0..w {
                                    if col_ok[px] {
                                        let (cst, wx) = cols.taps(px);
                                        let off = (cst - gc0) as usize;
                                        let (mut acc, mut wacc) = (0.0f32, 0.0f32);
                                        for (&a, &b) in seg[off..off + wx.len()].iter().zip(wx) {
                                            let ok = b != 0.0 && !a.is_nan();
                                            acc += if ok { a * b } else { 0.0 };
                                            wacc += if ok { b } else { 0.0 };
                                        }
                                        hs_row[px] = acc;
                                        hw_row[px] = wacc;
                                    }
                                }
                            }
                        }
                    }
                }
                // Vertical pass.
                if clean && bilinear {
                    v_pass_bilinear(hs, w, ring, st, wy, row_out);
                } else if clean {
                    v_pass_clean(hs, w, ring, st, wy, row_out);
                } else {
                    row_out.fill(0.0);
                    wrow.fill(0.0);
                    if bilinear {
                        let (lo, hi) = range[..2 * w].split_at_mut(w);
                        lo.fill(f32::INFINITY);
                        hi.fill(f32::NEG_INFINITY);
                    }
                    for (j, &wj) in wy.iter().enumerate() {
                        if wj == 0.0 {
                            continue;
                        }
                        let slot = (st + j as i32).rem_euclid(ring as i32) as usize;
                        for (o, &a) in row_out.iter_mut().zip(&hs[slot * w..(slot + 1) * w]) {
                            *o += a * wj;
                        }
                        for (o, &a) in wrow.iter_mut().zip(&hw[slot * w..(slot + 1) * w]) {
                            *o += a * wj;
                        }
                        if bilinear {
                            let (lo, hi) = range[..2 * w].split_at_mut(w);
                            let hlo = &hlo[slot * w..(slot + 1) * w];
                            let hhi = &hhi[slot * w..(slot + 1) * w];
                            widen_ranges(lo, hi, hlo, hhi);
                        }
                    }
                    if bilinear {
                        // The mean of the valid taps, exact where they are all equal.
                        let (lo, hi) = range[..2 * w].split_at(w);
                        near_half = finish_bilinear_row(row_out, wrow, lo, hi);
                    }
                }
            }
            if clean && row_ok[py] && all_cols_ok && seg_w > 0 {
                // Fast clean interior row: when all touched blocks are verified present & nodata-free,
                // no pixel can be NaN — skip scanning the entire row.
                if !known_complete && row_out.iter().any(|v| v.is_nan()) {
                    for px in 0..w {
                        if row_out[px].is_nan() {
                            row_out[px] =
                                sample_kernel_widened(src, us[px], vs[py], scale_x, scale_y, mode);
                        }
                    }
                }
            } else if clean || !bilinear || near_half || !row_ok[py] || !all_cols_ok || seg_w == 0 {
                for px in 0..w {
                    if !row_ok[py] || !col_ok[px] || seg_w == 0 {
                        row_out[px] =
                            sample_kernel_widened(src, us[px], vs[py], scale_x, scale_y, mode);
                    } else if clean {
                        if row_out[px].is_nan() {
                            row_out[px] =
                                sample_kernel_widened(src, us[px], vs[py], scale_x, scale_y, mode);
                        }
                    } else {
                        // Normalised weights: the valid weight is the share of the kernel on valid pixels.
                        let ws = wrow[px];
                        row_out[px] = if positive {
                            if near_half_share(ws) {
                                // Near the half-weight boundary delegate to the per-pixel sampler
                                // so pre-normalized separable weights never drift across SHARE_TOL.
                                sample_kernel_widened(src, us[px], vs[py], scale_x, scale_y, mode)
                            } else if ws >= 0.5 {
                                if bilinear {
                                    row_out[px]
                                } else {
                                    row_out[px] / ws
                                }
                            } else {
                                f32::NAN
                            }
                        } else if ws >= f32::MIN_SIGNED_SHARE {
                            row_out[px] / ws
                        } else {
                            fallback.push(py * w + px);
                            f32::NAN
                        };
                    }
                }
            }
        }
    });
    // Cubic / lanczos pixels with under half the kernel on valid data take the widened tent, as in
    // `sample_kernel_widened`: one tent pass over just the rows that need it (nodata-heavy images
    // have many such pixels, and sampling each one alone dominated the render).
    if !fallback.is_empty() {
        let mut sub_of_row = vec![u32::MAX; h];
        let mut sub_vs = Vec::new();
        for &i in &fallback {
            let py = i / w;
            if sub_of_row[py] == u32::MAX {
                sub_of_row[py] = sub_vs.len() as u32;
                sub_vs.push(vs[py]);
            }
        }
        let tent =
            widened_plane_separable(us, &sub_vs, src, ResampleMode::Bilinear, scale_x, scale_y);
        for &i in &fallback {
            out[i] = tent[sub_of_row[i / w] as usize * w + i % w];
        }
    }
}

/// Horizontal pass of one clean source row into `hs_row`. Reads the decoded F32 block without a
/// copy when the full padded span lies inside one block; falls back to `read_row_segment` at tile
/// seams.
///
/// [`widened_plane_separable_into_with_tables`] keeps its own copy: calling this there made
/// downsampling bands with nodata execute 2-4% more instructions.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn h_pass_clean_dispatch(
    src: &BandSource<'_>,
    r: i32,
    gc0: i32,
    seg_w: usize,
    pad: usize,
    seg: &mut [f32],
    cols: &AxisTapTable,
    col_ok: &[bool],
    all_cols_ok: bool,
    hs_row: &mut [f32],
) {
    let row_slice: &[f32] = if let Some(direct) = src.row_segment_f32_ref(r, gc0, seg_w + pad) {
        direct
    } else {
        src.read_row_segment(r, gc0, &mut seg[..seg_w]);
        seg
    };
    #[cfg(target_arch = "wasm32")]
    if cols.bilinear {
        h_pass_chunks4(row_slice, gc0, cols, col_ok, all_cols_ok, hs_row);
        return;
    }
    match cols.stride {
        #[cfg(not(target_arch = "wasm32"))]
        4 if cols.bilinear => h_pass_bilinear::<4>(row_slice, gc0, cols, col_ok, hs_row),
        #[cfg(not(target_arch = "wasm32"))]
        8 if cols.bilinear => h_pass_bilinear::<8>(row_slice, gc0, cols, col_ok, hs_row),
        #[cfg(not(target_arch = "wasm32"))]
        12 if cols.bilinear => h_pass_bilinear::<12>(row_slice, gc0, cols, col_ok, hs_row),
        #[cfg(not(target_arch = "wasm32"))]
        16 if cols.bilinear => h_pass_bilinear::<16>(row_slice, gc0, cols, col_ok, hs_row),
        4 => h_pass_fixed::<4>(row_slice, gc0, cols, col_ok, all_cols_ok, hs_row),
        8 => h_pass_fixed::<8>(row_slice, gc0, cols, col_ok, all_cols_ok, hs_row),
        12 => h_pass_fixed::<12>(row_slice, gc0, cols, col_ok, all_cols_ok, hs_row),
        16 => h_pass_fixed::<16>(row_slice, gc0, cols, col_ok, all_cols_ok, hs_row),
        _ => h_pass_chunks4(row_slice, gc0, cols, col_ok, all_cols_ok, hs_row),
    }
}

/// Fused 3-band clean separable convolution streaming one output row at a time into `emit_row`.
/// Keeps 3 compact ring buffers (`3 * ring * N` floats, ~54 KiB for 512px Lanczos3) in L1/L2
/// cache instead of materializing 3 full `N x N` planes (3 MiB), eliminating both memory traffic
/// and per-thread scratch RSS overhead.
pub(super) fn widened_rgb_separable_stream_clean<const N: usize, F>(
    u: &[f32; N],
    v: &[f32; N],
    srcs: &[BandSource<'_>; 3],
    tbl: SeparableTables<'_>,
    mut emit_row: F,
) where
    F: FnMut(usize, &[f32; N], &[f32; N], &[f32; N]),
{
    let SeparableTables {
        mode,
        scale_x,
        scale_y,
        cols,
        rows,
    } = tbl;
    let (Some((c_lo, c_hi)), Some((r_lo, r_hi))) = (cols.span(), rows.span()) else {
        let nans = [f32::NAN; N];
        for py in 0..N {
            emit_row(py, &nans, &nans, &nans);
        }
        return;
    };
    let (gc0, gc1) = (c_lo.max(0), c_hi.min(srcs[0].ifd_w() - 1));
    let seg_w = if gc0 <= gc1 {
        (gc1 - gc0 + 1) as usize
    } else {
        0
    };
    let (r0, r1) = (r_lo.max(0), r_hi.min(srcs[0].ifd_h() - 1));
    let known_complete = seg_w > 0
        && srcs[0].is_clean_inbounds(gc0, gc1, r0, r1)
        && srcs[1].is_clean_inbounds(gc0, gc1, r0, r1)
        && srcs[2].is_clean_inbounds(gc0, gc1, r0, r1);
    let ring = rows.stride + 1;
    let band_ring = ring * N;
    WIDE_SCRATCH.with(|cell| {
        let mut guard = WideScratchGuard(cell.borrow_mut());
        let sc = &mut *guard.0;
        let pad = cols.stride;
        let all_cols_ok = sc.prepare(u, v, &srcs[0], tbl, seg_w, true);
        // Pack all 3 bands' ring buffers contiguously in `sc.hs` (3 * ring * N floats).
        if sc.hs.len() < 3 * band_ring {
            sc.hs.resize(3 * band_ring, 0.0);
        }
        let WideScratch {
            seg,
            hs,
            tags,
            col_ok,
            row_ok,
            ..
        } = sc;
        let seg = &mut seg[..seg_w + pad];
        let mut row_r = [0.0f32; N];
        let mut row_g = [0.0f32; N];
        let mut row_b = [0.0f32; N];
        for py in 0..N {
            if row_ok[py] && seg_w > 0 {
                let (st, wy) = rows.taps(py);
                for j in 0..wy.len() {
                    let r = st + j as i32;
                    let slot = r.rem_euclid(ring as i32) as usize;
                    if tags[slot] == r {
                        continue;
                    }
                    tags[slot] = r;
                    for b in 0..3 {
                        let hs_off = b * band_ring + slot * N;
                        h_pass_clean_dispatch(
                            &srcs[b],
                            r,
                            gc0,
                            seg_w,
                            pad,
                            seg,
                            cols,
                            col_ok,
                            all_cols_ok,
                            &mut hs[hs_off..hs_off + N],
                        );
                    }
                }
                for (row, hs) in [&mut row_r, &mut row_g, &mut row_b]
                    .into_iter()
                    .zip(hs.chunks_exact(band_ring))
                {
                    if cols.bilinear {
                        v_pass_bilinear(hs, N, ring, st, wy, row);
                    } else {
                        v_pass_clean(hs, N, ring, st, wy, row);
                    }
                }
            }
            if !(row_ok[py] && all_cols_ok && seg_w > 0 && known_complete) {
                for px in 0..N {
                    if !row_ok[py] || !col_ok[px] || seg_w == 0 {
                        row_r[px] =
                            sample_kernel_widened(&srcs[0], u[px], v[py], scale_x, scale_y, mode);
                        row_g[px] =
                            sample_kernel_widened(&srcs[1], u[px], v[py], scale_x, scale_y, mode);
                        row_b[px] =
                            sample_kernel_widened(&srcs[2], u[px], v[py], scale_x, scale_y, mode);
                    } else {
                        if row_r[px].is_nan() {
                            row_r[px] = sample_kernel_widened(
                                &srcs[0], u[px], v[py], scale_x, scale_y, mode,
                            );
                        }
                        if row_g[px].is_nan() {
                            row_g[px] = sample_kernel_widened(
                                &srcs[1], u[px], v[py], scale_x, scale_y, mode,
                            );
                        }
                        if row_b[px].is_nan() {
                            row_b[px] = sample_kernel_widened(
                                &srcs[2], u[px], v[py], scale_x, scale_y, mode,
                            );
                        }
                    }
                }
            }
            emit_row(py, &row_r, &row_g, &row_b);
        }
    });
}

/// `(scale_x, scale_y)` of `plan` when `mode` is a convolution kernel that widens on it.
#[inline]
pub fn plan_widened_scale<const N: usize>(
    plan: &CoordPlan<N>,
    mode: ResampleMode,
) -> Option<(f32, f32)> {
    if mode.convolution_radius() == 0 {
        return None;
    }
    let (sx, sy) = coord_plan_scale(plan);
    kernel_widens(mode, sx, sy).then_some((sx, sy))
}

/// `(scale_x, scale_y)` when `plan` and `mode` should run through the 2-pass separable convolution
/// pipeline: either the kernel widens (`scale > 1.05`), OR it is a `Separable1D` plan with
/// `Lanczos`, `CubicSpline`, or `Cubic` (where 2-pass separable filtering at `scale <= 1.0` avoids
/// per-pixel 2D 4×4/6×6 loops and shares tap tables across bands).
#[inline]
pub(super) fn plan_separable_conv_scale<const N: usize>(
    plan: &CoordPlan<N>,
    mode: ResampleMode,
) -> Option<(f32, f32)> {
    if let Some(s) = plan_widened_scale(plan, mode) {
        return Some(s);
    }
    if matches!(plan, CoordPlan::Separable1D { .. })
        && matches!(
            mode,
            ResampleMode::Lanczos | ResampleMode::CubicSpline | ResampleMode::Cubic
        )
    {
        return Some(coord_plan_scale(plan));
    }
    None
}

#[cfg(test)]
mod widened_kernel_tests;
