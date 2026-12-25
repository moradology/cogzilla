//! O(1)/px SAR multiplicative speckle filters (Lee MMSE and Gamma-MAP) using shifted `f64`
//! summed-area tables (integral images).
//!
//! Operates strictly in linear power domain before any optional `fast_db_from_power` /
//! `SpectralExpr::SarRgb` decibel conversion so multiplicative speckle statistics remain valid.

use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_proj::CoordPlan;
pub use cogzilla_raster::SpeckleAlgorithm;
use cogzilla_raster::SpeckleWeightModel;

use crate::bandmath::{SpectralExpr, fast_db_from_power};
use crate::source::BandSource;

use super::dem::sample_halo_plane_into;
use super::expr::render_plane_single;
use super::{
    MAX_TLS_F32_ELEMS, OutputFormat, ResampleMode, RgbStyle, SCRATCH, SingleBandStyle,
    empty_tile_bytes, trim_tls_vec,
};

#[inline(always)]
fn eval_speckle_pixel(z: f64, s: f64, q: f64, n: u32, mu0: f64, alg: SpeckleAlgorithm) -> f64 {
    if !z.is_finite() {
        return f64::NAN;
    }
    if n < 2 {
        return if alg.to_db() {
            fast_db_from_power(z as f32) as f64
        } else {
            z
        };
    }
    let nf = n as f64;
    let mean_shift = s / nf;
    let mu = mu0 + mean_shift;
    let var = ((q - s * mean_shift) / nf).max(0.0);

    let filtered = if mu <= 0.0 || var == 0.0 {
        // Homogeneous calm-water / zero-backscatter / negative thermal-noise region:
        // preserve local mean when positive, leaving noise-floor subtraction valid without NaNs.
        if mu > 0.0 || z <= 0.0 { mu } else { z }
    } else {
        let looks = f64::from(alg.looks());
        let cu2 = 1.0 / looks;
        let ci2 = var / (mu * mu);
        match alg {
            SpeckleAlgorithm::Lee { .. } | SpeckleAlgorithm::RefinedLee { .. } => {
                let w = SpeckleWeightModel::Lee1980.weight(ci2, cu2);
                mu + w * (z - mu)
            }
            SpeckleAlgorithm::GammaMap { .. } => {
                // At the inclusive point-target boundary, rounding shifted
                // moments can move ci2 just below 2/L. Resolve ties in f32 units.
                let cmax2 = 2.0 * cu2 * (1.0 - 4.0 * f64::from(f32::EPSILON));
                if ci2 <= cu2 {
                    mu
                } else if ci2 >= cmax2 {
                    z
                } else if z <= 0.0 {
                    mu
                } else {
                    let alpha = (1.0 + cu2) / (ci2 - cu2);
                    let b = alpha - looks - 1.0;
                    let disc = (b * b * mu * mu + 4.0 * alpha * looks * mu * z).max(0.0);
                    (b * mu + disc.sqrt()) / (2.0 * alpha)
                }
            }
        }
    };

    if alg.to_db() {
        fast_db_from_power(filtered as f32) as f64
    } else {
        filtered
    }
}

/// Reusable prefix tables of value sum, squared sum and valid count.
#[derive(Debug, Default)]
pub(super) struct MomentTables {
    sum: Vec<f64>,
    sq: Vec<f64>,
    cnt: Vec<u32>,
}

impl MomentTables {
    /// Tables of `len` entries whose first row of `stride` entries is zero. Inlined so the three
    /// slices are seen to share one length and one bounds check.
    #[inline(always)]
    fn prepare(&mut self, len: usize, stride: usize) -> MomentsMut<'_> {
        #[inline(always)]
        fn grow<T: Copy + Default>(v: &mut Vec<T>, len: usize, stride: usize) -> &mut [T] {
            if v.len() < len {
                v.resize(len, T::default());
            }
            v[..stride].fill(T::default());
            &mut v[..len]
        }
        MomentsMut {
            sum: grow(&mut self.sum, len, stride),
            sq: grow(&mut self.sq, len, stride),
            cnt: grow(&mut self.cnt, len, stride),
            stride,
        }
    }

    /// Release oversized storage so no table keeps more than 1 MiB per thread.
    pub(super) fn trim_oversized(&mut self) {
        trim_tls_vec(&mut self.sum, MAX_TLS_F32_ELEMS / 2);
        trim_tls_vec(&mut self.sq, MAX_TLS_F32_ELEMS / 2);
        trim_tls_vec(&mut self.cnt, MAX_TLS_F32_ELEMS);
    }
}

struct MomentsMut<'a> {
    sum: &'a mut [f64],
    sq: &'a mut [f64],
    cnt: &'a mut [u32],
    stride: usize,
}

impl<'a> MomentsMut<'a> {
    #[inline(always)]
    fn zero(&mut self, at: usize) {
        self.sum[at] = 0.0;
        self.sq[at] = 0.0;
        self.cnt[at] = 0;
    }

    /// Entry `at` is entry `from` plus the running row moments.
    #[inline(always)]
    fn extend(&mut self, at: usize, from: usize, (s, q, n): (f64, f64, u32)) {
        self.sum[at] = self.sum[from] + s;
        self.sq[at] = self.sq[from] + q;
        self.cnt[at] = self.cnt[from] + n;
    }

    fn finish(self) -> Moments<'a> {
        Moments {
            sum: self.sum,
            sq: self.sq,
            cnt: self.cnt,
            stride: self.stride,
        }
    }
}

/// Finished prefix tables: summed-area sums, or sums along one diagonal direction.
#[derive(Debug, Clone, Copy)]
struct Moments<'a> {
    sum: &'a [f64],
    sq: &'a [f64],
    cnt: &'a [u32],
    stride: usize,
}

#[inline(always)]
fn rect_stats(sat: Moments<'_>, x0: usize, y0: usize, x1: usize, y1: usize) -> (f64, f64, u32) {
    let Moments {
        sum,
        sq,
        cnt,
        stride,
    } = sat;
    if x0 > x1 || y0 > y1 {
        return (0.0, 0.0, 0);
    }
    let r0 = y0 * stride;
    let r1 = (y1 + 1) * stride;
    let c0 = x0;
    let c1 = x1 + 1;
    let n = cnt[r1 + c1] + cnt[r0 + c0] - cnt[r1 + c0] - cnt[r0 + c1];
    let s = sum[r1 + c1] + sum[r0 + c0] - sum[r1 + c0] - sum[r0 + c1];
    let q = sq[r1 + c1] + sq[r0 + c0] - sq[r1 + c0] - sq[r0 + c1];
    (s, q, n)
}

#[derive(Debug, Clone, Copy)]
struct PixelRect {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}

/// The pixels of `rect` on one side of a line: those with `a * x + b * y <= c`.
#[derive(Debug, Clone, Copy)]
struct Region {
    rect: PixelRect,
    line: [isize; 3],
}

impl From<PixelRect> for Region {
    #[inline(always)]
    fn from(rect: PixelRect) -> Self {
        Self { rect, line: [0; 3] }
    }
}

/// A filter input of either width, so the cold window passes compile once.
#[derive(Debug, Clone, Copy)]
enum Samples<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl Samples<'_> {
    #[inline(always)]
    fn get(self, i: usize) -> f64 {
        match self {
            Self::F32(v) => f64::from(v[i]),
            Self::F64(v) => v[i],
        }
    }
}

trait Sample: Copy + Into<f64> {
    fn samples(plane: &[Self]) -> Samples<'_>;
}

impl Sample for f32 {
    fn samples(plane: &[Self]) -> Samples<'_> {
        Samples::F32(plane)
    }
}

impl Sample for f64 {
    fn samples(plane: &[Self]) -> Samples<'_> {
        Samples::F64(plane)
    }
}

/// The filter input, and the moments `sat` of its samples less `mu0`.
struct SpecklePlane<'a> {
    padded: Samples<'a>,
    pad_w: usize,
    mu0: f64,
    alg: SpeckleAlgorithm,
    sat: Moments<'a>,
}

impl SpecklePlane<'_> {
    #[inline(always)]
    fn sample(&self, x: usize, y: usize) -> f64 {
        self.padded.get(y * self.pad_w + x)
    }

    /// Filter `z` with the moments `(s, q, n)` of `region`. `sq_prefix` bounds the squared terms
    /// of the prefix sums they were differenced from.
    ///
    /// Rounding in those sums depends on pixels outside the window. Where it could decide the
    /// result, the moments are summed again over the window alone: a variance small next to the
    /// prefix, or a mean that cancels against `mu0`, whose sign selects the filter branch.
    #[inline]
    fn eval(&self, z: f64, moments: (f64, f64, u32), sq_prefix: f64, region: Region) -> f64 {
        let (s, q, n) = moments;
        let mean_shift = s / f64::from(n);
        let mu = self.mu0 + mean_shift;
        if n > 1 && z.is_finite() && sq_prefix > 0.0 {
            let cancels = mu * mu <= 1e-16 * sq_prefix;
            let var_num = q - s * mean_shift;
            let gamma_boundary =
                if matches!(self.alg, SpeckleAlgorithm::GammaMap { .. }) && mu > 0.0 {
                    let denom = f64::from(n) * mu * mu;
                    let cu2 = 1.0 / f64::from(self.alg.looks());
                    let cmax2 = 2.0 * cu2 * (1.0 - 4.0 * f64::from(f32::EPSILON));
                    let tol = 1e-10 * (sq_prefix + denom);
                    (var_num - cmax2 * denom).abs() <= tol || (var_num - cu2 * denom).abs() <= tol
                } else {
                    false
                };
            if cancels || var_num <= 1e-8 * sq_prefix || gamma_boundary {
                return self.eval_window(z, n, region, cancels);
            }
        }
        eval_speckle_pixel(z, s, q, n, self.mu0, self.alg)
    }

    #[cold]
    #[inline(never)]
    fn eval_window(&self, z: f64, n: u32, region: Region, mean_cancels: bool) -> f64 {
        // Where the mean may be zero it comes from the plain sum, so that opposite samples cancel
        // exactly. Elsewhere deviations from `z` are smaller.
        let mut anchor = if mean_cancels { 0.0 } else { z };
        let (mut s, mut q) = self.window_moments(region, anchor);
        let mean = s / f64::from(n);
        if mean_cancels && mean != 0.0 && q - s * mean <= 1e-8 * q {
            // Only near zero next to the prefix, so square deviations from the mean instead.
            anchor = mean;
            (s, q) = self.window_moments(region, anchor);
        }
        eval_speckle_pixel(z, s, q, n, anchor, self.alg)
    }

    /// Sum and squared sum of the finite samples of `region`, less `anchor`.
    /// Uses Neumaier compensated summation for `s` to reduce cancellation error on mixed-sign
    /// windows.
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn window_moments(&self, region: Region, anchor: f64) -> (f64, f64) {
        let PixelRect { x0, y0, x1, y1 } = region.rect;
        let [a, b, c] = region.line;
        let (mut s, mut comp, mut q) = (0.0f64, 0.0f64, 0.0f64);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let v = self.sample(x, y);
                if v.is_finite() && a * x as isize + b * y as isize <= c {
                    let delta = v - anchor;
                    let t = s + delta;
                    comp += if s.abs() >= delta.abs() {
                        (s - t) + delta
                    } else {
                        (delta - t) + s
                    };
                    s = t;
                    q += delta * delta;
                }
            }
        }
        (s + comp, q)
    }

    /// Mean of the finite samples of `rect`.
    fn mean(&self, rect: PixelRect) -> Option<f64> {
        let (mut sum, mut n) = (0.0f64, 0u32);
        for y in rect.y0..=rect.y1 {
            for x in rect.x0..=rect.x1 {
                let v = self.sample(x, y);
                if v.is_finite() {
                    sum += v;
                    n += 1;
                }
            }
        }
        (n > 0).then(|| sum / f64::from(n))
    }

    /// Edge selection from the samples of the window `full` alone. Empty sub-windows take its mean.
    #[cold]
    #[inline(never)]
    fn window_edge(&self, full: PixelRect, blocks: &SubBlocks) -> Option<(usize, bool)> {
        let first = self.sample(full.x0, full.y0);
        let flat =
            (full.y0..=full.y1).all(|y| (full.x0..=full.x1).all(|x| self.sample(x, y) == first));
        if flat {
            return None;
        }
        let means = blocks.map(|b| self.mean(b).or_else(|| self.mean(full)).unwrap_or_default());
        select_edge(&means, 0.0).0
    }
}

/// Means of the 3x3 grid of sub-windows used to select an edge direction.
type SubMeans = [[f64; 3]; 3];

/// Columns and rows, inclusive, of that grid.
#[derive(Debug, Clone, Copy)]
struct SubBlocks {
    x: [(usize, usize); 3],
    y: [(usize, usize); 3],
}

impl SubBlocks {
    #[inline(always)]
    fn map(self, f: impl Fn(PixelRect) -> f64) -> SubMeans {
        self.y
            .map(|(y0, y1)| self.x.map(|(x0, x1)| f(PixelRect { x0, y0, x1, y1 })))
    }
}

/// Edge direction and side of the center pixel for sub-window means less `mu0`, `None` without
/// directional contrast, and the smallest difference that decided it.
///
/// Directions: 0: W vs E (vertical edge), 1: SW vs NE (45°), 2: N vs S (horizontal edge),
/// 3: NW vs SE (135°). The side is `true` for the first half-window of each pair.
#[inline(always)]
fn select_edge(m: &SubMeans, mu0: f64) -> (Option<(usize, bool)>, f64) {
    let mean3 = |a: f64, b: f64, c: f64| (a + b + c) / 3.0;
    let g = [
        mean3(m[0][2], m[1][2], m[2][2]) - mean3(m[0][0], m[1][0], m[2][0]),
        mean3(m[0][1], m[0][2], m[1][2]) - mean3(m[1][0], m[2][0], m[2][1]),
        mean3(m[2][0], m[2][1], m[2][2]) - mean3(m[0][0], m[0][1], m[0][2]),
        mean3(m[1][2], m[2][1], m[2][2]) - mean3(m[0][0], m[0][1], m[1][0]),
    ]
    .map(f64::abs);
    let mut dir = 0;
    let mut second = f64::NEG_INFINITY;
    for i in 1..4 {
        if g[i] > g[dir] {
            second = g[dir];
            dir = i;
        } else {
            second = second.max(g[i]);
        }
    }

    // With no directional contrast, selecting an arbitrary half-window
    // biases the local moments (e.g. an isolated point on a flat background).
    let scale = m
        .iter()
        .flatten()
        .fold(1.0_f64, |acc, &v| acc.max((v + mu0).abs()));
    let contrast = g[dir] - 1e-12 * scale;
    if contrast <= 0.0 {
        return (None, -contrast);
    }
    let (first, last) = [
        (m[1][0], m[1][2]),
        (m[2][0], m[0][2]),
        (m[0][1], m[2][1]),
        (m[0][0], m[2][2]),
    ][dir];
    let center = m[1][1];
    let nearer = (center - last).abs() - (center - first).abs();
    let margin = contrast.min(g[dir] - second).min(nearer.abs());
    (Some((dir, nearer >= 0.0)), margin)
}

#[derive(Debug, Clone, Copy)]
struct RefinedLeeCtx<'a> {
    h: usize,
    max_sx: usize,
    max_sy: usize,
    diag_sw: Moments<'a>,
    diag_nw: Moments<'a>,
}

#[inline(always)]
fn add_moments(acc: &mut (f64, f64, u32), (s, q, n): (f64, f64, u32)) {
    acc.0 += s;
    acc.1 += q;
    acc.2 += n;
}

/// Add rows `y_a..y_b` from column `x0` to the diagonal whose table entries for those two rows
/// are `idx_top` and `idx_bot`.
#[inline(always)]
fn add_diagonal_rows(
    acc: &mut (f64, f64, u32),
    sat: Moments<'_>,
    diag: Moments<'_>,
    (idx_top, idx_bot): (usize, usize),
    x0: usize,
    (y_a, y_b): (isize, isize),
) {
    acc.0 += diag.sum[idx_bot] - diag.sum[idx_top];
    acc.1 += diag.sq[idx_bot] - diag.sq[idx_top];
    acc.2 += diag.cnt[idx_bot] - diag.cnt[idx_top];
    if x0 > 0 {
        let (ls, lq, ln) = rect_stats(sat, 0, y_a as usize, x0 - 1, (y_b - 1) as usize);
        acc.0 -= ls;
        acc.1 -= lq;
        acc.2 -= ln;
    }
}

#[inline(always)]
fn sw_tri_stats(
    sat: Moments<'_>,
    diag_sw: Moments<'_>,
    rect: PixelRect,
    c: isize,
) -> (f64, f64, u32) {
    let PixelRect { x0, y0, x1, y1 } = rect;
    let (y0i, y1i) = (y0 as isize, y1 as isize);
    let y_a = (x0 as isize - c).clamp(y0i, y1i + 1);
    let y_b = (x1 as isize - c + 1).clamp(y_a, y1i + 1);

    let mut acc = (0.0f64, 0.0f64, 0u32);
    if y_a < y_b {
        let at = |y: isize| (y as usize) * sat.stride + ((y + c) as usize);
        add_diagonal_rows(&mut acc, sat, diag_sw, (at(y_a), at(y_b)), x0, (y_a, y_b));
    }
    if y_b <= y1i {
        add_moments(&mut acc, rect_stats(sat, x0, y_b as usize, x1, y1));
    }
    acc
}

#[inline(always)]
fn nw_tri_stats(
    sat: Moments<'_>,
    diag_nw: Moments<'_>,
    rect: PixelRect,
    c2: isize,
) -> (f64, f64, u32) {
    let PixelRect { x0, y0, x1, y1 } = rect;
    let (y0i, y1i) = (y0 as isize, y1 as isize);
    let y_a = (c2 - x1 as isize + 1).clamp(y0i, y1i + 1);
    let y_b = (c2 - x0 as isize + 1).clamp(y_a, y1i + 1);

    let mut acc = (0.0f64, 0.0f64, 0u32);
    if y0i < y_a {
        add_moments(&mut acc, rect_stats(sat, x0, y0, x1, (y_a - 1) as usize));
    }
    if y_a < y_b {
        let at = |y: isize| (y as usize) * sat.stride + ((c2 - y + 2) as usize);
        add_diagonal_rows(&mut acc, sat, diag_nw, (at(y_a), at(y_b)), x0, (y_a, y_b));
    }
    acc
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn eval_refined_lee_pixel(
    z: f64,
    sx: usize,
    sy: usize,
    plane: &SpecklePlane<'_>,
    ctx: &RefinedLeeCtx<'_>,
) -> f64 {
    let RefinedLeeCtx {
        h,
        max_sx,
        max_sy,
        diag_sw,
        diag_nw,
    } = *ctx;
    let sat = plane.sat;
    if !z.is_finite() {
        return f64::NAN;
    }
    let x0 = sx.saturating_sub(h);
    let x1 = (sx + h).min(max_sx);
    let y0 = sy.saturating_sub(h);
    let y1 = (sy + h).min(max_sy);

    // 9 sub-window means inside the W x W window for 8-directional edge template selection.
    // For W >= 5 (h >= 2): 3x3 sub-windows (sub_k = 1) at offset sub_s = max(1, (h + 1) / 2).
    // For W == 3 (h == 1): 1x1 sub-windows (sub_k = 0) at offset sub_s = 1.
    let (sub_s, sub_k): (isize, isize) = if h >= 2 {
        (isize::try_from(h.div_ceil(2)).unwrap_or(1), 1)
    } else {
        (1, 0)
    };
    let sxi = sx as isize;
    let syi = sy as isize;
    let max_xi = max_sx as isize;
    let max_yi = max_sy as isize;

    let rect = PixelRect { x0, y0, x1, y1 };
    // Diagonal sums reach right of the window, so bound them by whole rows.
    let prefix_end = (y1 + 2) * sat.stride - 1;
    let sq_prefix = sat.sq[prefix_end];
    let (full_s, full_q, full_n) = rect_stats(sat, x0, y0, x1, y1);
    let spans = |c: isize, max: isize| {
        [-sub_s, 0, sub_s].map(|d| {
            let c = c + d;
            let clamp = |v: isize| v.clamp(0, max) as usize;
            (clamp(c - sub_k), clamp(c + sub_k))
        })
    };
    let blocks = SubBlocks {
        x: spans(sxi, max_xi),
        y: spans(syi, max_yi),
    };
    let edge = if sub_k == 0 {
        // Each sub-window is one sample.
        let means = blocks.map(|b| plane.sample(b.x0, b.y0));
        if means.as_flattened().iter().all(|v| v.is_finite()) {
            select_edge(&means, 0.0).0
        } else {
            plane.window_edge(rect, &blocks)
        }
    } else {
        let means = blocks.map(|b| {
            let (bs, _, bn) = rect_stats(sat, b.x0, b.y0, b.x1, b.y1);
            if bn > 0 {
                bs / f64::from(bn)
            } else {
                full_s / f64::from(full_n)
            }
        });
        let (edge, margin) = select_edge(&means, plane.mu0);
        // Rounding in the prefix sums depends on pixels outside the window, so it must not decide
        // the edge. A prefix of `k` samples is at most `sqrt(k * sq_prefix)`, and each of its
        // additions along one row and one column rounds by an epsilon of that.
        let samples = f64::from(sat.cnt[prefix_end]);
        let steps = (sat.stride + y1 + 2) as f64;
        if margin <= 4.0 * f64::EPSILON * steps * (samples * sq_prefix).sqrt() {
            plane.window_edge(rect, &blocks)
        } else {
            edge
        }
    };
    let Some((dir, first_side)) = edge else {
        return plane.eval(z, (full_s, full_q, full_n), sq_prefix, rect.into());
    };

    let sub_rect = |r: PixelRect| (rect_stats(sat, r.x0, r.y0, r.x1, r.y1), Region::from(r));
    let (half, region) = match dir {
        0 => {
            if first_side {
                sub_rect(PixelRect { x1: sx, ..rect })
            } else {
                sub_rect(PixelRect { x0: sx, ..rect })
            }
        }
        1 => {
            let c = sxi - syi;
            if first_side {
                let line = [1, -1, c];
                (sw_tri_stats(sat, diag_sw, rect, c), Region { rect, line })
            } else {
                let (sws, swq, swn) = sw_tri_stats(sat, diag_sw, rect, c - 1);
                let line = [-1, 1, -c];
                let ne = (full_s - sws, full_q - swq, full_n - swn);
                (ne, Region { rect, line })
            }
        }
        2 => {
            if first_side {
                sub_rect(PixelRect { y1: sy, ..rect })
            } else {
                sub_rect(PixelRect { y0: sy, ..rect })
            }
        }
        _ => {
            let c2 = sxi + syi;
            if first_side {
                let line = [1, 1, c2];
                (nw_tri_stats(sat, diag_nw, rect, c2), Region { rect, line })
            } else {
                let (nws, nwq, nwn) = nw_tri_stats(sat, diag_nw, rect, c2 - 1);
                let line = [-1, -1, -c2];
                let se = (full_s - nws, full_q - nwq, full_n - nwn);
                (se, Region { rect, line })
            }
        }
    };

    if half.2 >= 2 {
        plane.eval(z, half, sq_prefix, region)
    } else {
        plane.eval(z, (full_s, full_q, full_n), sq_prefix, rect.into())
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_sat_into(
    padded: Samples<'_>,
    pad_w: usize,
    pad_h: usize,
    offset_x: usize,
    offset_y: usize,
    out_w: usize,
    out_h: usize,
    alg: SpeckleAlgorithm,
    write_out: &mut dyn FnMut(usize, f64),
) {
    if out_w == 0 || out_h == 0 || pad_w == 0 || pad_h == 0 {
        return;
    }
    let h = alg.halo_pixels();
    let stride = pad_w + 1;
    let sat_len = (pad_h + 1) * stride;
    let is_refined = matches!(alg, SpeckleAlgorithm::RefinedLee { .. });

    SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let sc = &mut *guard;
        let mut sum0 = 0.0f64;
        let mut cnt0 = 0usize;
        for idx in 0..pad_w * pad_h {
            let v = padded.get(idx);
            if v.is_finite() {
                sum0 += v;
                cnt0 += 1;
            }
        }
        let mu0 = if cnt0 > 0 { sum0 / (cnt0 as f64) } else { 0.0 };

        let mut sat = sc.sat.prepare(sat_len, stride);
        let (diag_len, diag_stride) = if is_refined {
            (sat_len, stride)
        } else {
            (0, 0)
        };
        let mut sw = sc.diag_sw.prepare(diag_len, diag_stride);
        let mut nw = sc.diag_nw.prepare(diag_len, diag_stride);

        for sy in 0..pad_h {
            let mut row = (0.0f64, 0.0f64, 0u32);
            let src_row = sy * pad_w;
            let prev_row = sy * stride;
            let cur_row = (sy + 1) * stride;
            sat.zero(cur_row);
            if is_refined {
                sw.zero(cur_row);
                nw.zero(cur_row);
            }
            for sx in 0..pad_w {
                let v = padded.get(src_row + sx);
                if v.is_finite() {
                    let d = v - mu0;
                    add_moments(&mut row, (d, d * d, 1));
                }
                let col = sx + 1;
                sat.extend(cur_row + col, prev_row + col, row);
                if is_refined {
                    sw.extend(cur_row + col, prev_row + col - 1, row);
                    nw.extend(cur_row + col, prev_row + (col + 1).min(pad_w), row);
                }
            }
        }
        let plane = SpecklePlane {
            padded,
            pad_w,
            mu0,
            alg,
            sat: sat.finish(),
        };

        let max_sx = pad_w - 1;
        let max_sy = pad_h - 1;
        if is_refined {
            let lee_ctx = RefinedLeeCtx {
                h,
                max_sx,
                max_sy,
                diag_sw: sw.finish(),
                diag_nw: nw.finish(),
            };
            for py in 0..out_h {
                let sy = (offset_y + py).min(max_sy);
                let out_row = py * out_w;
                for px in 0..out_w {
                    let sx = (offset_x + px).min(max_sx);
                    let z = plane.sample(sx, sy);
                    let val = eval_refined_lee_pixel(z, sx, sy, &plane, &lee_ctx);
                    write_out(out_row + px, val);
                }
            }
        } else {
            for py in 0..out_h {
                let sy = (offset_y + py).min(max_sy);
                let y0 = sy.saturating_sub(h);
                let y1 = (sy + h).min(max_sy);
                let out_row = py * out_w;
                for px in 0..out_w {
                    let sx = (offset_x + px).min(max_sx);
                    let x0 = sx.saturating_sub(h);
                    let x1 = (sx + h).min(max_sx);
                    let rect = PixelRect { x0, y0, x1, y1 };
                    let moments = rect_stats(plane.sat, x0, y0, x1, y1);
                    let z = plane.sample(sx, sy);
                    let sq_prefix = plane.sat.sq[(y1 + 1) * stride + x1 + 1];
                    write_out(out_row + px, plane.eval(z, moments, sq_prefix, rect.into()));
                }
            }
        }
    });
}

/// Apply O(1)/px speckle filtering from a halo-padded `(out_w + 2*h) x (out_h + 2*h)` plane
/// into an `out_w x out_h` output buffer.
///
/// If `padded` or `out` is smaller than required (or dimensions overflow), fills the valid
/// prefix of `out` with `f32::NAN` and returns without panicking.
pub fn speckle_filter_plane_into(
    padded: &[f32],
    out_w: usize,
    out_h: usize,
    alg: SpeckleAlgorithm,
    out: &mut [f32],
) {
    let Some(nout) = out_w.checked_mul(out_h) else {
        out.fill(f32::NAN);
        return;
    };
    if nout == 0 {
        return;
    }
    let h = alg.halo_pixels();
    let Some((pw, ph, npad)) = super::checked_halo_dims(out_w, out_h, h) else {
        let n = out.len().min(nout);
        out[..n].fill(f32::NAN);
        return;
    };
    if padded.len() < npad || out.len() < nout {
        let n = out.len().min(nout);
        out[..n].fill(f32::NAN);
        return;
    }
    filter_sat_into(
        Samples::F32(padded),
        pw,
        ph,
        h,
        h,
        out_w,
        out_h,
        alg,
        &mut |idx, v| out[idx] = v as f32,
    );
}

/// Apply O(1)/px speckle filtering over a halo-padded `(out_w + 2*h) x (out_h + 2*h)` plane.
pub fn speckle_filter_plane(
    padded: &[f32],
    out_w: usize,
    out_h: usize,
    alg: SpeckleAlgorithm,
) -> Vec<f32> {
    let Some(nout) = out_w.checked_mul(out_h) else {
        return Vec::new();
    };
    if nout == 0 {
        return Vec::new();
    }
    let mut out = vec![f32::NAN; nout];
    speckle_filter_plane_into(padded, out_w, out_h, alg, &mut out);
    out
}

/// Apply O(1)/px speckle filtering directly on an unpadded `w x h` plane (clamping window
/// rectangles along raster borders).
pub fn speckle_filter_unpadded(
    plane: &[f32],
    w: usize,
    h: usize,
    alg: SpeckleAlgorithm,
) -> Vec<f32> {
    filter_cropped(plane, w, h, 0, alg, f32::NAN, |v| v as f32)
}

/// Apply O(1)/px speckle filtering on a `pad_w x pad_h` `f64` plane, cropping `buffer` pixels
/// off every side (for `pgstac` zonal / mosaic analytics).
pub fn speckle_filter_plane_f64_cropped(
    padded: &[f64],
    pad_w: usize,
    pad_h: usize,
    buffer: usize,
    alg: SpeckleAlgorithm,
) -> Vec<f64> {
    filter_cropped(padded, pad_w, pad_h, buffer, alg, f64::NAN, |v| v)
}

#[allow(clippy::too_many_arguments)]
fn filter_cropped<T: Sample>(
    padded: &[T],
    pad_w: usize,
    pad_h: usize,
    buffer: usize,
    alg: SpeckleAlgorithm,
    nan: T,
    from_f64: impl Fn(f64) -> T,
) -> Vec<T> {
    let b2 = buffer.saturating_mul(2);
    let out_w = pad_w.saturating_sub(b2);
    let out_h = pad_h.saturating_sub(b2);
    let Some(nout) = out_w.checked_mul(out_h) else {
        return Vec::new();
    };
    let mut out = vec![nan; nout];
    if pad_w
        .checked_mul(pad_h)
        .is_some_and(|npad| padded.len() >= npad)
    {
        filter_sat_into(
            T::samples(padded),
            pad_w,
            pad_h,
            buffer,
            buffer,
            out_w,
            out_h,
            alg,
            &mut |idx, v| out[idx] = from_f64(v),
        );
    }
    out
}

fn encode_rgb_planes<const N: usize>(
    r_plane: &[f32],
    g_plane: &[f32],
    b_plane: &[f32],
    style: &RgbStyle,
) -> Bytes {
    let ramps = style.ramps();
    super::rgb::encode_packed_rgb_rows::<N, true>(style.format, |py, row_rgba| {
        let off0 = py * N;
        for px in 0..N {
            let r = r_plane[off0 + px];
            let g = g_plane[off0 + px];
            let b = b_plane[off0 + px];
            let off = px * 4;
            if !r.is_finite() && !g.is_finite() && !b.is_finite() {
                row_rgba[off..off + 4].fill(0);
            } else {
                row_rgba[off] = ramps[0].apply_finite_u8(r).unwrap_or(0);
                row_rgba[off + 1] = ramps[1].apply_finite_u8(g).unwrap_or(0);
                row_rgba[off + 2] = ramps[2].apply_finite_u8(b).unwrap_or(0);
                row_rgba[off + 3] = 255;
            }
        }
    })
}

fn filter_tile_band<const N: usize>(
    plan: &CoordPlan<N>,
    src: &BandSource<'_>,
    resample: ResampleMode,
    alg: SpeckleAlgorithm,
) -> Vec<f32> {
    let halo = alg.halo_pixels();
    let pad = N + 2 * halo;
    let padded = SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let sc = &mut *guard;
        if sc.dem_elev.len() < pad * pad {
            sc.dem_elev.resize(pad * pad, 0.0);
        }
        sample_halo_plane_into::<N>(plan, src, resample, halo, &mut sc.dem_elev[..pad * pad]);
        sc.dem_elev[..pad * pad].to_vec()
    });
    speckle_filter_plane(&padded, N, N, alg)
}

/// Post-process a filtered speckle plane with an optional [`SpectralExpr`] in-place (1-band) or
/// across `srcs` (2/3-band). Note speckle filtering itself always runs in linear power space
/// (ignoring `alg.to_db()` when composing with `SarRgb` / `Db` so dB is applied once at the end).
pub fn apply_speckle_post_planes(
    planes: &[Vec<f32>],
    post: SpectralExpr,
    already_db: bool,
) -> Vec<Vec<f32>> {
    let npix = planes.first().map_or(0, Vec::len);
    match (post, planes.len()) {
        (SpectralExpr::Db, n) if n >= 1 => {
            if already_db {
                return vec![planes[0].clone()];
            }
            vec![planes[0].iter().map(|&v| fast_db_from_power(v)).collect()]
        }
        (SpectralExpr::SarRgb, n) if n >= 2 => {
            let mut r = Vec::with_capacity(npix);
            let mut g = Vec::with_capacity(npix);
            let mut b = Vec::with_capacity(npix);
            for (&vv, &vh) in planes[0].iter().zip(&planes[1]) {
                let vv_db = if already_db {
                    vv
                } else {
                    fast_db_from_power(vv)
                };
                let vh_db = if already_db {
                    vh
                } else {
                    fast_db_from_power(vh)
                };
                // False color needs both polarizations.
                let rgb = if vv_db.is_finite() && vh_db.is_finite() {
                    [vv_db, vh_db, vv_db - vh_db]
                } else {
                    [f32::NAN; 3]
                };
                r.push(rgb[0]);
                g.push(rgb[1]);
                b.push(rgb[2]);
            }
            vec![r, g, b]
        }
        (expr, n) if n >= 1 && expr != SpectralExpr::SarRgb => {
            let mut sample = [0.0f32; 4];
            let k = expr.required_bands().min(n).min(sample.len());
            let len = planes[..k].iter().map(Vec::len).min().unwrap_or(0);
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                for (slot, plane) in sample.iter_mut().zip(&planes[..k]) {
                    *slot = plane[i];
                }
                let s = &sample[..k];
                out.push(if s.iter().any(|v| v.is_nan()) {
                    f32::NAN
                } else {
                    expr.eval_slice(s)
                });
            }
            vec![out]
        }
        _ => planes.to_vec(),
    }
}

/// Render a tile of 1..N bands with SAR speckle filtering and optional post-filter spectral
/// transform (`db`, `sar_rgb`, `ndvi`, ...).
pub fn render_speckle_tile<const N: usize>(
    plan: &CoordPlan<N>,
    srcs: &[&BandSource<'_>],
    alg: SpeckleAlgorithm,
    post: Option<SpectralExpr>,
    single_style: &SingleBandStyle,
    rgb_style: Option<&RgbStyle>,
) -> Result<Bytes, String> {
    debug_assert!(srcs.iter().all(|src| src.origin() == plan.origin()));
    if srcs.is_empty() || srcs.iter().all(|s| s.all_nodata()) {
        let out_bands =
            if matches!(post, Some(SpectralExpr::SarRgb)) || (post.is_none() && srcs.len() >= 3) {
                3
            } else {
                1
            };
        return Ok(empty_tile_bytes(N as u32, single_style.format, out_bands));
    }

    // Never apply dB before SarRgb / Db / multi-band ratio compositing.
    let filter_alg = if post.is_some() && alg.to_db() {
        alg.with_to_db(false)
    } else {
        alg
    };

    let filtered: Vec<Vec<f32>> = srcs
        .iter()
        .map(|src| filter_tile_band::<N>(plan, src, single_style.resample, filter_alg))
        .collect();

    let outputs = match post {
        Some(expr) => apply_speckle_post_planes(&filtered, expr, false),
        None => filtered,
    };

    if outputs.len() == 1 {
        return Ok(render_plane_single::<N>(&outputs[0], single_style));
    }

    let fmt = rgb_style.map_or(single_style.format, |s| s.format);
    let is_raw = matches!(
        fmt,
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
    );
    if outputs.len() == 2 && !is_raw {
        return Err(format!(
            "unsupported band count {} for visual speckle image output (expected 1 or 3; use expression=sar_rgb, .tif, or .npy)",
            outputs.len()
        ));
    }
    if outputs.len() >= 3 && !is_raw {
        let fallback_style = RgbStyle {
            rescale_min: [single_style.rescale_min; 3],
            rescale_max: [single_style.rescale_max; 3],
            resample: single_style.resample,
            format: fmt,
        };
        let style = rgb_style.unwrap_or(&fallback_style);
        return Ok(encode_rgb_planes::<N>(
            &outputs[0],
            &outputs[1],
            &outputs[2],
            style,
        ));
    }

    let npix = N * N;
    let mut out = BytesMut::with_capacity(npix * 4 * outputs.len());
    for plane in &outputs {
        for &v in &plane[..npix] {
            out.put_slice(&v.to_le_bytes());
        }
    }
    Ok(out.freeze())
}

#[cfg(test)]
mod tests;
