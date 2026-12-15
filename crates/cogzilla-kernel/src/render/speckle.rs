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
use super::{OutputFormat, ResampleMode, RgbStyle, SCRATCH, SingleBandStyle, empty_tile_bytes};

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

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn rect_stats(
    sat_sum: &[f64],
    sat_sq: &[f64],
    sat_cnt: &[u32],
    stride: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> (f64, f64, u32) {
    if x0 > x1 || y0 > y1 {
        return (0.0, 0.0, 0);
    }
    let r0 = y0 * stride;
    let r1 = (y1 + 1) * stride;
    let c0 = x0;
    let c1 = x1 + 1;
    let n = sat_cnt[r1 + c1] + sat_cnt[r0 + c0] - sat_cnt[r1 + c0] - sat_cnt[r0 + c1];
    let s = sat_sum[r1 + c1] + sat_sum[r0 + c0] - sat_sum[r1 + c0] - sat_sum[r0 + c1];
    let q = sat_sq[r1 + c1] + sat_sq[r0 + c0] - sat_sq[r1 + c0] - sat_sq[r0 + c1];
    (s, q, n)
}

#[derive(Debug, Clone, Copy)]
struct SatTables<'a> {
    sum: &'a [f64],
    sq: &'a [f64],
    cnt: &'a [u32],
    stride: usize,
}

#[derive(Debug, Clone, Copy)]
struct DiagTables<'a> {
    sum: &'a [f64],
    sq: &'a [f64],
    cnt: &'a [u32],
}

#[derive(Debug, Clone, Copy)]
struct PixelRect {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}

#[derive(Debug, Clone, Copy)]
struct RefinedLeeCtx<'a> {
    h: usize,
    max_sx: usize,
    max_sy: usize,
    mu0: f64,
    alg: SpeckleAlgorithm,
    sat: SatTables<'a>,
    diag_sw: DiagTables<'a>,
    diag_nw: DiagTables<'a>,
}

#[inline(always)]
fn sw_tri_stats(
    sat: SatTables<'_>,
    diag_sw: DiagTables<'_>,
    rect: PixelRect,
    c: isize,
) -> (f64, f64, u32) {
    let SatTables {
        sum: sat_sum,
        sq: sat_sq,
        cnt: sat_cnt,
        stride,
    } = sat;
    let DiagTables {
        sum: diag_sw_sum,
        sq: diag_sw_sq,
        cnt: diag_sw_cnt,
    } = diag_sw;
    let PixelRect { x0, y0, x1, y1 } = rect;
    let x0i = x0 as isize;
    let x1i = x1 as isize;
    let y0i = y0 as isize;
    let y1i = y1 as isize;
    let y_a = (x0i - c).clamp(y0i, y1i + 1);
    let y_b = (x1i - c + 1).clamp(y_a, y1i + 1);

    let mut s = 0.0f64;
    let mut q = 0.0f64;
    let mut n = 0u32;

    if y_a < y_b {
        let idx_bot = (y_b as usize) * stride + ((y_b + c) as usize);
        let idx_top = (y_a as usize) * stride + ((y_a + c) as usize);
        s += diag_sw_sum[idx_bot] - diag_sw_sum[idx_top];
        q += diag_sw_sq[idx_bot] - diag_sw_sq[idx_top];
        n += diag_sw_cnt[idx_bot] - diag_sw_cnt[idx_top];
        if x0 > 0 {
            let (ls, lq, ln) = rect_stats(
                sat_sum,
                sat_sq,
                sat_cnt,
                stride,
                0,
                y_a as usize,
                x0 - 1,
                (y_b - 1) as usize,
            );
            s -= ls;
            q -= lq;
            n -= ln;
        }
    }
    if y_b <= y1i {
        let (bs, bq, bn) = rect_stats(sat_sum, sat_sq, sat_cnt, stride, x0, y_b as usize, x1, y1);
        s += bs;
        q += bq;
        n += bn;
    }
    (s, q, n)
}

#[inline(always)]
fn nw_tri_stats(
    sat: SatTables<'_>,
    diag_nw: DiagTables<'_>,
    rect: PixelRect,
    c2: isize,
) -> (f64, f64, u32) {
    let SatTables {
        sum: sat_sum,
        sq: sat_sq,
        cnt: sat_cnt,
        stride,
    } = sat;
    let DiagTables {
        sum: diag_nw_sum,
        sq: diag_nw_sq,
        cnt: diag_nw_cnt,
    } = diag_nw;
    let PixelRect { x0, y0, x1, y1 } = rect;
    let x0i = x0 as isize;
    let x1i = x1 as isize;
    let y0i = y0 as isize;
    let y1i = y1 as isize;
    let y_a = (c2 - x1i + 1).clamp(y0i, y1i + 1);
    let y_b = (c2 - x0i + 1).clamp(y_a, y1i + 1);

    let mut s = 0.0f64;
    let mut q = 0.0f64;
    let mut n = 0u32;

    if y0i < y_a {
        let (ts, tq, tn) = rect_stats(
            sat_sum,
            sat_sq,
            sat_cnt,
            stride,
            x0,
            y0,
            x1,
            (y_a - 1) as usize,
        );
        s += ts;
        q += tq;
        n += tn;
    }
    if y_a < y_b {
        let idx_bot = (y_b as usize) * stride + ((c2 - y_b + 2) as usize);
        let idx_top = (y_a as usize) * stride + ((c2 - y_a + 2) as usize);
        s += diag_nw_sum[idx_bot] - diag_nw_sum[idx_top];
        q += diag_nw_sq[idx_bot] - diag_nw_sq[idx_top];
        n += diag_nw_cnt[idx_bot] - diag_nw_cnt[idx_top];
        if x0 > 0 {
            let (ls, lq, ln) = rect_stats(
                sat_sum,
                sat_sq,
                sat_cnt,
                stride,
                0,
                y_a as usize,
                x0 - 1,
                (y_b - 1) as usize,
            );
            s -= ls;
            q -= lq;
            n -= ln;
        }
    }
    (s, q, n)
}

#[inline(always)]
fn eval_refined_lee_pixel(z: f64, sx: usize, sy: usize, ctx: &RefinedLeeCtx<'_>) -> f64 {
    let RefinedLeeCtx {
        h,
        max_sx,
        max_sy,
        mu0,
        alg,
        sat,
        diag_sw,
        diag_nw,
    } = *ctx;
    let SatTables {
        sum: sat_sum,
        sq: sat_sq,
        cnt: sat_cnt,
        stride,
    } = sat;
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

    let (full_s, full_q, full_n) = rect_stats(sat_sum, sat_sq, sat_cnt, stride, x0, y0, x1, y1);
    let fallback_mean = if full_n > 0 {
        full_s / (full_n as f64)
    } else {
        z - mu0
    };

    let mut m = [[fallback_mean; 3]; 3];
    for (ri, dr) in (-1isize..=1).enumerate() {
        let cy = syi + dr * sub_s;
        let by0 = (cy - sub_k).clamp(0, max_yi) as usize;
        let by1 = (cy + sub_k).clamp(0, max_yi) as usize;
        for (ci, dc) in (-1isize..=1).enumerate() {
            let cx = sxi + dc * sub_s;
            let bx0 = (cx - sub_k).clamp(0, max_xi) as usize;
            let bx1 = (cx + sub_k).clamp(0, max_xi) as usize;
            let (bs, _, bn) = rect_stats(sat_sum, sat_sq, sat_cnt, stride, bx0, by0, bx1, by1);
            if bn > 0 {
                m[ri][ci] = bs / (bn as f64);
            }
        }
    }

    // 4 directional 3x3 gradient templates across the center sub-window m[1][1]:
    // 0: W vs E (vertical edge), 1: SW vs NE (45°), 2: N vs S (horizontal edge), 3: NW vs SE (135°).
    let a0 = (m[0][0] + m[1][0] + m[2][0]) / 3.0;
    let b0 = (m[0][2] + m[1][2] + m[2][2]) / 3.0;
    let g0 = (b0 - a0).abs();

    let a1 = (m[1][0] + m[2][0] + m[2][1]) / 3.0;
    let b1 = (m[0][1] + m[0][2] + m[1][2]) / 3.0;
    let g1 = (b1 - a1).abs();

    let a2 = (m[0][0] + m[0][1] + m[0][2]) / 3.0;
    let b2 = (m[2][0] + m[2][1] + m[2][2]) / 3.0;
    let g2 = (b2 - a2).abs();

    let a3 = (m[0][0] + m[0][1] + m[1][0]) / 3.0;
    let b3 = (m[1][2] + m[2][1] + m[2][2]) / 3.0;
    let g3 = (b3 - a3).abs();

    // With no directional contrast, selecting an arbitrary half-window
    // biases the local moments (e.g. an isolated point on a flat background).
    let scale = m.iter().flatten().fold(1.0_f64, |acc, &v| acc.max(v.abs()));
    if g0.max(g1).max(g2).max(g3) <= 1e-12 * scale {
        return eval_speckle_pixel(z, full_s, full_q, full_n, mu0, alg);
    }
    let mut best_dir = 0u8;
    let mut best_g = g0;
    if g1 > best_g {
        best_g = g1;
        best_dir = 1;
    }
    if g2 > best_g {
        best_g = g2;
        best_dir = 2;
    }
    if g3 > best_g {
        best_dir = 3;
    }

    let center_m = m[1][1];
    let (hs, hq, hn) = match best_dir {
        0 => {
            if (center_m - m[1][0]).abs() <= (center_m - m[1][2]).abs() {
                rect_stats(sat_sum, sat_sq, sat_cnt, stride, x0, y0, sx, y1)
            } else {
                rect_stats(sat_sum, sat_sq, sat_cnt, stride, sx, y0, x1, y1)
            }
        }
        1 => {
            let c = sxi - syi;
            let rect = PixelRect { x0, y0, x1, y1 };
            if (center_m - m[2][0]).abs() <= (center_m - m[0][2]).abs() {
                sw_tri_stats(sat, diag_sw, rect, c)
            } else {
                let (sws, swq, swn) = sw_tri_stats(sat, diag_sw, rect, c - 1);
                (full_s - sws, full_q - swq, full_n - swn)
            }
        }
        2 => {
            if (center_m - m[0][1]).abs() <= (center_m - m[2][1]).abs() {
                rect_stats(sat_sum, sat_sq, sat_cnt, stride, x0, y0, x1, sy)
            } else {
                rect_stats(sat_sum, sat_sq, sat_cnt, stride, x0, sy, x1, y1)
            }
        }
        _ => {
            let c2 = sxi + syi;
            let rect = PixelRect { x0, y0, x1, y1 };
            if (center_m - m[0][0]).abs() <= (center_m - m[2][2]).abs() {
                nw_tri_stats(sat, diag_nw, rect, c2)
            } else {
                let (nws, nwq, nwn) = nw_tri_stats(sat, diag_nw, rect, c2 - 1);
                (full_s - nws, full_q - nwq, full_n - nwn)
            }
        }
    };

    if hn >= 2 {
        eval_speckle_pixel(z, hs, hq, hn, mu0, alg)
    } else {
        eval_speckle_pixel(z, full_s, full_q, full_n, mu0, alg)
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_sat_into<T: Copy>(
    padded: &[T],
    pad_w: usize,
    pad_h: usize,
    offset_x: usize,
    offset_y: usize,
    out_w: usize,
    out_h: usize,
    alg: SpeckleAlgorithm,
    to_f64: impl Fn(T) -> f64,
    mut write_out: impl FnMut(usize, f64),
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
        if sc.sat_sum.len() < sat_len {
            sc.sat_sum.resize(sat_len, 0.0);
        }
        if sc.sat_sq.len() < sat_len {
            sc.sat_sq.resize(sat_len, 0.0);
        }
        if sc.sat_cnt.len() < sat_len {
            sc.sat_cnt.resize(sat_len, 0);
        }
        if is_refined {
            if sc.diag_sw_sum.len() < sat_len {
                sc.diag_sw_sum.resize(sat_len, 0.0);
            }
            if sc.diag_sw_sq.len() < sat_len {
                sc.diag_sw_sq.resize(sat_len, 0.0);
            }
            if sc.diag_sw_cnt.len() < sat_len {
                sc.diag_sw_cnt.resize(sat_len, 0);
            }
            if sc.diag_nw_sum.len() < sat_len {
                sc.diag_nw_sum.resize(sat_len, 0.0);
            }
            if sc.diag_nw_sq.len() < sat_len {
                sc.diag_nw_sq.resize(sat_len, 0.0);
            }
            if sc.diag_nw_cnt.len() < sat_len {
                sc.diag_nw_cnt.resize(sat_len, 0);
            }
        }
        let sat_sum = &mut sc.sat_sum[..sat_len];
        let sat_sq = &mut sc.sat_sq[..sat_len];
        let sat_cnt = &mut sc.sat_cnt[..sat_len];

        let mut sum0 = 0.0f64;
        let mut cnt0 = 0usize;
        for &px in &padded[..pad_w * pad_h] {
            let v = to_f64(px);
            if v.is_finite() {
                sum0 += v;
                cnt0 += 1;
            }
        }
        let mu0 = if cnt0 > 0 { sum0 / (cnt0 as f64) } else { 0.0 };

        sat_sum[..stride].fill(0.0);
        sat_sq[..stride].fill(0.0);
        sat_cnt[..stride].fill(0);
        if is_refined {
            sc.diag_sw_sum[..stride].fill(0.0);
            sc.diag_sw_sq[..stride].fill(0.0);
            sc.diag_sw_cnt[..stride].fill(0);
            sc.diag_nw_sum[..stride].fill(0.0);
            sc.diag_nw_sq[..stride].fill(0.0);
            sc.diag_nw_cnt[..stride].fill(0);
        }

        for sy in 0..pad_h {
            let mut row_s = 0.0f64;
            let mut row_q = 0.0f64;
            let mut row_c = 0u32;
            let src_row = sy * pad_w;
            let prev_row = sy * stride;
            let cur_row = (sy + 1) * stride;
            sat_sum[cur_row] = 0.0;
            sat_sq[cur_row] = 0.0;
            sat_cnt[cur_row] = 0;
            if is_refined {
                sc.diag_sw_sum[cur_row] = 0.0;
                sc.diag_sw_sq[cur_row] = 0.0;
                sc.diag_sw_cnt[cur_row] = 0;
                sc.diag_nw_sum[cur_row] = 0.0;
                sc.diag_nw_sq[cur_row] = 0.0;
                sc.diag_nw_cnt[cur_row] = 0;
            }
            for sx in 0..pad_w {
                let v = to_f64(padded[src_row + sx]);
                if v.is_finite() {
                    let d = v - mu0;
                    row_s += d;
                    row_q += d * d;
                    row_c += 1;
                }
                let col = sx + 1;
                sat_sum[cur_row + col] = sat_sum[prev_row + col] + row_s;
                sat_sq[cur_row + col] = sat_sq[prev_row + col] + row_q;
                sat_cnt[cur_row + col] = sat_cnt[prev_row + col] + row_c;
                if is_refined {
                    sc.diag_sw_sum[cur_row + col] = sc.diag_sw_sum[prev_row + col - 1] + row_s;
                    sc.diag_sw_sq[cur_row + col] = sc.diag_sw_sq[prev_row + col - 1] + row_q;
                    sc.diag_sw_cnt[cur_row + col] = sc.diag_sw_cnt[prev_row + col - 1] + row_c;
                    let nw_prev_col = (col + 1).min(pad_w);
                    sc.diag_nw_sum[cur_row + col] = sc.diag_nw_sum[prev_row + nw_prev_col] + row_s;
                    sc.diag_nw_sq[cur_row + col] = sc.diag_nw_sq[prev_row + nw_prev_col] + row_q;
                    sc.diag_nw_cnt[cur_row + col] = sc.diag_nw_cnt[prev_row + nw_prev_col] + row_c;
                }
            }
        }

        let max_sx = pad_w - 1;
        let max_sy = pad_h - 1;
        if is_refined {
            let dsw_s = &sc.diag_sw_sum[..sat_len];
            let dsw_q = &sc.diag_sw_sq[..sat_len];
            let dsw_c = &sc.diag_sw_cnt[..sat_len];
            let dnw_s = &sc.diag_nw_sum[..sat_len];
            let dnw_q = &sc.diag_nw_sq[..sat_len];
            let dnw_c = &sc.diag_nw_cnt[..sat_len];
            let lee_ctx = RefinedLeeCtx {
                h,
                max_sx,
                max_sy,
                mu0,
                alg,
                sat: SatTables {
                    sum: sat_sum,
                    sq: sat_sq,
                    cnt: sat_cnt,
                    stride,
                },
                diag_sw: DiagTables {
                    sum: dsw_s,
                    sq: dsw_q,
                    cnt: dsw_c,
                },
                diag_nw: DiagTables {
                    sum: dnw_s,
                    sq: dnw_q,
                    cnt: dnw_c,
                },
            };
            for py in 0..out_h {
                let sy = (offset_y + py).min(max_sy);
                let out_row = py * out_w;
                let src_row = sy * pad_w;
                for px in 0..out_w {
                    let sx = (offset_x + px).min(max_sx);
                    let z = to_f64(padded[src_row + sx]);
                    let val = eval_refined_lee_pixel(z, sx, sy, &lee_ctx);
                    write_out(out_row + px, val);
                }
            }
        } else {
            for py in 0..out_h {
                let sy = (offset_y + py).min(max_sy);
                let y0 = sy.saturating_sub(h);
                let y1 = (sy + h).min(max_sy);
                let out_row = py * out_w;
                let src_row = sy * pad_w;
                for px in 0..out_w {
                    let sx = (offset_x + px).min(max_sx);
                    let x0 = sx.saturating_sub(h);
                    let x1 = (sx + h).min(max_sx);
                    let (mut s, mut q, n) =
                        rect_stats(sat_sum, sat_sq, sat_cnt, stride, x0, y0, x1, y1);
                    let z = to_f64(padded[src_row + sx]);
                    let mut anchor = mu0;
                    // Bound cancellation in both SAT differencing and the centered second moment.
                    let sq_prefix = sat_sq[(y1 + 1) * stride + x1 + 1];
                    if n > 1
                        && z.is_finite()
                        && sq_prefix > 0.0
                        && q - s * (s / f64::from(n)) <= 1e-8 * sq_prefix
                    {
                        anchor = z;
                        s = 0.0;
                        q = 0.0;
                        for row in y0..=y1 {
                            for &sample in &padded[row * pad_w + x0..=row * pad_w + x1] {
                                let v = to_f64(sample);
                                if v.is_finite() {
                                    let delta = v - anchor;
                                    s += delta;
                                    q += delta * delta;
                                }
                            }
                        }
                    }
                    write_out(out_row + px, eval_speckle_pixel(z, s, q, n, anchor, alg));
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
        padded,
        pw,
        ph,
        h,
        h,
        out_w,
        out_h,
        alg,
        |v| v as f64,
        |idx, v| out[idx] = v as f32,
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
    let Some(nout) = w.checked_mul(h) else {
        return Vec::new();
    };
    if nout == 0 {
        return Vec::new();
    }
    let mut out = vec![f32::NAN; nout];
    if plane.len() < nout {
        return out;
    }
    filter_sat_into(
        plane,
        w,
        h,
        0,
        0,
        w,
        h,
        alg,
        |v| v as f64,
        |idx, v| out[idx] = v as f32,
    );
    out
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
    let b2 = buffer.saturating_mul(2);
    let out_w = pad_w.saturating_sub(b2);
    let out_h = pad_h.saturating_sub(b2);
    let Some(nout) = out_w.checked_mul(out_h) else {
        return Vec::new();
    };
    if nout == 0 {
        return Vec::new();
    }
    let mut out = vec![f64::NAN; nout];
    let Some(npad) = pad_w.checked_mul(pad_h) else {
        return out;
    };
    if padded.len() < npad {
        return out;
    }
    filter_sat_into(
        padded,
        pad_w,
        pad_h,
        buffer,
        buffer,
        out_w,
        out_h,
        alg,
        |v| v,
        |idx, v| out[idx] = v,
    );
    out
}

fn encode_rgb_planes<const N: usize>(
    r_plane: &[f32],
    g_plane: &[f32],
    b_plane: &[f32],
    style: &RgbStyle,
) -> Bytes {
    let ramps = style.ramps();
    let npix = N * N;
    match style.format {
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64 => {
            let mut out = BytesMut::with_capacity(npix * 12);
            for plane in [r_plane, g_plane, b_plane] {
                for &v in &plane[..npix] {
                    out.put_slice(&v.to_le_bytes());
                }
            }
            out.freeze()
        }
        OutputFormat::Png
        | OutputFormat::Webp { .. }
        | OutputFormat::Avif { .. }
        | OutputFormat::Jxl { .. }
        | OutputFormat::Jpeg { .. }
        | OutputFormat::RawRgba => {
            super::rgb::encode_packed_rgb_rows::<N, true>(style.format, |py, row_rgba| {
                let off0 = py * N;
                for px in 0..N {
                    let r = r_plane[off0 + px];
                    let g = g_plane[off0 + px];
                    let b = b_plane[off0 + px];
                    let off = px * 4;
                    if r.is_nan() && g.is_nan() && b.is_nan() {
                        row_rgba[off..off + 4].fill(0);
                    } else {
                        row_rgba[off] = if r.is_nan() { 0 } else { ramps[0].apply_u8(r) };
                        row_rgba[off + 1] = if g.is_nan() { 0 } else { ramps[1].apply_u8(g) };
                        row_rgba[off + 2] = if b.is_nan() { 0 } else { ramps[2].apply_u8(b) };
                        row_rgba[off + 3] = 255;
                    }
                }
            })
        }
    }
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
                r.push(vv_db);
                g.push(vh_db);
                b.push(vv_db - vh_db);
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
