//! O(1)/px SAR multiplicative speckle filters (Lee MMSE and Gamma-MAP) using shifted `f64`
//! summed-area tables (integral images).
//!
//! Operates strictly in linear power domain before any optional `fast_db_from_power` /
//! `SpectralExpr::SarRgb` decibel conversion so multiplicative speckle statistics remain valid.

use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_proj::CoordPlan;
pub use cogzilla_raster::SpeckleAlgorithm;

use crate::bandmath::{SpectralExpr, fast_db_from_power};
use crate::jpeg_fast::encode_jpeg_rgba;
use crate::png_fast::{encode_filtered_png, filter_sub_rgba_row};
use crate::source::BandSource;
use crate::webp_fast::encode_webp_rgba;

use super::dem::sample_halo_plane_into;
use super::expr::render_plane_single;
use super::{
    OutputFormat, ResampleMode, RgbStyle, SCRATCH, SingleBandStyle, empty_tile_bytes, rescale_u8,
    safe_rescale_denom,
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

    let filtered = if mu <= 1e-12 || var <= 1e-24 {
        // Homogeneous calm-water / zero-backscatter / negative thermal-noise region:
        // preserve local mean when positive, leaving noise-floor subtraction valid without NaNs.
        if mu > 0.0 || z <= 0.0 { mu } else { z }
    } else {
        let looks = f64::from(alg.looks());
        let cu2 = 1.0 / looks;
        match alg {
            SpeckleAlgorithm::Lee { .. } | SpeckleAlgorithm::RefinedLee { .. } => {
                let sig_noise2 = mu * mu * cu2;
                let w = if var <= sig_noise2 {
                    0.0
                } else {
                    ((var - sig_noise2) / (var * (1.0 + cu2))).clamp(0.0, 1.0)
                };
                mu + w * (z - mu)
            }
            SpeckleAlgorithm::GammaMap { .. } => {
                let ci2 = var / (mu * mu);
                let cmax2 = 2.0 * cu2;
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

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn sw_tri_stats(
    sat_sum: &[f64],
    sat_sq: &[f64],
    sat_cnt: &[u32],
    diag_sw_sum: &[f64],
    diag_sw_sq: &[f64],
    diag_sw_cnt: &[u32],
    stride: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    c: isize,
) -> (f64, f64, u32) {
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
        let (bs, bq, bn) =
            rect_stats(sat_sum, sat_sq, sat_cnt, stride, x0, y_b as usize, x1, y1);
        s += bs;
        q += bq;
        n += bn;
    }
    (s, q, n)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn nw_tri_stats(
    sat_sum: &[f64],
    sat_sq: &[f64],
    sat_cnt: &[u32],
    diag_nw_sum: &[f64],
    diag_nw_sq: &[f64],
    diag_nw_cnt: &[u32],
    stride: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    c2: isize,
) -> (f64, f64, u32) {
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
        let (ts, tq, tn) =
            rect_stats(sat_sum, sat_sq, sat_cnt, stride, x0, y0, x1, (y_a - 1) as usize);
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

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_refined_lee_pixel(
    z: f64,
    sx: usize,
    sy: usize,
    h: usize,
    max_sx: usize,
    max_sy: usize,
    stride: usize,
    mu0: f64,
    alg: SpeckleAlgorithm,
    sat_sum: &[f64],
    sat_sq: &[f64],
    sat_cnt: &[u32],
    diag_sw_sum: &[f64],
    diag_sw_sq: &[f64],
    diag_sw_cnt: &[u32],
    diag_nw_sum: &[f64],
    diag_nw_sq: &[f64],
    diag_nw_cnt: &[u32],
) -> f64 {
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
    let fallback_mean = if full_n > 0 { full_s / (full_n as f64) } else { z - mu0 };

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
            if (center_m - m[2][0]).abs() <= (center_m - m[0][2]).abs() {
                sw_tri_stats(
                    sat_sum,
                    sat_sq,
                    sat_cnt,
                    diag_sw_sum,
                    diag_sw_sq,
                    diag_sw_cnt,
                    stride,
                    x0,
                    y0,
                    x1,
                    y1,
                    c,
                )
            } else {
                let (sws, swq, swn) = sw_tri_stats(
                    sat_sum,
                    sat_sq,
                    sat_cnt,
                    diag_sw_sum,
                    diag_sw_sq,
                    diag_sw_cnt,
                    stride,
                    x0,
                    y0,
                    x1,
                    y1,
                    c - 1,
                );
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
            if (center_m - m[0][0]).abs() <= (center_m - m[2][2]).abs() {
                nw_tri_stats(
                    sat_sum,
                    sat_sq,
                    sat_cnt,
                    diag_nw_sum,
                    diag_nw_sq,
                    diag_nw_cnt,
                    stride,
                    x0,
                    y0,
                    x1,
                    y1,
                    c2,
                )
            } else {
                let (nws, nwq, nwn) = nw_tri_stats(
                    sat_sum,
                    sat_sq,
                    sat_cnt,
                    diag_nw_sum,
                    diag_nw_sq,
                    diag_nw_cnt,
                    stride,
                    x0,
                    y0,
                    x1,
                    y1,
                    c2 - 1,
                );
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
                    sc.diag_nw_sum[cur_row + col] =
                        sc.diag_nw_sum[prev_row + nw_prev_col] + row_s;
                    sc.diag_nw_sq[cur_row + col] =
                        sc.diag_nw_sq[prev_row + nw_prev_col] + row_q;
                    sc.diag_nw_cnt[cur_row + col] =
                        sc.diag_nw_cnt[prev_row + nw_prev_col] + row_c;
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
            for py in 0..out_h {
                let sy = (offset_y + py).min(max_sy);
                let out_row = py * out_w;
                let src_row = sy * pad_w;
                for px in 0..out_w {
                    let sx = (offset_x + px).min(max_sx);
                    let z = to_f64(padded[src_row + sx]);
                    let val = eval_refined_lee_pixel(
                        z, sx, sy, h, max_sx, max_sy, stride, mu0, alg, sat_sum, sat_sq, sat_cnt,
                        dsw_s, dsw_q, dsw_c, dnw_s, dnw_q, dnw_c,
                    );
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
                    let (s, q, n) =
                        rect_stats(sat_sum, sat_sq, sat_cnt, stride, x0, y0, x1, y1);
                    let z = to_f64(padded[src_row + sx]);
                    write_out(out_row + px, eval_speckle_pixel(z, s, q, n, mu0, alg));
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
pub fn speckle_filter_unpadded(plane: &[f32], w: usize, h: usize, alg: SpeckleAlgorithm) -> Vec<f32> {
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
    let mins = style.rescale_min;
    let inv = [
        255.0 / safe_rescale_denom(mins[0], style.rescale_max[0]),
        255.0 / safe_rescale_denom(mins[1], style.rescale_max[1]),
        255.0 / safe_rescale_denom(mins[2], style.rescale_max[2]),
    ];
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
        OutputFormat::Png => SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let sc = &mut *guard;
            let stride = 1 + N * 4;
            let total = N * stride;
            if sc.img_buf.len() < total {
                sc.img_buf.resize(total, 0);
            }
            if sc.row_buf.len() < N * 4 {
                sc.row_buf.resize(N * 4, 0);
            }
            for py in 0..N {
                let row_rgba = &mut sc.row_buf[..N * 4];
                let off0 = py * N;
                for px in 0..N {
                    let r = r_plane[off0 + px];
                    let g = g_plane[off0 + px];
                    let b = b_plane[off0 + px];
                    let off = px * 4;
                    if r.is_nan() && g.is_nan() && b.is_nan() {
                        row_rgba[off..off + 4].fill(0);
                    } else {
                        row_rgba[off] = if r.is_nan() { 0 } else { rescale_u8(r, inv[0], mins[0]) };
                        row_rgba[off + 1] =
                            if g.is_nan() { 0 } else { rescale_u8(g, inv[1], mins[1]) };
                        row_rgba[off + 2] =
                            if b.is_nan() { 0 } else { rescale_u8(b, inv[2], mins[2]) };
                        row_rgba[off + 3] = 255;
                    }
                }
                filter_sub_rgba_row(row_rgba, &mut sc.img_buf[py * stride..(py + 1) * stride]);
            }
            encode_filtered_png(N as u32, N as u32, 6, &sc.img_buf[..total])
        }),
        OutputFormat::Webp { .. } | OutputFormat::Jpeg { .. } | OutputFormat::RawRgba => {
            SCRATCH.with(|cell| {
                let mut guard = cell.borrow_mut();
                let sc = &mut *guard;
                let total = N * N * 4;
                if sc.img_buf.len() < total {
                    sc.img_buf.resize(total, 0);
                }
                let buf = &mut sc.img_buf[..total];
                for i in 0..npix {
                    let r = r_plane[i];
                    let g = g_plane[i];
                    let b = b_plane[i];
                    let off = i * 4;
                    if r.is_nan() && g.is_nan() && b.is_nan() {
                        buf[off..off + 4].fill(0);
                    } else {
                        buf[off] = if r.is_nan() { 0 } else { rescale_u8(r, inv[0], mins[0]) };
                        buf[off + 1] =
                            if g.is_nan() { 0 } else { rescale_u8(g, inv[1], mins[1]) };
                        buf[off + 2] =
                            if b.is_nan() { 0 } else { rescale_u8(b, inv[2], mins[2]) };
                        buf[off + 3] = 255;
                    }
                }
                match style.format {
                    OutputFormat::Jpeg { quality } => encode_jpeg_rgba(N as u32, N as u32, buf, quality),
                    OutputFormat::Webp { quality } => encode_webp_rgba(N as u32, N as u32, buf, quality),
                    OutputFormat::RawRgba => Bytes::copy_from_slice(buf),
                    _ => unreachable!(),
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
                let vv_db = if already_db { vv } else { fast_db_from_power(vv) };
                let vh_db = if already_db { vh } else { fast_db_from_power(vh) };
                r.push(vv_db);
                g.push(vh_db);
                b.push(vv_db - vh_db);
            }
            vec![r, g, b]
        }
        (expr, 1) => vec![planes[0].iter().map(|&v| expr.eval1(v)).collect()],
        (expr, 2) => vec![
            planes[0]
                .iter()
                .zip(&planes[1])
                .map(|(&a, &b)| if a.is_nan() || b.is_nan() { f32::NAN } else { expr.eval2(a, b) })
                .collect(),
        ],
        (expr, n) if n >= 3 => vec![
            planes[0]
                .iter()
                .zip(&planes[1])
                .zip(&planes[2])
                .map(|((&a, &b), &c)| {
                    if a.is_nan() || b.is_nan() || c.is_nan() {
                        f32::NAN
                    } else {
                        expr.eval3(a, b, c)
                    }
                })
                .collect(),
        ],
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
) -> Bytes {
    if srcs.is_empty() || srcs.iter().all(|s| s.all_nodata()) {
        let out_bands = if matches!(post, Some(SpectralExpr::SarRgb)) || (post.is_none() && srcs.len() >= 3) {
            3
        } else {
            1
        };
        return empty_tile_bytes(N as u32, single_style.format, out_bands);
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
        return render_plane_single::<N>(&outputs[0], single_style);
    }

    let fmt = rgb_style.map_or(single_style.format, |s| s.format);
    if outputs.len() >= 3 && !matches!(fmt, OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64) {
        let fallback_style = RgbStyle {
            rescale_min: [single_style.rescale_min; 3],
            rescale_max: [single_style.rescale_max; 3],
            resample: single_style.resample,
            format: fmt,
        };
        let style = rgb_style.unwrap_or(&fallback_style);
        return encode_rgb_planes::<N>(&outputs[0], &outputs[1], &outputs[2], style);
    }

    let npix = N * N;
    let mut out = BytesMut::with_capacity(npix * 4 * outputs.len());
    for plane in &outputs {
        for &v in &plane[..npix] {
            out.put_slice(&v.to_le_bytes());
        }
    }
    out.freeze()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> f64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 11) as f64) / ((1u64 << 53) as f64)
    }

    /// Generate single-look multiplicative exponential intensity speckle (`looks = 1`, E[u] = 1, Var[u] = 1)
    /// or multi-look Gamma(`looks`) speckle via sum of exponentials.
    fn gamma_speckle(rng: &mut u64, looks: usize) -> f64 {
        let mut acc = 0.0;
        for _ in 0..looks {
            let u = lcg(rng).max(1e-12);
            acc += -u.ln();
        }
        acc / (looks as f64)
    }

    #[test]
    fn lee_and_gamma_map_reduce_speckle_variance_and_preserve_step_edge() {
        let w = 64usize;
        let h = 64usize;
        let pad_h = 3usize;
        let pw = w + 2 * pad_h;
        let ph = h + 2 * pad_h;
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut noisy = vec![0.0f32; pw * ph];
        let mut raw_left = Vec::new();
        let mut raw_right = Vec::new();
        for y in 0..ph {
            for x in 0..pw {
                let truth = if x < pw / 2 { 0.05 } else { 0.80 };
                let sample = (truth * gamma_speckle(&mut rng, 1)) as f32;
                noisy[y * pw + x] = sample;
                if (pad_h..h + pad_h).contains(&y) {
                    if (pad_h..w / 2 - 4 + pad_h).contains(&x) {
                        raw_left.push(sample as f64);
                    } else if (w / 2 + 4 + pad_h..w + pad_h).contains(&x) {
                        raw_right.push(sample as f64);
                    }
                }
            }
        }

        let var_of = |xs: &[f64]| -> (f64, f64) {
            let m = xs.iter().sum::<f64>() / xs.len() as f64;
            let v = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / xs.len() as f64;
            (m, v)
        };
        let (mean_raw_l, var_raw_l) = var_of(&raw_left);
        let (mean_raw_r, var_raw_r) = var_of(&raw_right);

        for alg in [
            SpeckleAlgorithm::Lee { window: 7, looks: 1.0, to_db: false },
            SpeckleAlgorithm::GammaMap { window: 7, looks: 1.0, to_db: false },
        ] {
            let out = speckle_filter_plane(&noisy, w, h, alg);
            let mut filt_left = Vec::new();
            let mut filt_right = Vec::new();
            for y in 0..h {
                for x in 0..(w / 2 - 4) {
                    filt_left.push(out[y * w + x] as f64);
                }
                for x in (w / 2 + 4)..w {
                    filt_right.push(out[y * w + x] as f64);
                }
            }
            let (m_l, v_l) = var_of(&filt_left);
            let (m_r, v_r) = var_of(&filt_right);
            // Homogeneous variance drops dramatically while mean stays unbiased and step edge contrast holds.
            assert!((m_l - mean_raw_l).abs() < 0.01, "{:?}: left mean {m_l} vs {mean_raw_l}", alg);
            assert!((m_r - mean_raw_r).abs() < 0.10, "{:?}: right mean {m_r} vs {mean_raw_r}", alg);
            assert!(v_l < var_raw_l * 0.20, "{:?}: left var {v_l} vs raw {var_raw_l}", alg);
            assert!(v_r < var_raw_r * 0.25, "{:?}: right var {v_r} vs raw {var_raw_r}", alg);
            // Edge transition across the coastline column mean stays crisp (far above a uniform blur).
            let step_l = (0..h).map(|y| out[y * w + (w / 2 - 2)] as f64).sum::<f64>() / h as f64;
            let step_r = (0..h).map(|y| out[y * w + (w / 2 + 1)] as f64).sum::<f64>() / h as f64;
            assert!(step_r - step_l > 0.35, "{:?}: edge contrast eroded ({step_l} -> {step_r})", alg);
        }
    }

    #[test]
    fn shifted_sat_matches_naive_window_on_large_offset_and_negative_zero_nan() {
        let w = 16usize;
        let h = 16usize;
        let pad_h = 2usize;
        let pw = w + 2 * pad_h;
        let ph = h + 2 * pad_h;
        // Include NaNs, zeros, negative calibrated values, and a large constant offset.
        let mut padded = vec![0.0f32; pw * ph];
        for i in 0..pw * ph {
            padded[i] = match i % 11 {
                0 => f32::NAN,
                1 => 0.0,
                2 => -0.002,
                _ => 10_000.0 + ((i % 7) as f32) * 0.25,
            };
        }
        let alg = SpeckleAlgorithm::Lee { window: 5, looks: 2.0, to_db: false };
        let got = speckle_filter_plane(&padded, w, h, alg);
        for py in 0..h {
            for px in 0..w {
                let sy = py + pad_h;
                let sx = px + pad_h;
                let z = padded[sy * pw + sx] as f64;
                let idx = py * w + px;
                if !z.is_finite() {
                    assert!(got[idx].is_nan());
                    continue;
                }
                let mut sum = 0.0f64;
                let mut sq = 0.0f64;
                let mut cnt = 0u32;
                for wy in (sy - pad_h)..=(sy + pad_h) {
                    for wx in (sx - pad_h)..=(sx + pad_h) {
                        let v = padded[wy * pw + wx] as f64;
                        if v.is_finite() {
                            sum += v;
                            cnt += 1;
                        }
                    }
                }
                let mu = sum / cnt as f64;
                for wy in (sy - pad_h)..=(sy + pad_h) {
                    for wx in (sx - pad_h)..=(sx + pad_h) {
                        let v = padded[wy * pw + wx] as f64;
                        if v.is_finite() {
                            sq += (v - mu) * (v - mu);
                        }
                    }
                }
                let q_fake = sq + sum * sum / cnt as f64;
                let _ = q_fake;
                // Compute directly against local variance around mu.
                let var = sq / cnt as f64;
                let cu2 = 1.0 / 2.0;
                let want = if mu <= 1e-12 || var <= 1e-24 {
                    if mu > 0.0 || z <= 0.0 { mu } else { z }
                } else {
                    let k = ((var - mu * mu * cu2) / (var * (1.0 + cu2))).clamp(0.0, 1.0);
                    mu + k * (z - mu)
                } as f32;
                assert!(
                    (got[idx] - want).abs() <= 1e-2,
                    "pixel ({px},{py}): got={} want={want}",
                    got[idx]
                );
            }
        }
    }

    fn brute_force_refined_lee_pixel(
        plane: &[f32],
        pw: usize,
        ph: usize,
        sx: usize,
        sy: usize,
        h: usize,
        looks: f32,
    ) -> f32 {
        let z = plane[sy * pw + sx] as f64;
        if !z.is_finite() {
            return f32::NAN;
        }
        let x0 = sx.saturating_sub(h);
        let x1 = (sx + h).min(pw - 1);
        let y0 = sy.saturating_sub(h);
        let y1 = (sy + h).min(ph - 1);
        let mut full_sum = 0.0;
        let mut full_cnt = 0u32;
        for wy in y0..=y1 {
            for wx in x0..=x1 {
                let v = plane[wy * pw + wx] as f64;
                if v.is_finite() {
                    full_sum += v;
                    full_cnt += 1;
                }
            }
        }
        let fallback_mean = if full_cnt > 0 { full_sum / full_cnt as f64 } else { z };
        let (sub_s, sub_k): (isize, isize) = if h >= 2 { (h.div_ceil(2) as isize, 1) } else { (1, 0) };
        let mut m = [[fallback_mean; 3]; 3];
        for (ri, dr) in (-1isize..=1).enumerate() {
            for (ci, dc) in (-1isize..=1).enumerate() {
                let by0 = (sy as isize + dr * sub_s - sub_k).clamp(0, (ph - 1) as isize) as usize;
                let by1 = (sy as isize + dr * sub_s + sub_k).clamp(0, (ph - 1) as isize) as usize;
                let bx0 = (sx as isize + dc * sub_s - sub_k).clamp(0, (pw - 1) as isize) as usize;
                let bx1 = (sx as isize + dc * sub_s + sub_k).clamp(0, (pw - 1) as isize) as usize;
                let mut s = 0.0;
                let mut c = 0u32;
                for wy in by0..=by1 {
                    for wx in bx0..=bx1 {
                        let v = plane[wy * pw + wx] as f64;
                        if v.is_finite() {
                            s += v;
                            c += 1;
                        }
                    }
                }
                if c > 0 {
                    m[ri][ci] = s / c as f64;
                }
            }
        }
        let a0 = (m[0][0] + m[1][0] + m[2][0]) / 3.0;
        let b0 = (m[0][2] + m[1][2] + m[2][2]) / 3.0;
        let a1 = (m[1][0] + m[2][0] + m[2][1]) / 3.0;
        let b1 = (m[0][1] + m[0][2] + m[1][2]) / 3.0;
        let a2 = (m[0][0] + m[0][1] + m[0][2]) / 3.0;
        let b2 = (m[2][0] + m[2][1] + m[2][2]) / 3.0;
        let a3 = (m[0][0] + m[0][1] + m[1][0]) / 3.0;
        let b3 = (m[1][2] + m[2][1] + m[2][2]) / 3.0;
        let grads = [(b0 - a0).abs(), (b1 - a1).abs(), (b2 - a2).abs(), (b3 - a3).abs()];
        let mut best_dir = 0usize;
        let mut best_g = grads[0];
        for (i, &g) in grads.iter().enumerate().skip(1) {
            if g > best_g {
                best_g = g;
                best_dir = i;
            }
        }
        let cm = m[1][1];
        let side_a = match best_dir {
            0 => (cm - m[1][0]).abs() <= (cm - m[1][2]).abs(),
            1 => (cm - m[2][0]).abs() <= (cm - m[0][2]).abs(),
            2 => (cm - m[0][1]).abs() <= (cm - m[2][1]).abs(),
            _ => (cm - m[0][0]).abs() <= (cm - m[2][2]).abs(),
        };
        let mut vals = Vec::new();
        for wy in y0..=y1 {
            for wx in x0..=x1 {
                let keep = match (best_dir, side_a) {
                    (0, true) => wx <= sx,
                    (0, false) => wx >= sx,
                    (1, true) => wx as isize - wy as isize <= sx as isize - sy as isize,
                    (1, false) => wx as isize - wy as isize >= sx as isize - sy as isize,
                    (2, true) => wy <= sy,
                    (2, false) => wy >= sy,
                    (3, true) => wx + wy <= sx + sy,
                    (3, false) => wx + wy >= sx + sy,
                    _ => unreachable!(),
                };
                if keep {
                    let v = plane[wy * pw + wx] as f64;
                    if v.is_finite() {
                        vals.push(v);
                    }
                }
            }
        }
        if vals.len() < 2 {
            vals.clear();
            for wy in y0..=y1 {
                for wx in x0..=x1 {
                    let v = plane[wy * pw + wx] as f64;
                    if v.is_finite() {
                        vals.push(v);
                    }
                }
            }
        }
        if vals.len() < 2 {
            return z as f32;
        }
        let mu = vals.iter().sum::<f64>() / vals.len() as f64;
        let var = vals.iter().map(|v| (v - mu) * (v - mu)).sum::<f64>() / vals.len() as f64;
        let cu2 = 1.0 / f64::from(looks);
        if mu <= 1e-12 || var <= 1e-24 {
            (if mu > 0.0 || z <= 0.0 { mu } else { z }) as f32
        } else {
            let k = ((var - mu * mu * cu2) / (var * (1.0 + cu2))).clamp(0.0, 1.0);
            (mu + k * (z - mu)) as f32
        }
    }

    #[test]
    fn refined_lee_diagonal_sats_match_brute_force_across_windows_and_edges() {
        let w = 18usize;
        let h_img = 16usize;
        for window in [3u8, 5, 7, 11] {
            let alg = SpeckleAlgorithm::RefinedLee { window, looks: 1.5, to_db: false };
            let pad = alg.halo_pixels();
            let pw = w + 2 * pad;
            let ph = h_img + 2 * pad;
            let mut plane = vec![0.0f32; pw * ph];
            let mut rng = 0x5555_aaaa_1234_5678u64;
            for y in 0..ph {
                for x in 0..pw {
                    let i = y * pw + x;
                    let jitter = lcg(&mut rng) as f32;
                    plane[i] = if i.is_multiple_of(19) {
                        f32::NAN
                    } else if x + y < (pw + ph) / 2 {
                        0.15 + jitter * 0.2
                    } else {
                        5.0 + jitter * 1.5
                    };
                }
            }

            // Padded SAT path.
            let got_padded = speckle_filter_plane(&plane, w, h_img, alg);
            for py in 0..h_img {
                for px in 0..w {
                    let want = brute_force_refined_lee_pixel(
                        &plane,
                        pw,
                        ph,
                        px + pad,
                        py + pad,
                        pad,
                        1.5,
                    );
                    let g = got_padded[py * w + px];
                    if want.is_nan() {
                        assert!(g.is_nan(), "w={window} ({px},{py}) expected NaN, got {g}");
                    } else {
                        assert!(
                            (g - want).abs() <= 1e-4,
                            "padded w={window} ({px},{py}): got={g} want={want}"
                        );
                    }
                }
            }

            // Unpadded border-clamped SAT path.
            let got_unpadded = speckle_filter_unpadded(&plane, pw, ph, alg);
            for py in 0..ph {
                for px in 0..pw {
                    let want = brute_force_refined_lee_pixel(&plane, pw, ph, px, py, pad, 1.5);
                    let g = got_unpadded[py * pw + px];
                    if want.is_nan() {
                        assert!(g.is_nan(), "unpadded w={window} ({px},{py}) expected NaN");
                    } else {
                        assert!(
                            (g - want).abs() <= 1e-4,
                            "unpadded w={window} ({px},{py}): got={g} want={want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn refined_lee_preserves_step_and_diagonal_edges_and_point_target_vs_lee() {
        let w = 64usize;
        let h = 64usize;
        let pad_h = 3usize;
        let pw = w + 2 * pad_h;
        let ph = h + 2 * pad_h;
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;

        // 1. Diagonal step-edge + Gamma(looks=1) speckle test.
        let mut truth_diag = vec![0.0f64; pw * ph];
        let mut noisy_diag = vec![0.0f32; pw * ph];
        let mut raw_hi = Vec::new();
        for y in 0..ph {
            for x in 0..pw {
                let t = if x + y < pw / 2 + ph / 2 { 0.05 } else { 0.80 };
                truth_diag[y * pw + x] = t;
                let s = (t * gamma_speckle(&mut rng, 1)) as f32;
                noisy_diag[y * pw + x] = s;
                if (pad_h..h + pad_h).contains(&y)
                    && (pad_h..w + pad_h).contains(&x)
                    && x + y > pw / 2 + ph / 2 + 8
                {
                    raw_hi.push(s as f64);
                }
            }
        }
        let lee_diag = speckle_filter_plane(
            &noisy_diag,
            w,
            h,
            SpeckleAlgorithm::Lee { window: 7, looks: 1.0, to_db: false },
        );
        let rlee_diag = speckle_filter_plane(
            &noisy_diag,
            w,
            h,
            SpeckleAlgorithm::RefinedLee { window: 7, looks: 1.0, to_db: false },
        );

        let profile_edge_mse = |out: &[f32]| -> f64 {
            let mut sum_by_d = [0.0f64; 7];
            let mut cnt_by_d = [0usize; 7];
            let mut truth_by_d = [0.0f64; 7];
            for py in 0..h {
                for px in 0..w {
                    let sx = px + pad_h;
                    let sy = py + pad_h;
                    let d = (sx + sy) as isize - (pw / 2 + ph / 2) as isize;
                    if (-3..=3).contains(&d) {
                        let k = (d + 3) as usize;
                        sum_by_d[k] += out[py * w + px] as f64;
                        cnt_by_d[k] += 1;
                        truth_by_d[k] = truth_diag[sy * pw + sx];
                    }
                }
            }
            (0..7)
                .map(|k| {
                    let mean_k = sum_by_d[k] / cnt_by_d[k] as f64;
                    let err = mean_k - truth_by_d[k];
                    err * err
                })
                .sum::<f64>()
                / 7.0
        };
        let mse_lee = profile_edge_mse(&lee_diag);
        let mse_rlee = profile_edge_mse(&rlee_diag);
        assert!(
            mse_lee >= 2.0 * mse_rlee,
            "expected refined_lee diagonal cross-edge transition MSE <= 0.5 * lee MSE: lee={mse_lee:.5}, refined_lee={mse_rlee:.5}"
        );

        // Also verify per-pixel cross-edge MSE on a vertical step-edge (looks=4, window=7).
        let mut noisy_vert = vec![0.0f32; pw * ph];
        for y in 0..ph {
            for x in 0..pw {
                let t = if x < pw / 2 { 0.05 } else { 0.80 };
                noisy_vert[y * pw + x] = (t * gamma_speckle(&mut rng, 4)) as f32;
            }
        }
        let lee_vert = speckle_filter_plane(
            &noisy_vert,
            w,
            h,
            SpeckleAlgorithm::Lee { window: 7, looks: 4.0, to_db: false },
        );
        let rlee_vert = speckle_filter_plane(
            &noisy_vert,
            w,
            h,
            SpeckleAlgorithm::RefinedLee { window: 7, looks: 4.0, to_db: false },
        );
        let vert_edge_mse = |out: &[f32]| -> f64 {
            let mut sum = 0.0;
            let mut cnt = 0usize;
            for py in 0..h {
                for px in (w / 2 - 3)..(w / 2 + 3) {
                    let truth = if px + pad_h < pw / 2 { 0.05 } else { 0.80 };
                    let err = out[py * w + px] as f64 - truth;
                    sum += err * err;
                    cnt += 1;
                }
            }
            sum / cnt as f64
        };
        let vmse_lee = vert_edge_mse(&lee_vert);
        let vmse_rlee = vert_edge_mse(&rlee_vert);
        assert!(
            vmse_lee >= 2.0 * vmse_rlee,
            "expected refined_lee vertical step-edge MSE <= 0.5 * lee MSE: lee={vmse_lee:.5}, refined_lee={vmse_rlee:.5}"
        );

        let var_of = |xs: &[f64]| -> f64 {
            let m = xs.iter().sum::<f64>() / xs.len() as f64;
            xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / xs.len() as f64
        };
        let mut rlee_hi = Vec::new();
        for py in 0..h {
            for px in 0..w {
                if (px + pad_h) + (py + pad_h) > pw / 2 + ph / 2 + 8 {
                    rlee_hi.push(rlee_diag[py * w + px] as f64);
                }
            }
        }
        assert!(
            var_of(&rlee_hi) < var_of(&raw_hi) * 0.25,
            "refined_lee must retain strong homogeneous variance reduction"
        );

        // 2. Sharp 1-px bright point scatterer preservation (no collapse to background).
        let mut pt_plane = vec![0.05f32; pw * ph];
        let cx = pw / 2;
        let cy = ph / 2;
        pt_plane[cy * pw + cx] = 10.0;
        let pt_out = speckle_filter_plane(
            &pt_plane,
            w,
            h,
            SpeckleAlgorithm::RefinedLee { window: 7, looks: 1.0, to_db: false },
        );
        let center_out = pt_out[(cy - pad_h) * w + (cx - pad_h)];
        assert!(center_out > 4.5, "1-px bright scatterer eroded to {center_out}");
    }
}
