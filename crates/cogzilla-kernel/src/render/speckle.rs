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
            SpeckleAlgorithm::Lee { .. } => {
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
            for sx in 0..pad_w {
                let v = to_f64(padded[src_row + sx]);
                if v.is_finite() {
                    let d = v - mu0;
                    row_s += d;
                    row_q += d * d;
                    row_c += 1;
                }
                sat_sum[cur_row + sx + 1] = sat_sum[prev_row + sx + 1] + row_s;
                sat_sq[cur_row + sx + 1] = sat_sq[prev_row + sx + 1] + row_q;
                sat_cnt[cur_row + sx + 1] = sat_cnt[prev_row + sx + 1] + row_c;
            }
        }

        let max_sx = pad_w - 1;
        let max_sy = pad_h - 1;
        for py in 0..out_h {
            let sy = (offset_y + py).min(max_sy);
            let y0 = sy.saturating_sub(h);
            let y1 = (sy + h).min(max_sy);
            let r0 = y0 * stride;
            let r1 = (y1 + 1) * stride;
            let out_row = py * out_w;
            let src_row = sy * pad_w;
            for px in 0..out_w {
                let sx = (offset_x + px).min(max_sx);
                let x0 = sx.saturating_sub(h);
                let x1 = (sx + h).min(max_sx);
                let n = sat_cnt[r1 + x1 + 1] + sat_cnt[r0 + x0] - sat_cnt[r1 + x0]
                    - sat_cnt[r0 + x1 + 1];
                let s = sat_sum[r1 + x1 + 1] + sat_sum[r0 + x0] - sat_sum[r1 + x0]
                    - sat_sum[r0 + x1 + 1];
                let q = sat_sq[r1 + x1 + 1] + sat_sq[r0 + x0] - sat_sq[r1 + x0]
                    - sat_sq[r0 + x1 + 1];
                let z = to_f64(padded[src_row + sx]);
                write_out(out_row + px, eval_speckle_pixel(z, s, q, n, mu0, alg));
            }
        }
    });
}

/// Apply O(1)/px speckle filtering from a halo-padded `(out_w + 2*h) x (out_h + 2*h)` plane
/// into an `out_w x out_h` output buffer.
pub fn speckle_filter_plane_into(
    padded: &[f32],
    out_w: usize,
    out_h: usize,
    alg: SpeckleAlgorithm,
    out: &mut [f32],
) {
    let h = alg.halo_pixels();
    let pw = out_w + 2 * h;
    let ph = out_h + 2 * h;
    assert!(padded.len() >= pw * ph && out.len() >= out_w * out_h);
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
    let mut out = vec![f32::NAN; out_w * out_h];
    speckle_filter_plane_into(padded, out_w, out_h, alg, &mut out);
    out
}

/// Apply O(1)/px speckle filtering directly on an unpadded `w x h` plane (clamping window
/// rectangles along raster borders).
pub fn speckle_filter_unpadded(plane: &[f32], w: usize, h: usize, alg: SpeckleAlgorithm) -> Vec<f32> {
    assert!(plane.len() >= w * h);
    let mut out = vec![f32::NAN; w * h];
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
    let out_w = pad_w.saturating_sub(2 * buffer);
    let out_h = pad_h.saturating_sub(2 * buffer);
    let mut out = vec![f64::NAN; out_w * out_h];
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
    if srcs.is_empty() || srcs.iter().all(|s| s.all_nodata) {
        let out_bands = if matches!(post, Some(SpectralExpr::SarRgb)) || (post.is_none() && srcs.len() >= 3) {
            3
        } else {
            1
        };
        return empty_tile_bytes(N as u32, single_style.format, out_bands);
    }

    // Never apply dB before SarRgb / Db / multi-band ratio compositing.
    let filter_alg = if post.is_some() && alg.to_db() {
        match alg {
            SpeckleAlgorithm::Lee { window, looks, .. } => {
                SpeckleAlgorithm::Lee { window, looks, to_db: false }
            }
            SpeckleAlgorithm::GammaMap { window, looks, .. } => {
                SpeckleAlgorithm::GammaMap { window, looks, to_db: false }
            }
        }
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
}
