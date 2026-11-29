//! Scanline and strip pansharpening kernels (`Brovey`, `IHS`, weighted pseudo-PAN, and `HPM`).
//!
//! Operates on co-registered `(R, G, B, [NIR], PAN)` `f32` scanlines upsampled onto the fine
//! panchromatic grid. Pixel validity is strictly conjunctive: a pixel is `NaN` whenever `PAN` or
//! any contributing multispectral band is non-finite (`0` mask disagreement across bands).

/// Supported pansharpening intensity-injection methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PansharpenMethod {
    /// Classic multiplicative Brovey ratio: `OUT_i = MS_i * PAN / I`.
    Brovey,
    /// Generalized Intensity-Hue-Saturation additive injection: `OUT_i = MS_i + (PAN - I)`.
    Ihs,
    /// Weighted pseudo-panchromatic multiplicative injection (supports 4th NIR weight).
    Weighted,
    /// High-Pass Modulation: `OUT_i = MS_i * PAN / (PAN_lowpass + eps)`.
    Hpm,
}

impl PansharpenMethod {
    /// Parse a method name or alias (`"brovey"`, `"ihs"`, `"weighted"`, `"vey"`, `"hpm"`), ASCII case-insensitive.
    pub fn from_str_opt(s: &str) -> Option<Self> {
        let b = s.as_bytes();
        if b.len() > 16 {
            return None;
        }
        let mut buf = [0u8; 16];
        for (dst, &src) in buf.iter_mut().zip(b) {
            *dst = src.to_ascii_lowercase();
        }
        match std::str::from_utf8(&buf[..b.len()]).ok()? {
            "brovey" => Some(Self::Brovey),
            "ihs" => Some(Self::Ihs),
            "weighted" | "vey" => Some(Self::Weighted),
            "hpm" => Some(Self::Hpm),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Brovey => "brovey",
            Self::Ihs => "ihs",
            Self::Weighted => "weighted",
            Self::Hpm => "hpm",
        }
    }
}

/// Validated parameters for multi-band / multi-asset pansharpening.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PansharpenParams {
    pub method: PansharpenMethod,
    /// Normalized channel weights over `[R, G, B, NIR]` summing to `1.0`.
    pub weights: [f32; 4],
    /// `true` when 4 multispectral bands `[R, G, B, NIR]` + `PAN` are supplied (`5` total inputs).
    pub has_nir: bool,
    /// MS-to-PAN GSD ratio (`>= 1.0`, default `2.0`) used by [`PansharpenMethod::Hpm`].
    pub hpm_ratio: f32,
}

impl Default for PansharpenParams {
    fn default() -> Self {
        Self {
            method: PansharpenMethod::Brovey,
            weights: [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0],
            has_nir: false,
            hpm_ratio: 0.0,
        }
    }
}

impl PansharpenParams {
    /// Construct normalized parameters for `3` (`[R, G, B]`) or `4` (`[R, G, B, NIR]`) MS bands.
    pub fn from_weights(method: PansharpenMethod, weights: Option<&[f32]>, has_nir: bool) -> Result<Self, String> {
        let expected = if has_nir { 4 } else { 3 };
        let mut w = [0.0f32; 4];
        match weights {
            Some(slice) => {
                if slice.len() != expected {
                    return Err(format!(
                        "pansharpen weights length ({}) must match multispectral band count ({expected})",
                        slice.len()
                    ));
                }
                if slice.iter().any(|x| !x.is_finite()) {
                    return Err("pansharpen weights must all be finite numbers".into());
                }
                let sum: f64 = slice.iter().map(|&x| f64::from(x)).sum();
                if !sum.is_finite() || sum <= 1e-6 {
                    return Err("sum of pansharpen weights must be strictly positive".into());
                }
                for (dst, &src) in w.iter_mut().zip(slice) {
                    *dst = (f64::from(src) / sum) as f32;
                }
            }
            None => {
                if has_nir {
                    w = [0.25, 0.25, 0.25, 0.25];
                } else {
                    w = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0];
                }
            }
        }
        Ok(Self {
            method,
            weights: w,
            has_nir,
            hpm_ratio: 0.0,
        })
    }

    /// Override the MS-to-PAN GSD ratio (`1.0..=32.0`) used by [`PansharpenMethod::Hpm`].
    #[inline]
    pub fn with_hpm_ratio(mut self, ratio: f32) -> Self {
        if ratio.is_finite() && ratio >= 1.0 {
            self.hpm_ratio = ratio.clamp(1.0, 32.0);
        }
        self
    }

    /// Derive an equivalent MS-to-PAN GSD ratio from an explicit Gaussian low-pass `sigma`.
    #[inline]
    pub fn with_hpm_sigma(mut self, sigma: f32) -> Self {
        if sigma.is_finite() && sigma > 0.0 {
            let box_r = (1.732_050_8 * sigma - 0.5).round().clamp(1.0, 16.0);
            self.hpm_ratio = (box_r * 2.0).clamp(1.0, 32.0);
        }
        self
    }

    /// Low-pass box filter half-width in PAN pixels (`0` for pointwise methods, `>= 1` for `Hpm`).
    #[inline]
    pub fn hpm_radius(self) -> usize {
        if self.method != PansharpenMethod::Hpm {
            return 0;
        }
        let ratio = if self.hpm_ratio >= 1.0 { self.hpm_ratio } else { 2.0 };
        ((ratio * 0.5).round() as usize).clamp(1, 16)
    }

    /// Halo collar in PAN pixels required on all 4 sides of the PAN strip/tile (`hpm_radius()`).
    #[inline]
    pub fn hpm_halo(self) -> usize {
        self.hpm_radius()
    }
}

/// Evaluate a single pansharpened pixel `[R_out, G_out, B_out]`.
#[inline(always)]
pub fn pansharpen_pixel(
    r: f32,
    g: f32,
    b: f32,
    nir: Option<f32>,
    pan: f32,
    params: &PansharpenParams,
) -> [f32; 3] {
    if !r.is_finite() || !g.is_finite() || !b.is_finite() || !pan.is_finite() {
        return [f32::NAN; 3];
    }
    let nir_val = if params.has_nir {
        let Some(nv) = nir else {
            return [f32::NAN; 3];
        };
        if !nv.is_finite() {
            return [f32::NAN; 3];
        }
        nv
    } else {
        0.0
    };

    let [w0, w1, w2, w3] = params.weights;
    let pseudo_pan = w0 * r + w1 * g + w2 * b + w3 * nir_val;

    match params.method {
        PansharpenMethod::Brovey | PansharpenMethod::Weighted | PansharpenMethod::Hpm => {
            if pseudo_pan <= 1e-6 {
                [r.max(0.0), g.max(0.0), b.max(0.0)]
            } else {
                let gain = pan / pseudo_pan;
                [r * gain, g * gain, b * gain]
            }
        }
        PansharpenMethod::Ihs => {
            let delta = pan - pseudo_pan;
            if r >= 0.0 && g >= 0.0 && b >= 0.0 && pan >= 0.0 {
                [(r + delta).max(0.0), (g + delta).max(0.0), (b + delta).max(0.0)]
            } else {
                [r + delta, g + delta, b + delta]
            }
        }
    }
}

/// Separable $O(1)/\text{px}$ nodata-aware `(2*radius + 1) x (2*radius + 1)` box low-pass
/// over a halo-padded `(w + 2*halo) x (sh + 2*halo)` `PAN` buffer into an `out_lp` slice of
/// size `w * sh`.
pub fn lowpass_pan_box_into(
    pan_padded: &[f32],
    w: usize,
    sh: usize,
    halo: usize,
    radius: usize,
    out_lp: &mut [f32],
) {
    if w == 0 || sh == 0 {
        return;
    }
    let pw = w + 2 * halo;
    let ph = sh + 2 * halo;
    assert!(pan_padded.len() >= pw * ph && out_lp.len() >= w * sh);
    let r = radius.min(halo);
    if r == 0 {
        for y in 0..sh {
            let src = (y + halo) * pw + halo;
            let dst = y * w;
            out_lp[dst..dst + w].copy_from_slice(&pan_padded[src..src + w]);
        }
        return;
    }

    // Horizontal sliding sum/count over rows `[halo - r .. halo + sh + r]`.
    let y_start = halo - r;
    let inter_h = sh + 2 * r;
    let mut h_sum = vec![0.0f64; inter_h * w];
    let mut h_cnt = vec![0u32; inter_h * w];
    let win_w = 2 * r + 1;
    let x_start = halo - r;

    for iy in 0..inter_h {
        let src_row = (y_start + iy) * pw;
        let dst_row = iy * w;
        let mut s = 0.0f64;
        let mut c = 0u32;
        for dx in 0..win_w {
            let v = pan_padded[src_row + x_start + dx];
            if v.is_finite() {
                s += f64::from(v);
                c += 1;
            }
        }
        h_sum[dst_row] = s;
        h_cnt[dst_row] = c;
        for x in 1..w {
            let v_out = pan_padded[src_row + x_start + x - 1];
            if v_out.is_finite() {
                s -= f64::from(v_out);
                c -= 1;
            }
            let v_in = pan_padded[src_row + x_start + x + win_w - 1];
            if v_in.is_finite() {
                s += f64::from(v_in);
                c += 1;
            }
            h_sum[dst_row + x] = s;
            h_cnt[dst_row + x] = c;
        }
    }

    // Vertical sliding sum/count across columns `0..w`.
    for x in 0..w {
        let mut vs = 0.0f64;
        let mut vc = 0u32;
        for dy in 0..win_w {
            let idx = dy * w + x;
            vs += h_sum[idx];
            vc += h_cnt[idx];
        }
        out_lp[x] = if vc > 0 { (vs / f64::from(vc)) as f32 } else { f32::NAN };
        for y in 1..sh {
            let out_idx = (y - 1) * w + x;
            let in_idx = (y + win_w - 1) * w + x;
            vs += h_sum[in_idx] - h_sum[out_idx];
            vc = vc + h_cnt[in_idx] - h_cnt[out_idx];
            out_lp[y * w + x] = if vc > 0 { (vs / f64::from(vc)) as f32 } else { f32::NAN };
        }
    }
}

/// Apply High-Pass Modulation (`method == "hpm"`) on `w x sh` MS strips using a halo-padded
/// `(w + 2*halo) x (sh + 2*halo)` `PAN` strip, with nodata-aware low-pass normalization and
/// scale-invariant dark-shadow ratio clamping.
#[allow(clippy::too_many_arguments)]
pub fn pansharpen_hpm_strip(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    nir: Option<&[f32]>,
    pan_padded: &[f32],
    w: usize,
    sh: usize,
    halo: usize,
    params: &PansharpenParams,
    out_r: &mut [f32],
    out_g: &mut [f32],
    out_b: &mut [f32],
) {
    let npix = w * sh;
    if npix == 0 {
        return;
    }
    let pw = w + 2 * halo;
    let ph = sh + 2 * halo;
    assert!(
        r.len() >= npix
            && g.len() >= npix
            && b.len() >= npix
            && pan_padded.len() >= pw * ph
            && out_r.len() >= npix
            && out_g.len() >= npix
            && out_b.len() >= npix
    );
    if params.has_nir {
        assert!(nir.is_some_and(|n| n.len() >= npix));
    }

    let mut pan_lp = vec![0.0f32; npix];
    lowpass_pan_box_into(pan_padded, w, sh, halo, params.hpm_radius(), &mut pan_lp);

    let nir_slice = if params.has_nir { nir } else { None };
    for y in 0..sh {
        let row_off = y * w;
        let pan_row = (y + halo) * pw + halo;
        for x in 0..w {
            let i = row_off + x;
            let rv = r[i];
            let gv = g[i];
            let bv = b[i];
            let pv = pan_padded[pan_row + x];
            let nir_ok = nir_slice.is_none_or(|n| n[i].is_finite());
            if !rv.is_finite() || !gv.is_finite() || !bv.is_finite() || !pv.is_finite() || !nir_ok
            {
                out_r[i] = f32::NAN;
                out_g[i] = f32::NAN;
                out_b[i] = f32::NAN;
                continue;
            }
            let lp = pan_lp[i];
            if !lp.is_finite() || lp <= 1e-6 {
                out_r[i] = rv.max(0.0);
                out_g[i] = gv.max(0.0);
                out_b[i] = bv.max(0.0);
            } else {
                // Scale-invariant shadow-guard clamp prevents division spikes adjacent to zero/shadow.
                let gain = (pv / lp).clamp(0.0, 4.0);
                out_r[i] = rv * gain;
                out_g[i] = gv * gain;
                out_b[i] = bv * gain;
            }
        }
    }
}

/// Fuse a scanline of co-registered `(R, G, B, [NIR], PAN)` slices into `(out_r, out_g, out_b)`.
#[allow(clippy::too_many_arguments)]
pub fn pansharpen_scanline(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    nir: Option<&[f32]>,
    pan: &[f32],
    params: &PansharpenParams,
    out_r: &mut [f32],
    out_g: &mut [f32],
    out_b: &mut [f32],
) {
    let n = r
        .len()
        .min(g.len())
        .min(b.len())
        .min(pan.len())
        .min(out_r.len())
        .min(out_g.len())
        .min(out_b.len())
        .min(nir.map_or(usize::MAX, <[f32]>::len));
    match nir {
        Some(nir_row) if params.has_nir => {
            for i in 0..n {
                let [ro, go, bo] = pansharpen_pixel(r[i], g[i], b[i], Some(nir_row[i]), pan[i], params);
                out_r[i] = ro;
                out_g[i] = go;
                out_b[i] = bo;
            }
        }
        _ => {
            for i in 0..n {
                let [ro, go, bo] = pansharpen_pixel(r[i], g[i], b[i], None, pan[i], params);
                out_r[i] = ro;
                out_g[i] = go;
                out_b[i] = bo;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn psnr_u16(a: &[f32], b: &[f32], peak: f32) -> f64 {
        let mut mse = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            let d = f64::from(x - y);
            mse += d * d;
        }
        mse /= a.len().max(1) as f64;
        if mse <= 1e-12 {
            99.0
        } else {
            10.0 * (f64::from(peak) * f64::from(peak) / mse).log10()
        }
    }

    #[test]
    fn synthetic_2x_pansharpening_recovers_sharp_edges_and_nan_mask() {
        // 64x64 15m ground truth RGB with sharp diagonal + square features and correlated colors.
        let w = 64usize;
        let h = 64usize;
        let mut gt_r = vec![0.0f32; w * h];
        let mut gt_g = vec![0.0f32; w * h];
        let mut gt_b = vec![0.0f32; w * h];
        let mut pan = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let edge = if ((x / 4) + (y / 4)) % 2 == 0 { 1.0 } else { 0.45 };
                let fine = 1.0 + 0.35 * ((x as f32) * 0.7).sin() * ((y as f32) * 0.55).cos();
                let base = 4000.0 * edge * fine + 1200.0;
                // Distinct consistent color chroma [1.2, 1.0, 0.8]
                let r = base * 1.2;
                let g = base * 1.0;
                let b = base * 0.8;
                let idx = y * w + x;
                gt_r[idx] = r;
                gt_g[idx] = g;
                gt_b[idx] = b;
                pan[idx] = (r + g + b) / 3.0;
            }
        }

        // Degrade to 30m (2x2 box average) and bilinearly upsample back to 15m grid.
        let mw = w / 2;
        let mh = h / 2;
        let mut ms30 = [vec![0.0f32; mw * mh], vec![0.0f32; mw * mh], vec![0.0f32; mw * mh]];
        for my in 0..mh {
            for mx in 0..mw {
                for (c, gt) in [&gt_r, &gt_g, &gt_b].iter().enumerate() {
                    let s = gt[(2 * my) * w + 2 * mx]
                        + gt[(2 * my) * w + 2 * mx + 1]
                        + gt[(2 * my + 1) * w + 2 * mx]
                        + gt[(2 * my + 1) * w + 2 * mx + 1];
                    ms30[c][my * mw + mx] = s * 0.25;
                }
            }
        }
        let sample_ms = |plane: &[f32], x: usize, y: usize| -> f32 {
            let fx = (x as f32 + 0.5) * 0.5 - 0.5;
            let fy = (y as f32 + 0.5) * 0.5 - 0.5;
            let x0 = (fx.floor() as isize).clamp(0, mw as isize - 1) as usize;
            let y0 = (fy.floor() as isize).clamp(0, mh as isize - 1) as usize;
            let x1 = (x0 + 1).min(mw - 1);
            let y1 = (y0 + 1).min(mh - 1);
            let wx = (fx - x0 as f32).clamp(0.0, 1.0);
            let wy = (fy - y0 as f32).clamp(0.0, 1.0);
            let a = plane[y0 * mw + x0] * (1.0 - wx) + plane[y0 * mw + x1] * wx;
            let b = plane[y1 * mw + x0] * (1.0 - wx) + plane[y1 * mw + x1] * wx;
            a * (1.0 - wy) + b * wy
        };
        let mut up_r = vec![0.0f32; w * h];
        let mut up_g = vec![0.0f32; w * h];
        let mut up_b = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                up_r[idx] = sample_ms(&ms30[0], x, y);
                up_g[idx] = sample_ms(&ms30[1], x, y);
                up_b[idx] = sample_ms(&ms30[2], x, y);
            }
        }
        let psnr_ms = psnr_u16(&up_r, &gt_r, 8000.0);

        for method in [PansharpenMethod::Brovey, PansharpenMethod::Ihs, PansharpenMethod::Weighted] {
            let params = PansharpenParams::from_weights(method, None, false).unwrap();
            let (mut or, mut og, mut ob) = (vec![0.0f32; w * h], vec![0.0f32; w * h], vec![0.0f32; w * h]);
            pansharpen_scanline(&up_r, &up_g, &up_b, None, &pan, &params, &mut or, &mut og, &mut ob);
            let p = psnr_u16(&or, &gt_r, 8000.0);
            assert!(
                p > 35.0 && p - psnr_ms > 8.0,
                "{method:?}: expected PSNR > 35 dB and >8 dB gain over bilinear MS ({psnr_ms:.2}), got {p:.2}"
            );
        }

        // Conjunctive NaN mask + near-zero I guard + 5-band negative NIR weight.
        let p_zero = PansharpenParams::default();
        assert_eq!(pansharpen_pixel(0.0, 0.0, 0.0, None, 100.0, &p_zero), [0.0, 0.0, 0.0]);
        assert!(pansharpen_pixel(1.0, 2.0, f32::NAN, None, 5.0, &p_zero)[0].is_nan());
        assert!(pansharpen_pixel(1.0, 2.0, 3.0, None, f32::NAN, &p_zero)[0].is_nan());

        let p_nir = PansharpenParams::from_weights(
            PansharpenMethod::Weighted,
            Some(&[0.4, 0.4, 0.4, -0.2]),
            true,
        )
        .unwrap();
        let out_nir = pansharpen_pixel(100.0, 100.0, 100.0, Some(300.0), 120.0, &p_nir);
        // I = 0.4*(300) - 0.2*(300) = 60 -> gain = 120/60 = 2.0 -> [200, 200, 200]
        assert!((out_nir[0] - 200.0).abs() < 1e-4, "out_nir={out_nir:?}");
    }

    #[test]
    fn hpm_preserves_2x_4x_spectral_ratios_and_is_seamless_and_shadow_safe() {
        let w = 64usize;
        let h = 64usize;
        for factor in [2usize, 4usize] {
            let params = PansharpenParams::from_weights(PansharpenMethod::Hpm, None, false)
                .unwrap()
                .with_hpm_ratio(factor as f32);
            let halo = params.hpm_halo();
            let pw = w + 2 * halo;
            let ph = h + 2 * halo;

            // Construct synthetic vegetation + water + bright rooftop scene where PAN is
            // skewed away from (R + G + B)/3 (e.g. NIR-influenced PAN) so Brovey/IHS would
            // shift chromaticity while HPM preserves exact MS spectral ratios.
            let mut gt_r = vec![0.0f32; pw * ph];
            let mut gt_g = vec![0.0f32; pw * ph];
            let mut gt_b = vec![0.0f32; pw * ph];
            let mut pan_pad = vec![0.0f32; pw * ph];
            for py in 0..ph {
                for px in 0..pw {
                    let veg = px < pw / 2;
                    let fine = 1.0 + 0.18 * ((px as f32) * 0.45).sin() * ((py as f32) * 0.35).cos();
                    let (cr, cg, cb, pan_mul) = if veg {
                        (0.4, 1.3, 0.3, 1.8)
                    } else {
                        (0.2, 0.4, 1.1, 0.7)
                    };
                    let base = 3000.0 * fine;
                    gt_r[py * pw + px] = base * cr;
                    gt_g[py * pw + px] = base * cg;
                    gt_b[py * pw + px] = base * cb;
                    pan_pad[py * pw + px] = base * pan_mul;
                }
            }

            // Downsample MS by `factor` and bilinearly upsample back to core `w x h`.
            let mw = w / factor;
            let mh = h / factor;
            let mut ms = [vec![0.0f32; mw * mh], vec![0.0f32; mw * mh], vec![0.0f32; mw * mh]];
            let norm = 1.0 / ((factor * factor) as f32);
            for my in 0..mh {
                for mx in 0..mw {
                    for (c, gt) in [&gt_r, &gt_g, &gt_b].iter().enumerate() {
                        let mut acc = 0.0f32;
                        for dy in 0..factor {
                            for dx in 0..factor {
                                let gx = halo + mx * factor + dx;
                                let gy = halo + my * factor + dy;
                                acc += gt[gy * pw + gx];
                            }
                        }
                        ms[c][my * mw + mx] = acc * norm;
                    }
                }
            }
            let sample_ms = |plane: &[f32], x: usize, y: usize| -> f32 {
                let fx = (x as f32 + 0.5) / (factor as f32) - 0.5;
                let fy = (y as f32 + 0.5) / (factor as f32) - 0.5;
                let x0 = (fx.floor() as isize).clamp(0, mw as isize - 1) as usize;
                let y0 = (fy.floor() as isize).clamp(0, mh as isize - 1) as usize;
                let x1 = (x0 + 1).min(mw - 1);
                let y1 = (y0 + 1).min(mh - 1);
                let wx = (fx - x0 as f32).clamp(0.0, 1.0);
                let wy = (fy - y0 as f32).clamp(0.0, 1.0);
                let a = plane[y0 * mw + x0] * (1.0 - wx) + plane[y0 * mw + x1] * wx;
                let b = plane[y1 * mw + x0] * (1.0 - wx) + plane[y1 * mw + x1] * wx;
                a * (1.0 - wy) + b * wy
            };
            let mut up_r = vec![0.0f32; w * h];
            let mut up_g = vec![0.0f32; w * h];
            let mut up_b = vec![0.0f32; w * h];
            for y in 0..h {
                for x in 0..w {
                    up_r[y * w + x] = sample_ms(&ms[0], x, y);
                    up_g[y * w + x] = sample_ms(&ms[1], x, y);
                    up_b[y * w + x] = sample_ms(&ms[2], x, y);
                }
            }

            let mut hpm_r = vec![0.0f32; w * h];
            let mut hpm_g = vec![0.0f32; w * h];
            let mut hpm_b = vec![0.0f32; w * h];
            pansharpen_hpm_strip(
                &up_r,
                &up_g,
                &up_b,
                None,
                &pan_pad,
                w,
                h,
                halo,
                &params,
                &mut hpm_r,
                &mut hpm_g,
                &mut hpm_b,
            );

            // Check PSNR against truth (away from the 2px land/water step) AND spectral ratio preservation.
            let mut core_gt_g = Vec::new();
            let mut core_hpm_g = Vec::new();
            for y in 4..(h - 4) {
                for x in 4..(w - 4) {
                    if (x as isize - (w as isize) / 2).abs() > 4 {
                        core_gt_g.push(gt_g[(y + halo) * pw + (x + halo)]);
                        core_hpm_g.push(hpm_g[y * w + x]);
                    }
                    // HPM strictly multiplies [r, g, b] by one scalar gain, preserving R/G ratio exactly.
                    let i = y * w + x;
                    let ratio_in = up_r[i] / up_g[i];
                    let ratio_out = hpm_r[i] / hpm_g[i];
                    assert!(
                        (ratio_in - ratio_out).abs() < 1e-5,
                        "factor={factor} ({x},{y}) spectral ratio shifted: {ratio_in} -> {ratio_out}"
                    );
                }
            }
            let p = psnr_u16(&core_hpm_g, &core_gt_g, 6000.0);
            assert!(p > 35.0, "factor={factor}: expected HPM PSNR > 35 dB, got {p:.2}");

            // Strip-seam test: 2 strips of 32 rows each with halo collar must match full-frame 100%.
            let sh = h / 2;
            for strip_idx in 0..2 {
                let y0 = strip_idx * sh;
                let s_off = y0 * w;
                let p_off = y0 * pw;
                let p_len = (sh + 2 * halo) * pw;
                let (mut sr, mut sg, mut sb) = (vec![0.0f32; w * sh], vec![0.0f32; w * sh], vec![0.0f32; w * sh]);
                pansharpen_hpm_strip(
                    &up_r[s_off..s_off + w * sh],
                    &up_g[s_off..s_off + w * sh],
                    &up_b[s_off..s_off + w * sh],
                    None,
                    &pan_pad[p_off..p_off + p_len],
                    w,
                    sh,
                    halo,
                    &params,
                    &mut sr,
                    &mut sg,
                    &mut sb,
                );
                for i in 0..(w * sh) {
                    assert!(
                        (sr[i] - hpm_r[s_off + i]).abs() == 0.0
                            && (sg[i] - hpm_g[s_off + i]).abs() == 0.0
                            && (sb[i] - hpm_b[s_off + i]).abs() == 0.0,
                        "strip {strip_idx} px {i} differed from full frame"
                    );
                }
            }
        }

        // Dark-shadow / near-zero radiance guard across both [0, 1] reflectance and u16 DN.
        let params = PansharpenParams::from_weights(PansharpenMethod::Hpm, None, false)
            .unwrap()
            .with_hpm_ratio(2.0);
        let halo = params.hpm_halo();
        let (w, h) = (3usize, 3usize);
        let (pw, ph) = (w + 2 * halo, h + 2 * halo);
        let mut pan_shadow = vec![0.0f32; pw * ph];
        // Center pixel is bright 0.25 next to 0.0 shadow (pan_lp = 0.25 / 9 = 0.0277 -> clamped or <=4).
        // Also test near-zero pan_lp = 1e-4 vs center pan = 0.25 -> gain capped at 4.0 (no 2500x spike!).
        pan_shadow.fill(1e-5);
        pan_shadow[(1 + halo) * pw + (1 + halo)] = 0.25;
        let ms_r = vec![0.1f32; w * h];
        let ms_g = vec![0.1f32; w * h];
        let ms_b = vec![0.1f32; w * h];
        let (mut or, mut og, mut ob) = (vec![0.0f32; w * h], vec![0.0f32; w * h], vec![0.0f32; w * h]);
        pansharpen_hpm_strip(&ms_r, &ms_g, &ms_b, None, &pan_shadow, w, h, halo, &params, &mut or, &mut og, &mut ob);
        assert!(or[4] <= 0.1 * 4.0 + 1e-5 && or[4].is_finite(), "shadow blowout: {}", or[4]);

        // Zero-radiance neighborhood returns unmodulated MS (matching Brovey).
        let pan_zero = vec![0.0f32; pw * ph];
        pansharpen_hpm_strip(&ms_r, &ms_g, &ms_b, None, &pan_zero, w, h, halo, &params, &mut or, &mut og, &mut ob);
        assert!((or[4] - 0.1).abs() < 1e-6);

        // Nodata-aware lowpass ignores NaN neighbor while keeping conjunctive NaN at NaN center.
        let mut pan_nan = vec![10.0f32; pw * ph];
        pan_nan[0] = f32::NAN;
        pan_nan[(2 + halo) * pw + (2 + halo)] = f32::NAN;
        pansharpen_hpm_strip(&ms_r, &ms_g, &ms_b, None, &pan_nan, w, h, halo, &params, &mut or, &mut og, &mut ob);
        assert!((or[0] - 0.1).abs() < 1e-5, "valid pixel next to NaN neighbor should normalize over valid neighbors");
        assert!(or[8].is_nan(), "NaN center PAN must yield conjunctive NaN");
    }
}
