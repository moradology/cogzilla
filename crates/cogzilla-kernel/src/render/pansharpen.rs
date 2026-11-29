//! Scanline pansharpening kernels (`Brovey`, `IHS`, and weighted pseudo-panchromatic).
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
}

impl PansharpenMethod {
    /// Parse a method name or alias (`"brovey"`, `"ihs"`, `"weighted"`, `"vey"`), ASCII case-insensitive.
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
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Brovey => "brovey",
            Self::Ihs => "ihs",
            Self::Weighted => "weighted",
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
}

impl Default for PansharpenParams {
    fn default() -> Self {
        Self {
            method: PansharpenMethod::Brovey,
            weights: [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0],
            has_nir: false,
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
        })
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
        PansharpenMethod::Brovey | PansharpenMethod::Weighted => {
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
}
