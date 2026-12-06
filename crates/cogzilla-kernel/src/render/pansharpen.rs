//! Scanline and strip pansharpening kernels (`Brovey`, `IHS`, weighted pseudo-PAN, and `HPM`).
//!
//! Operates on co-registered `(R, G, B, [NIR], PAN)` `f32` scanlines upsampled onto the fine
//! panchromatic grid. Pixel validity is strictly conjunctive: a pixel is `NaN` whenever `PAN` or
//! any contributing multispectral band is non-finite (`0` mask disagreement across bands).

pub use cogzilla_raster::{PansharpenMethod, PansharpenParams};

/// Evaluate a single pansharpened pixel `[R_out, G_out, B_out]`. HPM requires
/// neighborhood data and returns NaNs here. Use [`pansharpen_hpm_strip`] for HPM.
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

    match params.method {
        PansharpenMethod::Brovey | PansharpenMethod::Weighted => {
            let pseudo_pan = f64::from(w0) * f64::from(r)
                + f64::from(w1) * f64::from(g)
                + f64::from(w2) * f64::from(b)
                + f64::from(w3) * f64::from(nir_val);
            if pseudo_pan <= 0.0 {
                [r.max(0.0), g.max(0.0), b.max(0.0)]
            } else {
                let gain = f64::from(pan) / pseudo_pan;
                [r, g, b].map(|v| (f64::from(v) * gain) as f32)
            }
        }
        PansharpenMethod::Hpm => [f32::NAN; 3],
        PansharpenMethod::Ihs => {
            let pseudo_pan = w0 * r + w1 * g + w2 * b + w3 * nir_val;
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
    let Some(nout) = w.checked_mul(sh) else {
        out_lp.fill(f32::NAN);
        return;
    };
    if nout == 0 {
        return;
    }
    let Some((pw, _ph, npad)) = super::checked_halo_dims(w, sh, halo) else {
        let n = out_lp.len().min(nout);
        out_lp[..n].fill(f32::NAN);
        return;
    };
    if pan_padded.len() < npad || out_lp.len() < nout {
        let n = out_lp.len().min(nout);
        out_lp[..n].fill(f32::NAN);
        return;
    }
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
pub fn pansharpen_hpm_strip(
    rgb: [&[f32]; 3],
    nir: Option<&[f32]>,
    pan_padded: &[f32],
    (w, sh, halo): (usize, usize, usize),
    params: &PansharpenParams,
    out_rgb: [&mut [f32]; 3],
) {
    let [r, g, b] = rgb;
    let [out_r, out_g, out_b] = out_rgb;
    let Some(npix) = w.checked_mul(sh) else {
        out_r.fill(f32::NAN);
        out_g.fill(f32::NAN);
        out_b.fill(f32::NAN);
        return;
    };
    if npix == 0 {
        return;
    }
    let Some((pw, _ph, npad)) = super::checked_halo_dims(w, sh, halo) else {
        let nr = out_r.len().min(npix);
        let ng = out_g.len().min(npix);
        let nb = out_b.len().min(npix);
        out_r[..nr].fill(f32::NAN);
        out_g[..ng].fill(f32::NAN);
        out_b[..nb].fill(f32::NAN);
        return;
    };
    let inputs_ok = r.len() >= npix
        && g.len() >= npix
        && b.len() >= npix
        && pan_padded.len() >= npad
        && out_r.len() >= npix
        && out_g.len() >= npix
        && out_b.len() >= npix
        && (!params.has_nir || nir.is_some_and(|n| n.len() >= npix));
    if !inputs_ok {
        let nr = out_r.len().min(npix);
        let ng = out_g.len().min(npix);
        let nb = out_b.len().min(npix);
        out_r[..nr].fill(f32::NAN);
        out_g[..ng].fill(f32::NAN);
        out_b[..nb].fill(f32::NAN);
        return;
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
pub fn pansharpen_scanline(
    rgb: [&[f32]; 3],
    nir: Option<&[f32]>,
    pan: &[f32],
    params: &PansharpenParams,
    out_rgb: [&mut [f32]; 3],
) {
    let [r, g, b] = rgb;
    let [out_r, out_g, out_b] = out_rgb;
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
mod tests;
