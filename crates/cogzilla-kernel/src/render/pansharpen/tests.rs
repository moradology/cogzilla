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
fn pointwise_gain_handles_dim_brovey_and_requires_a_neighborhood_for_hpm() {
    let brovey =
        PansharpenParams::from_weights(PansharpenMethod::Brovey, Some(&[0.25, 0.5, 0.25]), false)
            .unwrap();
    let s = 2.0_f32.powi(-22);
    assert_eq!(
        pansharpen_pixel(s, s, s, None, 2.0 * s, &brovey),
        [2.0 * s; 3]
    );
    let hpm = PansharpenParams::from_weights(PansharpenMethod::Hpm, None, false).unwrap();
    assert!(
        pansharpen_pixel(1.0, 1.0, 1.0, None, 2.0, &hpm)
            .into_iter()
            .all(f32::is_nan)
    );
    let [mut r, mut g, mut b] = [[0.0]; 3];
    pansharpen_hpm_strip(
        [&[1.0]; 3],
        None,
        &[2.0; 9],
        (1, 1, 1),
        &hpm,
        [&mut r, &mut g, &mut b],
    );
    assert_eq!([r, g, b], [[1.0]; 3]);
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
            let edge = if ((x / 4) + (y / 4)) % 2 == 0 {
                1.0
            } else {
                0.45
            };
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
    let mut ms30 = [
        vec![0.0f32; mw * mh],
        vec![0.0f32; mw * mh],
        vec![0.0f32; mw * mh],
    ];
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

    for method in [
        PansharpenMethod::Brovey,
        PansharpenMethod::Ihs,
        PansharpenMethod::Weighted,
    ] {
        let params = PansharpenParams::from_weights(method, None, false).unwrap();
        let (mut or, mut og, mut ob) = (
            vec![0.0f32; w * h],
            vec![0.0f32; w * h],
            vec![0.0f32; w * h],
        );
        pansharpen_scanline(
            [&up_r, &up_g, &up_b],
            Some(&[]),
            &pan,
            &params,
            [&mut or, &mut og, &mut ob],
        );
        let p = psnr_u16(&or, &gt_r, 8000.0);
        assert!(
            p > 35.0 && p - psnr_ms > 8.0,
            "{method:?}: expected PSNR > 35 dB and >8 dB gain over bilinear MS ({psnr_ms:.2}), got {p:.2}"
        );
    }

    // Conjunctive NaN mask + near-zero I guard + 5-band negative NIR weight.
    let p_zero = PansharpenParams::default();
    assert_eq!(
        pansharpen_pixel(0.0, 0.0, 0.0, None, 100.0, &p_zero),
        [0.0, 0.0, 0.0]
    );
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
        let mut ms = [
            vec![0.0f32; mw * mh],
            vec![0.0f32; mw * mh],
            vec![0.0f32; mw * mh],
        ];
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
            [&up_r, &up_g, &up_b],
            Some(&[]),
            &pan_pad,
            (w, h, halo),
            &params,
            [&mut hpm_r, &mut hpm_g, &mut hpm_b],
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
        assert!(
            p > 35.0,
            "factor={factor}: expected HPM PSNR > 35 dB, got {p:.2}"
        );

        // Strip-seam test: 2 strips of 32 rows each with halo collar must match full-frame 100%.
        let sh = h / 2;
        for strip_idx in 0..2 {
            let y0 = strip_idx * sh;
            let s_off = y0 * w;
            let p_off = y0 * pw;
            let p_len = (sh + 2 * halo) * pw;
            let (mut sr, mut sg, mut sb) = (
                vec![0.0f32; w * sh],
                vec![0.0f32; w * sh],
                vec![0.0f32; w * sh],
            );
            pansharpen_hpm_strip(
                [
                    &up_r[s_off..s_off + w * sh],
                    &up_g[s_off..s_off + w * sh],
                    &up_b[s_off..s_off + w * sh],
                ],
                None,
                &pan_pad[p_off..p_off + p_len],
                (w, sh, halo),
                &params,
                [&mut sr, &mut sg, &mut sb],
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
    let (mut or, mut og, mut ob) = (
        vec![0.0f32; w * h],
        vec![0.0f32; w * h],
        vec![0.0f32; w * h],
    );
    pansharpen_hpm_strip(
        [&ms_r, &ms_g, &ms_b],
        None,
        &pan_shadow,
        (w, h, halo),
        &params,
        [&mut or, &mut og, &mut ob],
    );
    assert!(
        or[4] <= 0.1 * 4.0 + 1e-5 && or[4].is_finite(),
        "shadow blowout: {}",
        or[4]
    );

    // Zero-radiance neighborhood returns unmodulated MS (matching Brovey).
    let pan_zero = vec![0.0f32; pw * ph];
    pansharpen_hpm_strip(
        [&ms_r, &ms_g, &ms_b],
        None,
        &pan_zero,
        (w, h, halo),
        &params,
        [&mut or, &mut og, &mut ob],
    );
    assert!((or[4] - 0.1).abs() < 1e-6);

    // Nodata-aware lowpass ignores NaN neighbor while keeping conjunctive NaN at NaN center.
    let mut pan_nan = vec![10.0f32; pw * ph];
    pan_nan[0] = f32::NAN;
    pan_nan[(2 + halo) * pw + (2 + halo)] = f32::NAN;
    pansharpen_hpm_strip(
        [&ms_r, &ms_g, &ms_b],
        None,
        &pan_nan,
        (w, h, halo),
        &params,
        [&mut or, &mut og, &mut ob],
    );
    assert!(
        (or[0] - 0.1).abs() < 1e-5,
        "valid pixel next to NaN neighbor should normalize over valid neighbors"
    );
    assert!(or[8].is_nan(), "NaN center PAN must yield conjunctive NaN");
}

/// Direct nodata-aware `(2r + 1)^2` window mean in f64: the oracle for the box low-pass.
fn lowpass_oracle(pan: &[f32], w: usize, sh: usize, halo: usize, r: usize) -> Vec<f64> {
    let pw = w + 2 * halo;
    let mut out = vec![f64::NAN; w * sh];
    for y in 0..sh {
        for x in 0..w {
            let (mut s, mut c) = (0.0f64, 0u32);
            for yy in y + halo - r..=y + halo + r {
                for xx in x + halo - r..=x + halo + r {
                    let v = pan[yy * pw + xx];
                    if v.is_finite() {
                        s += f64::from(v);
                        c += 1;
                    }
                }
            }
            if c > 0 {
                out[y * w + x] = s / f64::from(c);
            }
        }
    }
    out
}

fn hpm_params(r: usize) -> PansharpenParams {
    let params = PansharpenParams::from_weights(PansharpenMethod::Hpm, None, false)
        .unwrap()
        .with_hpm_ratio((2 * r) as f32);
    assert_eq!(params.hpm_radius(), r);
    params
}

#[test]
fn hpm_extreme_pan_leaving_the_window_does_not_cancel_later_sums() {
    // `PAN [1e20, 0, 1]` with nodata collar: the last window holds only `{0, 1}`, so its
    // low-pass is 0.5 and RGB 1 gains 2x. A sliding `s -= out` sum loses the `1` to `1e20`.
    let params = hpm_params(1);
    for vertical in [false, true] {
        let (w, sh) = if vertical { (1, 3) } else { (3, 1) };
        let mut pan = vec![f32::NAN; (w + 2) * (sh + 2)];
        let at = |i: usize| if vertical { (i + 1) * 3 + 1 } else { 5 + 1 + i };
        for (i, v) in [1e20f32, 0.0, 1.0].into_iter().enumerate() {
            pan[at(i)] = v;
        }
        let ones = [1.0f32; 3];
        let mut out = [[0.0f32; 3]; 3];
        let [or, og, ob] = &mut out;
        pansharpen_hpm_strip(
            [&ones, &ones, &ones],
            None,
            &pan,
            (w, sh, 1),
            &params,
            [or, og, ob],
        );
        for band in &out {
            assert_eq!(band[2], 2.0, "vertical={vertical}: {out:?}");
        }
    }
}

#[test]
fn lowpass_box_matches_direct_sum_oracle_under_extreme_ranges() {
    // xorshift keeps the stress deterministic without a dev-dependency.
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for case in 0..200 {
        let r = 1 + (next() % 16) as usize;
        let halo = r + (next() % 2) as usize;
        let w = 1 + (next() % 40) as usize;
        let sh = 1 + (next() % 40) as usize;
        let (pw, ph) = (w + 2 * halo, sh + 2 * halo);
        let pan: Vec<f32> = (0..pw * ph)
            .map(|_| match next() % 16 {
                0 => 1e20,
                1 => -1e20,
                2 => 3e38,
                3 => f32::NAN,
                _ => (next() % 10_000) as f32 * 0.25,
            })
            .collect();
        let mut lp = vec![0.0f32; w * sh];
        lowpass_pan_box_into(&pan, w, sh, halo, r, &mut lp);
        let oracle = lowpass_oracle(&pan, w, sh, halo, r);
        for (i, (&got, &want)) in lp.iter().zip(&oracle).enumerate() {
            let (x, y) = (i % w, i / w);
            // Error is bounded by the magnitudes inside this pixel's own window only.
            let mut scale = 1.0f64;
            for yy in y + halo - r..=y + halo + r {
                for xx in x + halo - r..=x + halo + r {
                    let v = pan[yy * pw + xx];
                    if v.is_finite() {
                        scale = scale.max(f64::from(v).abs());
                    }
                }
            }
            let ok = if want.is_nan() {
                got.is_nan()
            } else {
                (f64::from(got) - want).abs() <= 1e-6 * scale
            };
            assert!(
                ok,
                "case {case} r={r} {w}x{sh} px ({x},{y}): got {got}, want {want}"
            );
        }
    }
}
