use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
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
fn lee_uses_local_moments_and_is_invariant_to_power_units() {
    let alg = SpeckleAlgorithm::Lee {
        window: 3,
        looks: 1.0,
        to_db: false,
    };
    let row = [2.0_f32.powi(30), 0.0, 9.0, 0.0];
    assert_eq!(speckle_filter_unpadded(&row, 4, 1, alg)[2], 6.0);
    for s in [1.0, 2.0_f32.powi(-42)] {
        let mut patch = [0.0; 9];
        patch[4] = 9.0 * s;
        assert_eq!(speckle_filter_plane(&patch, 1, 1, alg), [8.0 * s]);
    }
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
        SpeckleAlgorithm::Lee {
            window: 7,
            looks: 1.0,
            to_db: false,
        },
        SpeckleAlgorithm::GammaMap {
            window: 7,
            looks: 1.0,
            to_db: false,
        },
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
        assert!(
            (m_l - mean_raw_l).abs() < 0.01,
            "{:?}: left mean {m_l} vs {mean_raw_l}",
            alg
        );
        assert!(
            (m_r - mean_raw_r).abs() < 0.10,
            "{:?}: right mean {m_r} vs {mean_raw_r}",
            alg
        );
        assert!(
            v_l < var_raw_l * 0.20,
            "{:?}: left var {v_l} vs raw {var_raw_l}",
            alg
        );
        assert!(
            v_r < var_raw_r * 0.25,
            "{:?}: right var {v_r} vs raw {var_raw_r}",
            alg
        );
        // Edge transition across the coastline column mean stays crisp (far above a uniform blur).
        let step_l = (0..h).map(|y| out[y * w + (w / 2 - 2)] as f64).sum::<f64>() / h as f64;
        let step_r = (0..h).map(|y| out[y * w + (w / 2 + 1)] as f64).sum::<f64>() / h as f64;
        assert!(
            step_r - step_l > 0.35,
            "{:?}: edge contrast eroded ({step_l} -> {step_r})",
            alg
        );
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
    let alg = SpeckleAlgorithm::Lee {
        window: 5,
        looks: 2.0,
        to_db: false,
    };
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
            // Compute directly against local variance around mu.
            let var = sq / cnt as f64;
            let cu2 = 1.0 / 2.0;
            let want = if mu <= 0.0 || var == 0.0 {
                if mu > 0.0 || z <= 0.0 { mu } else { z }
            } else {
                let k = ((var - mu * mu * cu2) / var).clamp(0.0, 1.0);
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
    let fallback_mean = if full_cnt > 0 {
        full_sum / full_cnt as f64
    } else {
        z
    };
    let (sub_s, sub_k): (isize, isize) = if h >= 2 {
        (h.div_ceil(2) as isize, 1)
    } else {
        (1, 0)
    };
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
    let grads = [
        (b0 - a0).abs(),
        (b1 - a1).abs(),
        (b2 - a2).abs(),
        (b3 - a3).abs(),
    ];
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
            if keep || best_g == 0.0 {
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
    if mu <= 0.0 || var == 0.0 {
        (if mu > 0.0 || z <= 0.0 { mu } else { z }) as f32
    } else {
        let k = ((var - mu * mu * cu2) / var).clamp(0.0, 1.0);
        (mu + k * (z - mu)) as f32
    }
}

#[test]
fn refined_lee_diagonal_sats_match_brute_force_across_windows_and_edges() {
    let w = 18usize;
    let h_img = 16usize;
    for window in [3u8, 5, 7, 11] {
        let alg = SpeckleAlgorithm::RefinedLee {
            window,
            looks: 1.5,
            to_db: false,
        };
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
                let want =
                    brute_force_refined_lee_pixel(&plane, pw, ph, px + pad, py + pad, pad, 1.5);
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
        SpeckleAlgorithm::Lee {
            window: 7,
            looks: 1.0,
            to_db: false,
        },
    );
    let rlee_diag = speckle_filter_plane(
        &noisy_diag,
        w,
        h,
        SpeckleAlgorithm::RefinedLee {
            window: 7,
            looks: 1.0,
            to_db: false,
        },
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
        SpeckleAlgorithm::Lee {
            window: 7,
            looks: 4.0,
            to_db: false,
        },
    );
    let rlee_vert = speckle_filter_plane(
        &noisy_vert,
        w,
        h,
        SpeckleAlgorithm::RefinedLee {
            window: 7,
            looks: 4.0,
            to_db: false,
        },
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
        SpeckleAlgorithm::RefinedLee {
            window: 7,
            looks: 1.0,
            to_db: false,
        },
    );
    let center_out = pt_out[(cy - pad_h) * w + (cx - pad_h)];
    assert!(
        center_out > 4.5,
        "1-px bright scatterer eroded to {center_out}"
    );
}

#[test]
fn apply_speckle_post_planes_evaluates_4band_bsi() {
    let out = apply_speckle_post_planes(
        &[
            vec![0.4, f32::NAN],
            vec![0.3, 0.3],
            vec![0.2, 0.2],
            vec![0.1, 0.1],
        ],
        SpectralExpr::Bsi,
        false,
    );
    assert_eq!(out.len(), 1);
    assert!((out[0][0] - SpectralExpr::Bsi.eval4(0.4, 0.3, 0.2, 0.1)).abs() < 1e-6);
    assert!(out[0][1].is_nan());
}

#[test]
fn two_band_speckle_rejects_visual_formats_but_keeps_raw() {
    use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};

    const N: usize = 4;
    let mk = || DecodedBand {
        width: 8,
        height: 8,
        data: BandData::F32(AlignedF32Slab::filled(64, 1.0)),
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 1.0,
            max: 1.0,
        },
    };
    let (b0, b1) = (mk(), mk());
    let r0 = [Some(&b0)];
    let r1 = [Some(&b1)];
    let s0 = BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &r0);
    let s1 = BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &r1);
    let plan = CoordPlan::<N>::Separable1D {
        origin: Default::default(),
        u: Box::new(std::array::from_fn(|i| i as f32 + 0.5)),
        v: Box::new(std::array::from_fn(|i| i as f32 + 0.5)),
        src_min_col: 0,
        src_max_col: 7,
        src_min_row: 0,
        src_max_row: 7,
        all_in_bounds: true,
    };
    let alg = SpeckleAlgorithm::Lee {
        window: 3,
        looks: 1.0,
        to_db: false,
    };
    let style = |format| SingleBandStyle {
        rescale_min: 0.0,
        rescale_max: 1.0,
        colormap: crate::colormap::ColormapName::Grayscale,
        resample: crate::ResampleMode::Nearest,
        format,
    };
    for fmt in [
        OutputFormat::Png,
        OutputFormat::Webp { quality: None },
        OutputFormat::Jpeg { quality: 80 },
    ] {
        let err = render_speckle_tile::<N>(&plan, &[&s0, &s1], alg, None, &style(fmt), None)
            .expect_err("2-band visual speckle must be rejected");
        assert!(err.contains("band count 2"), "{err}");
    }
    let raw = render_speckle_tile::<N>(
        &plan,
        &[&s0, &s1],
        alg,
        None,
        &style(OutputFormat::RawF32),
        None,
    )
    .unwrap();
    assert_eq!(raw.len(), N * N * 4 * 2);
}

#[test]
fn lee_and_refined_lee_use_lee_weight_on_symmetric_point_target() {
    // Mean 2, population variance 8, one look (#3000).
    for (model, weight, output) in [
        (SpeckleWeightModel::Lee1980, 0.5, 6.0),
        (SpeckleWeightModel::Kuan1985, 0.25, 4.0),
    ] {
        let w = model.weight(8.0 / 4.0, 1.0);
        assert_eq!(w, weight);
        assert_eq!(2.0 + w * (10.0 - 2.0), output);
    }
    let mut patch = [1.0; 9];
    patch[4] = 10.0;
    for alg in [
        SpeckleAlgorithm::Lee {
            window: 3,
            looks: 1.0,
            to_db: false,
        },
        SpeckleAlgorithm::RefinedLee {
            window: 3,
            looks: 1.0,
            to_db: false,
        },
    ] {
        assert_eq!(speckle_filter_plane(&patch, 1, 1, alg), [6.0]);
    }
}

/// An infinite channel is drawn like a NaN one: byte 0, or transparent when all three are (#3510).
#[test]
fn filtered_rgb_planes_draw_infinity_like_nan() {
    const N: usize = 2;
    let (inf, nan) = (f32::INFINITY, f32::NAN);
    let style = RgbStyle {
        rescale_min: [-51.0; 3],
        rescale_max: [204.0; 3],
        format: OutputFormat::RawRgba,
        ..RgbStyle::default()
    };
    let rgba = encode_rgb_planes::<N>(
        &[inf, -inf, inf, 9.0],
        &[inf, nan, 9.0, -inf],
        &[inf, inf, -inf, 9.0],
        &style,
    );
    assert_eq!(rgba[..8], [0; 8]);
    assert_eq!(rgba[8..], [0, 60, 0, 255, 60, 0, 60, 255]);
}

/// Filtered SAR RGB needs both polarizations: a pixel missing either is NaN in every channel, and
/// transparent. Its neighbors stay valid, also when bilinear gives it zero weight (#3510).
#[test]
fn filtered_sar_rgb_needs_both_polarizations() {
    use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};
    const N: usize = 4;
    const ODD: usize = 5;
    let (inf, nan) = (f32::INFINITY, f32::NAN);
    let band = |odd: f32| {
        let mut slab = AlignedF32Slab::filled(N * N, 10.0);
        slab.as_mut_slice()[ODD] = odd;
        DecodedBand {
            width: N as u32,
            height: N as u32,
            data: BandData::F32(slab),
            stats: BlockStats {
                all_nodata: false,
                no_nodata: !odd.is_nan(),
                min: odd.min(10.0),
                max: odd.max(10.0),
            },
        }
    };
    let plan = CoordPlan::<N>::Separable1D {
        origin: Default::default(),
        u: Box::new(std::array::from_fn(|i| i as f32)),
        v: Box::new(std::array::from_fn(|i| i as f32)),
        src_min_col: 0,
        src_max_col: N as i32 - 1,
        src_min_row: 0,
        src_max_row: N as i32 - 1,
        all_in_bounds: true,
    };
    let alg = SpeckleAlgorithm::Lee {
        window: 3,
        looks: 1.0,
        to_db: false,
    };
    for [vv, vh] in [
        [10.0, inf],
        [10.0, -inf],
        [10.0, nan],
        [inf, 10.0],
        [-inf, 10.0],
        [nan, 10.0],
        [inf, inf],
    ] {
        for already_db in [false, true] {
            let planes = [vec![10.0, vv], vec![10.0, vh]];
            let rgb = apply_speckle_post_planes(&planes, SpectralExpr::SarRgb, already_db);
            assert_eq!(rgb.len(), 3);
            for plane in &rgb {
                assert!(plane[0].is_finite() && plane[1].is_nan(), "{vv} {vh}");
            }
        }
        let bands = [band(vv), band(vh)];
        let blocks = bands.each_ref().map(|band| [Some(band)]);
        let n = N as u32;
        let srcs = blocks
            .each_ref()
            .map(|blocks| BandSource::new(n, n, n, n, 0, 0, 1, 1, blocks));
        for resample in [ResampleMode::Nearest, ResampleMode::Bilinear] {
            let style = SingleBandStyle {
                rescale_min: 0.0,
                rescale_max: 20.0,
                colormap: crate::colormap::ColormapName::Grayscale,
                resample,
                format: OutputFormat::RawRgba,
            };
            let rgba = render_speckle_tile::<N>(
                &plan,
                &srcs.each_ref(),
                alg,
                Some(SpectralExpr::SarRgb),
                &style,
                None,
            )
            .unwrap();
            for (i, px) in rgba.chunks_exact(4).enumerate() {
                let want = if i == ODD { [0; 4] } else { [127, 127, 0, 255] };
                assert_eq!(px, want, "{resample:?} {vv} {vh} px={i}");
            }
        }
    }
}

/// Pixels outside the window must not move its result, here a zero mean that rounding in the
/// tile-wide sums made positive (#3160).
#[test]
fn window_result_ignores_pixels_outside_it() {
    let (looks, to_db) = (2.0, false);
    let lee = |window| SpeckleAlgorithm::Lee {
        window,
        looks,
        to_db,
    };
    let refined = SpeckleAlgorithm::RefinedLee {
        window: 3,
        looks,
        to_db,
    };
    let gamma = SpeckleAlgorithm::GammaMap {
        window: 3,
        looks,
        to_db,
    };
    for alg in [lee(3), refined, gamma] {
        for outside in [8.0, 0.0, -3.0, 0.1, 1e6, -1e12, 1e30, f32::NAN] {
            #[rustfmt::skip]
            let plane = [
                1.0,  1.0, 1.0, outside,
                1.0, -8.0, 1.0, 0.0,
                1.0,  1.0, 1.0, 0.0,
            ];
            let got = speckle_filter_unpadded(&plane, 4, 3, alg)[5];
            assert_eq!(got, 0.0, "{alg:?} outside={outside}");
        }
        // The same holds for windows far from zero, where the raw second moment would cancel.
        let offset = |outside: f32| {
            let mut plane = [1e7f32; 12];
            plane[5] += 1.0;
            plane[3] = outside;
            speckle_filter_unpadded(&plane, 4, 3, alg)[5]
        };
        for outside in [1e7, 0.0, -1e7, 1e12] {
            assert_eq!(offset(outside), 1e7, "{alg:?} outside={outside}");
        }
    }
}

/// Half-windows on every side of all four edge directions, each with a zero mean (#3160).
#[test]
fn refined_lee_half_windows_ignore_pixels_outside_them() {
    let alg = SpeckleAlgorithm::RefinedLee {
        window: 3,
        looks: 2.0,
        to_db: false,
    };
    // The center is -5, the other five pixels a side keeps are 1, and the rest are 90.
    type Keep = fn(i32, i32) -> bool;
    let sides: [Keep; 8] = [
        |x, _| x <= 0,
        |x, _| x >= 0,
        |_, y| y <= 0,
        |_, y| y >= 0,
        |x, y| x <= y,
        |x, y| x >= y,
        |x, y| x + y <= 0,
        |x, y| x + y >= 0,
    ];
    for (side, keep) in sides.into_iter().enumerate() {
        for outside in [0.0f32, 8.0, 0.1, 1e6, -1e9] {
            let mut plane = [outside; 25];
            for y in -1..=1 {
                for x in -1..=1 {
                    plane[((y + 2) * 5 + x + 2) as usize] = match (x, y) {
                        (0, 0) => -5.0,
                        _ if keep(x, y) => 1.0,
                        _ => 90.0,
                    };
                }
            }
            let got = speckle_filter_unpadded(&plane, 5, 5, alg)[12];
            assert_eq!(got, 0.0, "side {side} outside={outside}");
        }
    }
}

const FAR_VALUES: [f32; 7] = [0.0, 1e12, -1e12, 8.0, 0.1, 1e30, f32::NAN];

/// `inner` in the middle of a plane, two pixels of `outside` around it.
fn surrounded(inner: &[f32], size: usize, outside: f32) -> (Vec<f32>, usize) {
    let w = size + 4;
    let mut plane = vec![outside; w * w];
    for (y, row) in inner.chunks(size).enumerate() {
        plane[(y + 2) * w + 2..][..size].copy_from_slice(row);
    }
    (plane, w)
}

/// The edge direction and side come from the window alone (#3160).
#[test]
fn refined_lee_edge_selection_ignores_pixels_outside_the_window() {
    let refined = |window| SpeckleAlgorithm::RefinedLee {
        window,
        looks: 2.0,
        to_db: false,
    };
    let edge = [1.0, 1.0, 1.5].repeat(3);
    for outside in FAR_VALUES {
        // The two-pixel border and its one-pixel subset.
        let (plane, w) = surrounded(&edge, 3, outside);
        assert_eq!(speckle_filter_unpadded(&plane, w, w, refined(3))[24], 1.0);
        let small: Vec<f32> = (0..25)
            .map(|i| plane[(i / 5 + 1) * w + i % 5 + 1])
            .collect();
        assert_eq!(speckle_filter_unpadded(&small, 5, 5, refined(3))[12], 1.0);
    }
    // Small integers tie often, so rounding would pick another direction.
    let mut rng = 0x3160u64;
    for window in [3u8, 5, 7] {
        let size = usize::from(window);
        for _ in 0..400 {
            let inner: Vec<f32> = (0..size * size)
                .map(|_| (lcg(&mut rng) * 4.0).floor() as f32)
                .collect();
            let filter = |outside| {
                let (plane, w) = surrounded(&inner, size, outside);
                speckle_filter_unpadded(&plane, w, w, refined(window))[w * w / 2]
            };
            let want = filter(0.0);
            for outside in FAR_VALUES {
                let got = filter(outside);
                assert!(
                    (got - want).abs() <= 1e-6 * want.abs(),
                    "{inner:?} outside={outside}: {got} vs {want}"
                );
            }
        }
    }
}

/// The recomputed window moments keep samples far smaller than others that cancel, and the
/// variance of samples far from zero (#3160).
#[test]
fn window_moments_survive_cancellation() {
    let big = 2.0f32.powi(60);
    let lee = |window, looks| SpeckleAlgorithm::Lee {
        window,
        looks,
        to_db: false,
    };
    let cancels = [big, -big, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0];
    assert_eq!(speckle_filter_plane(&cancels, 1, 1, lee(3, 2.0)), [0.0]);

    // Enough looks that the variance of 1e7 + [0, 1] stands out from the speckle.
    let far: Vec<f32> = (0..9).map(|i| 1e7 + (i % 2) as f32).collect();
    let mean = 1e7 + 4.0 / 9.0;
    let variance = 20.0 / 81.0;
    let looks = 1e15f32;
    let w = 1.0 - mean * mean / f64::from(looks) / variance;
    assert!(w > 0.5 && w < 0.7);
    let plane: Vec<f64> = far.iter().map(|&v| v.into()).collect();
    let got = speckle_filter_plane_f64_cropped(&plane, 3, 3, 1, lee(3, looks));
    assert!((got[0] - (mean + w * (1e7 - mean))).abs() < 1e-7, "{got:?}");
}

#[test]
fn gamma_map_threshold_ignores_outside_pixels_3160() {
    let alg = SpeckleAlgorithm::GammaMap {
        window: 3,
        looks: 2.0,
        to_db: false,
    };
    let filter = |outside: f32| {
        let plane = [
            1.001, 1.0, 1.0, 0.0, 1.0, 5.923002, 1.0, 0.0, 1.0, 1.0, 1.0, outside,
        ];
        speckle_filter_unpadded(&plane, 4, 3, alg)[5]
    };
    let expected = filter(0.0);
    for outside in [160_000.0, -160_000.0, 1e12, -1e12] {
        assert_eq!(
            filter(outside),
            expected,
            "GammaMap threshold flipped for outside={outside}"
        );
    }
}

#[test]
fn lee_exact_zero_mean_preserves_order_with_extreme_mixed_signs_3160() {
    let alg = SpeckleAlgorithm::Lee {
        window: 3,
        looks: 2.0,
        to_db: false,
    };
    let big = 2.0_f32.powi(60);
    let plane = [big, 1.0, -big, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0];
    let out = speckle_filter_unpadded(&plane, 3, 3, alg);
    assert_eq!(out[4], 0.0, "expected exact zero mean, got {}", out[4]);
}
