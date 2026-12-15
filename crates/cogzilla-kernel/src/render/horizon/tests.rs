use super::*;

fn synthetic_dem(w: usize, h: usize, halo: usize) -> Vec<f32> {
    let pad = w + 2 * halo;
    let ph = h + 2 * halo;
    let mut elev = vec![0.0f32; pad * ph];
    for y in 0..ph {
        for x in 0..pad {
            let fx = x as f32 * 0.13;
            let fy = y as f32 * 0.17;
            elev[y * pad + x] = 400.0
                + 180.0 * fx.sin() * fy.cos()
                + 90.0 * (fx * 2.3 + fy * 1.9).sin()
                + 35.0 * ((fx - fy) * 0.7).cos();
        }
    }
    elev
}

#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn horizon_flat_simd_parity_svf_openness_shadows_and_exact_taps() {
    // w = 53 exercises 4x-unrolled (16px NEON / 32px AVX2), 1x tail, and scalar tail.
    let (w, h, halo) = (53usize, 19usize, 16usize);
    let elev = synthetic_dem(w, h, halo);

    // Verify all 4 RayPatterns are exercised across isotropic & anisotropic rays.
    let pad = w + 2 * halo;
    let mut saw_exact = false;
    let mut saw_horiz = false;
    let mut saw_vert = false;
    let mut saw_generic = false;
    for d in 0..16 {
        let az = f64::from(d) * 22.5;
        let taps = build_ray_taps(az, 30.0, 30.0, 16, halo);
        match flatten_ray(&taps, pad, halo, 1.0, true).pattern {
            RayPattern::ExactOnly => saw_exact = true,
            RayPattern::HorizOnly => saw_horiz = true,
            RayPattern::VertOnly => saw_vert = true,
            RayPattern::Generic => saw_generic = true,
        }
    }
    // Anisotropic diagonal with exact tap at halo boundary forces Generic.
    let aniso_taps = build_ray_taps(22.5, 15.0, 30.0, 16, halo);
    if flatten_ray(&aniso_taps, pad, halo, 1.0, false).pattern == RayPattern::Generic {
        saw_generic = true;
    }
    assert!(saw_exact, "expected ExactOnly ray pattern");
    assert!(saw_horiz, "expected HorizOnly ray pattern");
    assert!(saw_vert, "expected VertOnly ray pattern");
    assert!(saw_generic, "expected Generic ray pattern");

    let cases = [
        (
            "svf_iso",
            30.0f32,
            30.0f32,
            DemAlgorithm::Svf {
                radius: 16,
                directions: 16,
                z_factor: 1.5,
            },
        ),
        (
            "svf_aniso",
            15.0,
            30.0,
            DemAlgorithm::Svf {
                radius: 16,
                directions: 16,
                z_factor: 1.0,
            },
        ),
        (
            "openness_pos_iso",
            30.0,
            30.0,
            DemAlgorithm::Openness {
                kind: OpennessKind::Positive,
                radius: 16,
                directions: 16,
                z_factor: 1.2,
            },
        ),
        (
            "openness_neg_aniso",
            15.0,
            30.0,
            DemAlgorithm::Openness {
                kind: OpennessKind::Negative,
                radius: 16,
                directions: 16,
                z_factor: 1.2,
            },
        ),
        (
            "openness_zero_radius",
            30.0,
            30.0,
            DemAlgorithm::Openness {
                kind: OpennessKind::Positive,
                radius: 0,
                directions: 8,
                z_factor: 1.0,
            },
        ),
        (
            "shadows_hard_low",
            30.0,
            30.0,
            DemAlgorithm::Shadows {
                azimuth_deg: 22.5,
                altitude_deg: 12.0,
                radius: 16,
                z_factor: 2.0,
                penumbra_deg: 0.0,
            },
        ),
        (
            "shadows_hard_exact_cardinal",
            30.0,
            30.0,
            DemAlgorithm::Shadows {
                azimuth_deg: 90.0,
                altitude_deg: 18.0,
                radius: 16,
                z_factor: 1.5,
                penumbra_deg: 0.0,
            },
        ),
        (
            "shadows_soft_penumbra",
            30.0,
            30.0,
            DemAlgorithm::Shadows {
                azimuth_deg: 315.0,
                altitude_deg: 15.0,
                radius: 16,
                z_factor: 2.0,
                penumbra_deg: 2.5,
            },
        ),
        (
            "shadows_below_horizon",
            30.0,
            30.0,
            DemAlgorithm::Shadows {
                azimuth_deg: 135.0,
                altitude_deg: -2.0,
                radius: 16,
                z_factor: 1.0,
                penumbra_deg: 0.53,
            },
        ),
    ];

    for (name, dx_m, dy_m, alg) in cases {
        let simd = eval_horizon_plane_with_clean(&elev, w, h, halo, dx_m, dy_m, alg, true);
        let scalar = eval_horizon_plane_with_clean(&elev, w, h, halo, dx_m, dy_m, alg, false);
        assert_eq!(simd.len(), scalar.len(), "{name}: length mismatch");
        let mut max_diff = 0.0f32;
        for (i, (&a, &b)) in simd.iter().zip(scalar.iter()).enumerate() {
            assert!(
                a.is_finite() && b.is_finite(),
                "{name}: non-finite at pixel {i}: simd={a}, scalar={b}"
            );
            max_diff = max_diff.max((a - b).abs());
        }
        let tol = match alg {
            DemAlgorithm::Openness { .. } => 5e-5, // ~6 ULP of f32 at 90 deg (< 6e-7 rel)
            _ => 1e-5,
        };
        assert!(
            max_diff < tol,
            "{name}: SIMD vs scalar max_diff={max_diff} >= {tol}"
        );
    }
}

#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn horizon_nan_inf_and_extreme_diff_edges() {
    let (w, h, halo) = (24usize, 12usize, 8usize);
    let pad = w + 2 * halo;

    // 1) NaN and ±Inf in plane -> eval_horizon_plane auto-detects non-finite safely.
    let mut dirty = synthetic_dem(w, h, halo);
    dirty[(halo + 3) * pad + (halo + 5)] = f32::NAN;
    dirty[(halo + 6) * pad + (halo + 10)] = f32::INFINITY;
    dirty[(halo + 9) * pad + (halo + 15)] = f32::NEG_INFINITY;
    for alg in [
        DemAlgorithm::Svf {
            radius: 8,
            directions: 8,
            z_factor: 1.0,
        },
        DemAlgorithm::Openness {
            kind: OpennessKind::Positive,
            radius: 8,
            directions: 8,
            z_factor: 1.0,
        },
        DemAlgorithm::Shadows {
            azimuth_deg: 45.0,
            altitude_deg: 20.0,
            radius: 8,
            z_factor: 1.0,
            penumbra_deg: 0.53,
        },
    ] {
        let out = eval_horizon_plane(&dirty, w, h, halo, 30.0, 30.0, alg);
        assert!(out[3 * w + 5].is_nan());
        assert!(out[6 * w + 10].is_nan());
        assert!(out[9 * w + 15].is_nan());
        assert!(out[0].is_finite());
    }

    // 2) Extreme finite elevation diffs (hi - lo = Inf) at halo corners must make
    // `plane_diffs_finite` return false so `flatten_ray` falls back to `Generic`
    // (preventing `Inf * 0.0 = NaN` on exact taps inside `HorizOnly`/`VertOnly` rays).
    let mut extreme = synthetic_dem(w, h, halo);
    extreme[0] = -3.0e38f32;
    extreme[1] = 3.0e38f32;
    assert!(!plane_diffs_finite(&extreme));
    let alg = DemAlgorithm::Svf {
        radius: 4,
        directions: 16,
        z_factor: 1.0,
    };
    let simd = eval_horizon_plane_with_clean(&extreme, w, h, halo, 30.0, 30.0, alg, true);
    let scalar = eval_horizon_plane_with_clean(&extreme, w, h, halo, 30.0, 30.0, alg, false);
    for (i, (&a, &b)) in simd.iter().zip(scalar.iter()).enumerate() {
        assert!(
            a.is_finite() && b.is_finite(),
            "extreme diff produced non-finite at {i}: simd={a}, scalar={b}"
        );
        assert!(
            (a - b).abs() < 1e-5,
            "extreme diff mismatch at {i}: simd={a}, scalar={b}"
        );
    }
}

#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn horizon_openness_zero_steps_exact_90() {
    // Width 53 exercises 4x SIMD, 1x SIMD, and scalar tail; 7 directions exposes
    // 630.0 * (1.0 / 7.0) rounding drift if zero-step openness is not hoisted.
    let (w, h) = (53usize, 5usize);
    for (radius, halo) in [(0u8, 8usize), (8u8, 0usize)] {
        let clean = synthetic_dem(w, h, halo);
        let mut dirty = clean.clone();
        let pad = w + 2 * halo;
        dirty[(halo + 2) * pad + (halo + 17)] = f32::NAN;
        dirty[(halo + 4) * pad + (halo + 52)] = f32::INFINITY;

        for kind in [OpennessKind::Positive, OpennessKind::Negative] {
            let alg = DemAlgorithm::Openness {
                kind,
                radius,
                directions: 7,
                z_factor: 1.0,
            };
            for all_finite in [true, false] {
                let out =
                    eval_horizon_plane_with_clean(&clean, w, h, halo, 30.0, 30.0, alg, all_finite);
                assert_eq!(out.len(), w * h);
                assert!(
                    out.iter().all(|&v| v == 90.0),
                    "clean zero-step openness ({kind:?}, r={radius}, halo={halo}, clean={all_finite}) must be exact 90.0"
                );
            }

            let out_dirty = eval_horizon_plane(&dirty, w, h, halo, 30.0, 30.0, alg);
            assert_eq!(out_dirty.len(), w * h);
            for py in 0..h {
                for px in 0..w {
                    let got = out_dirty[py * w + px];
                    if (py == 2 && px == 17) || (py == 4 && px == 52) {
                        assert!(got.is_nan(), "nonfinite center ({px},{py}) must be NaN");
                    } else {
                        assert_eq!(got, 90.0, "finite center ({px},{py}) must be exact 90.0");
                    }
                }
            }
            // Even if caller passes `all_finite = true` with a NaN center, center finiteness
            // is still enforced on the zero-step path.
            let out_dirty_clean_flag =
                eval_horizon_plane_with_clean(&dirty, w, h, halo, 30.0, 30.0, alg, true);
            assert!(out_dirty_clean_flag[2 * w + 17].is_nan());
            assert!(out_dirty_clean_flag[4 * w + 52].is_nan());
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn hard_shadow_at_exact_sun_slope_stays_lit() {
    let (w, h, halo) = (9, 1, 3);
    let pad = w + 2 * halo;
    let mut elev = vec![0.0; pad * (h + 2 * halo)];
    elev[..pad].fill(10.0);
    let alg = DemAlgorithm::Shadows {
        azimuth_deg: 0.0,
        altitude_deg: 45.0,
        radius: 3,
        z_factor: 0.3,
        penumbra_deg: 0.0,
    };
    // (0.3 * 10) * (1 / 3) equals tan(45°) exactly in f32.
    let out = eval_horizon_plane_with_clean(&elev, w, h, halo, 1.0, 1.0, alg, true);
    assert_eq!(out, [1.0; 9]);
}

#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn horizon_svf_and_soft_shadow_extreme_slope_simd_scalar_parity() {
    // 1) SVF with huge slopes (1e20) must not overflow scalar `max_tan^2` at the scalar tail.
    let (w, h, halo) = (9usize, 1usize, 8usize);
    let pad = w + 2 * halo;
    let ph = h + 2 * halo;
    let mut elev = vec![1e20f32; pad * ph];
    for x in 0..pad {
        elev[halo * pad + x] = 0.0;
    }
    let svf_alg = DemAlgorithm::Svf {
        radius: 8,
        directions: 8,
        z_factor: 1.0,
    };
    let svf_simd = eval_horizon_plane_with_clean(&elev, w, h, halo, 1.0, 1.0, svf_alg, true);
    let svf_scalar = eval_horizon_plane_with_clean(&elev, w, h, halo, 1.0, 1.0, svf_alg, false);
    for i in 0..w {
        assert!(
            (svf_simd[i] - svf_scalar[i]).abs() < 1e-5,
            "SVF extreme-slope mismatch at col {i}: simd={}, scalar={}",
            svf_simd[i],
            svf_scalar[i]
        );
        assert!(
            (svf_simd[i] - 0.25).abs() < 1e-5,
            "SVF extreme-slope expected 0.25 at col {i}, got {}",
            svf_simd[i]
        );
    }

    // 2) Soft shadow with disabled saturation (`altitude + penumbra/2 >= 90° => sat_tan = +Inf`)
    //    must not treat `max_tan = +Inf` as saturated full shadow `0.0`.
    let mut sh_elev = vec![-3e38f32; pad * ph];
    for y in 0..halo {
        for x in 0..pad {
            sh_elev[y * pad + x] = 3e38f32;
        }
    }
    let sh_alg = DemAlgorithm::Shadows {
        azimuth_deg: 0.0,
        altitude_deg: 89.0,
        radius: 8,
        z_factor: 1.0,
        penumbra_deg: 4.0,
    };
    let sh_simd = eval_horizon_plane_with_clean(&sh_elev, w, h, halo, 1.0, 1.0, sh_alg, true);
    let sh_scalar = eval_horizon_plane_with_clean(&sh_elev, w, h, halo, 1.0, 1.0, sh_alg, false);
    for i in 0..w {
        assert!(
            (sh_simd[i] - sh_scalar[i]).abs() < 1e-5,
            "soft-shadow +Inf sat_tan mismatch at col {i}: simd={}, scalar={}",
            sh_simd[i],
            sh_scalar[i]
        );
        assert!(
            sh_simd[i] > 0.1,
            "expected partial illumination, got {}",
            sh_simd[i]
        );
    }
}

#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[cfg_attr(
    target_arch = "x86_64",
    target_feature(enable = "avx2", enable = "fma")
)]
unsafe fn check_simd_math_helpers() {
    const L: usize = simd::LANES;
    let atan_inputs: [f32; 16] = [
        -1e6,
        -10.0,
        -2.414_213_7,
        -1.0,
        -0.414_213_57,
        -0.1,
        -0.0,
        0.0,
        0.1,
        0.414_213_57,
        1.0,
        2.414_213_7,
        10.0,
        1e6,
        f32::NEG_INFINITY,
        f32::INFINITY,
    ];
    for chunk in atan_inputs.chunks_exact(L) {
        let mut out = [0.0f32; L];
        // SAFETY: Each chunk and output array holds L lanes and the caller checked CPU support.
        unsafe { simd::eval_atan_chunk(chunk, &mut out) };
        for (&x, &got) in chunk.iter().zip(out.iter()) {
            let want = x.atan();
            assert!(
                (got - want).abs() < 1e-6,
                "atan_ps({x}) = {got}, want {want}"
            );
        }
    }

    let sin_inputs: [f32; 16] = [
        0.0,
        1e-4,
        0.25,
        0.5,
        1.0,
        2.0,
        10.0,
        1e4,
        1e9,
        1e15,
        1e17,
        1e18,
        1e19,
        1e30,
        f32::MAX,
        f32::INFINITY,
    ];
    for chunk in sin_inputs.chunks_exact(L) {
        let mut out = [0.0f32; L];
        // SAFETY: Each chunk and output array holds L lanes and the caller checked CPU support.
        unsafe { simd::eval_sin_atan_chunk(chunk, &mut out) };
        for (&x, &got) in chunk.iter().zip(out.iter()) {
            let want = if x > 1e18 {
                1.0
            } else {
                x / (1.0 + x * x).sqrt()
            };
            assert!(
                (got - want).abs() < 1e-6,
                "sin_atan_nonneg({x}) = {got}, want {want}"
            );
        }
    }
}

#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn horizon_simd_math_helpers_accuracy() {
    #[cfg(target_arch = "x86_64")]
    if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
        return;
    }
    // SAFETY: AVX2 and FMA are checked above on x86. Other targets select SIMD at compile time.
    unsafe { check_simd_math_helpers() };
}

#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn diagonal_horizons_ignore_off_ray_nan_neighbors() {
    for (azimuth_deg, x, y) in [(315., 0, 0), (45., 60, 0), (135., 60, 60), (225., 0, 60)] {
        let mut dem = vec![0.0; 61 * 61];
        dem[y * 61 + x] = 60.;
        dem[y * 61 + x.clamp(1, 59)] = f32::NAN;
        dem[y.clamp(1, 59) * 61 + x] = f32::NAN;
        let eval = |data: &[f32], alg| eval_horizon_plane(data, 1, 1, 30, 1., 1., alg)[0];
        let openness = |kind| DemAlgorithm::Openness {
            kind,
            radius: 30,
            directions: 8,
            z_factor: 1.,
        };
        let positive = eval(&dem, openness(OpennessKind::Positive));
        let inverted: Vec<_> = dem.iter().map(|z| -z).collect();
        let negative = eval(&inverted, openness(OpennessKind::Negative));
        let svf = eval(
            &dem,
            DemAlgorithm::Svf {
                radius: 30,
                directions: 8,
                z_factor: 1.,
            },
        );
        let lit = eval(
            &dem,
            DemAlgorithm::Shadows {
                azimuth_deg,
                altitude_deg: 30.,
                radius: 30,
                z_factor: 1.,
                penumbra_deg: 0.,
            },
        );
        let rgba = eval_shaded_relief_horizon_plane(
            &dem,
            HorizonPlaneGrid {
                w: 1,
                h: 1,
                halo: 30,
                dx_m: 1.,
                dy_m: 1.,
            },
            super::super::dem::ShadedReliefStyle {
                ramp: cogzilla_raster::RescaleSpec::new(0., 1.),
                lut_rgb: &[[128; 3]; 256],
                custom: None,
                alg: DemAlgorithm::ShadedRelief {
                    azimuth_deg,
                    altitude_deg: 30.,
                    z_factor: 1.,
                    blend_intensity: 1.,
                    multidirectional: false,
                    cast_shadows: true,
                    ambient_svf: 0.,
                    shadow_radius: 30,
                    penumbra_deg: 0.,
                },
            },
            false,
        );
        // One of eight horizons has slope 60 / (30 * sqrt(2)).
        assert!(
            (positive - 83.158_05).abs() < 2e-5
                && (negative - 83.158_05).abs() < 2e-5
                && (svf - 0.897938).abs() < 1e-6
                && lit == 0.
                && rgba == [[57, 57, 57, 255]],
            "{azimuth_deg}: {positive} {negative} {svf} {lit} {rgba:?}"
        );
    }
}

#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn compass_taps_stay_exact_at_long_range() {
    for (octant, (x, y)) in [
        (0, -1),
        (1, -1),
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
        (-1, 0),
        (-1, -1),
    ]
    .into_iter()
    .enumerate()
    {
        let az = 45.0 * octant as f64;
        for (i, tap) in build_ray_taps(az, 1.0, 1.0, 1024, 1024).iter().enumerate() {
            let k = i as isize + 1;
            assert!(
                matches!(tap.kind, TapKind::Exact),
                "{az} degrees at step {k}"
            );
            assert_eq!((tap.ix_off, tap.iy_off), (k * x, k * y));
        }
    }
    // Unequal spacing makes alternate diagonal taps fractional.
    let taps = build_ray_taps(-45.0, 2.0, 1.0, 1024, 1024);
    assert_eq!(taps[1022].wx, 0.5);
    assert!(matches!(taps[1023].kind, TapKind::Exact));
    // A nearby representable azimuth must still interpolate.
    let taps = build_ray_taps(f64::from(315.0_f32.next_up()), 1.0, 1.0, 1024, 1024);
    assert!(matches!(taps[1023].kind, TapKind::Horiz));
    assert!((taps[1023].wx - 0.001091).abs() < 1e-6);
}
