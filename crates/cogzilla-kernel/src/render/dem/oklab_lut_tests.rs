use super::*;

fn ref_srgb_to_linear(u: u8) -> f32 {
    let c = (u as f32) * (1.0 / 255.0);
    if c <= 0.04045 {
        c * (1.0 / 12.92)
    } else {
        ((c + 0.055) * (1.0 / 1.055)).powf(2.4)
    }
}

fn ref_linear_to_srgb(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

#[test]
fn srgb_and_cbrt_luts_match_powf_reference() {
    let s2l = srgb_to_linear_lut();
    for u in 0..=255u8 {
        assert_eq!(s2l[usize::from(u)].to_bits(), ref_srgb_to_linear(u).to_bits());
    }

    let mut max_lsb_err = 0u8;
    for k in 0..=100_000u32 {
        let c = (k as f32) / 100_000.0;
        let got = linear_to_srgb_ch(c);
        let exp = ref_linear_to_srgb(c);
        max_lsb_err = max_lsb_err.max(got.abs_diff(exp));
    }
    assert_eq!(max_lsb_err, 0, "linear_to_srgb_ch must be 0-LSB exact");

    assert_eq!(fast_cbrt_nonneg_f32(0.0), 0.0);
    assert_eq!(fast_cbrt_nonneg_f32(-1.0), 0.0);
    let mut max_rel = 0.0f32;
    for k in 1..=20_000u32 {
        let x = ((k as f32) / 20_000.0).powi(3);
        let got = fast_cbrt_nonneg_f32(x);
        let exp = x.powf(1.0 / 3.0);
        let rel = (got - exp).abs() / exp.max(1e-30);
        max_rel = max_rel.max(rel);
    }
    assert!(max_rel < 1e-6, "fast_cbrt max rel err {max_rel:e} >= 1e-6");
}

#[test]
fn shaded_relief_fast_plan_matches_scalar_reference() {
    let mut lut = [[0u8; 3]; 256];
    for (i, rgb) in lut.iter_mut().enumerate() {
        // Mix saturated primaries, midtones, and dark/bright extremes.
        *rgb = [
            i as u8,
            ((i * 3 + 70) & 0xff) as u8,
            (255 - i) as u8,
        ];
    }
    let slopes: &[(f32, f32)] = &[
        (0.0, 0.0),
        (0.25, -0.15),
        (-1.5, 2.0),
        (10.0, -10.0),
        (-0.01, 0.02),
    ];
    for &multidirectional in &[false, true] {
        for &blend in &[0.0f32, 0.5, 0.85, 1.0] {
            let az = 315.0f32;
            let alt = 45.0f32;
            let zf = 1.5f32;
            let fast = ShadedReliefFastPlan::build(&lut, az, alt, zf, blend, multidirectional);
            let alg = DemAlgorithm::ShadedRelief {
                azimuth_deg: az,
                altitude_deg: alt,
                z_factor: zf,
                blend_intensity: blend,
                multidirectional,
                cast_shadows: false,
                ambient_svf: 0.0,
                shadow_radius: 0,
                penumbra_deg: 0.0,
            };
            let style = ShadedReliefStyle {
                min_val: 0.0,
                inv_range: 1.0,
                lut_rgb: &lut,
                custom: None,
                alg,
            };
            let mut max_err = 0u8;
            for idx in (0..256usize).step_by(5) {
                let z_c = idx as f32;
                for &(gx, gy) in slopes {
                    // With cell_dx = cell_dy = 1.0, dem_gradient returns ((e - w)/2, (s - n)/2).
                    let cross = [z_c - gy, z_c - gx, z_c, z_c + gx, z_c + gy];
                    let ref_px = eval_shaded_relief_pixel(cross, style);
                    let fast_px = if blend <= 0.0 {
                        let [r, g, b] = lut[idx];
                        [r, g, b, 255]
                    } else {
                        fast.eval_pixel(idx, gx, gy)
                    };
                    assert_eq!(fast_px[3], ref_px[3]);
                    for c in 0..3 {
                        max_err = max_err.max(fast_px[c].abs_diff(ref_px[c]));
                    }
                }
            }
            assert!(
                max_err <= 1,
                "multidirectional={multidirectional} blend={blend}: max channel diff {max_err} > 1 LSB"
            );
        }
    }
}
