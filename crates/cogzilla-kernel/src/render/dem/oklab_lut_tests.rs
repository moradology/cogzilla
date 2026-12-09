use super::*;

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
