use super::*;

#[test]
fn from_weights_initializes_default_hpm_ratio_and_with_hpm_ratio_applies_positive_values() {
    let p = PansharpenParams::from_weights(PansharpenMethod::Hpm, None, false).unwrap();
    assert_eq!(p.hpm_ratio, 2.0);
    assert_eq!(p.hpm_radius(), 1);
    assert_eq!(PansharpenParams::default().hpm_ratio, 2.0);

    // Positive finite ratios < 1.0 are applied and clamped to 1.0 instead of ignored.
    let p_half = p.with_hpm_ratio(0.5);
    assert_eq!(p_half.hpm_ratio, 1.0);
    assert_eq!(p_half.hpm_radius(), 1);

    // Standard ratios in 1.0..=32.0 are preserved; ratios > 32.0 clamp to 32.0.
    let p4 = p.with_hpm_ratio(4.0);
    assert_eq!(p4.hpm_ratio, 4.0);
    assert_eq!(p4.hpm_radius(), 2);
    assert_eq!(p.with_hpm_ratio(100.0).hpm_ratio, 32.0);

    // Non-positive and non-finite ratios are ignored (preserving existing value).
    assert_eq!(p4.with_hpm_ratio(0.0).hpm_ratio, 4.0);
    assert_eq!(p4.with_hpm_ratio(-2.0).hpm_ratio, 4.0);
    assert_eq!(p4.with_hpm_ratio(f32::NAN).hpm_ratio, 4.0);
    assert_eq!(p4.with_hpm_ratio(f32::INFINITY).hpm_ratio, 4.0);
}

#[test]
fn method_parsing_aliases_and_gpu_modes() {
    for method in PansharpenMethod::ALL {
        assert_eq!(
            PansharpenMethod::from_str_opt(method.as_str()),
            Some(method)
        );
        assert_eq!(method.to_string(), method.as_str());
    }
    assert_eq!(
        PansharpenMethod::from_str_opt("BROVEY"),
        Some(PansharpenMethod::Brovey)
    );
    assert_eq!(
        PansharpenMethod::from_str_opt("Ihs"),
        Some(PansharpenMethod::Ihs)
    );
    assert_eq!(
        PansharpenMethod::from_str_opt("vey"),
        Some(PansharpenMethod::Weighted)
    );
    assert_eq!(
        PansharpenMethod::from_str_opt("VEY"),
        Some(PansharpenMethod::Weighted)
    );
    assert_eq!(
        PansharpenMethod::from_str_opt("HPM"),
        Some(PansharpenMethod::Hpm)
    );
    assert_eq!(PansharpenMethod::from_str_opt(""), None);
    assert_eq!(
        PansharpenMethod::from_str_opt("this_string_is_way_too_long"),
        None
    );

    assert_eq!(PansharpenMethod::Brovey.gpu_mode(), Some(0));
    assert_eq!(PansharpenMethod::Weighted.gpu_mode(), Some(0));
    assert_eq!(PansharpenMethod::Ihs.gpu_mode(), Some(1));
    assert_eq!(PansharpenMethod::Hpm.gpu_mode(), None);
}

#[test]
fn from_weights_normalization_and_validation_errors() {
    // Default weights for 3-band and 4-band
    let rgb = PansharpenParams::from_weights(PansharpenMethod::Brovey, None, false).unwrap();
    assert!(!rgb.has_nir);
    assert!((rgb.weights[0] + rgb.weights[1] + rgb.weights[2] - 1.0).abs() < 1e-6);
    assert_eq!(rgb.weights[3], 0.0);

    let rgbn = PansharpenParams::from_weights(PansharpenMethod::Weighted, None, true).unwrap();
    assert!(rgbn.has_nir);
    assert_eq!(rgbn.weights, [0.25, 0.25, 0.25, 0.25]);

    // Custom weights are normalized to sum to 1.0
    let custom3 =
        PansharpenParams::from_weights(PansharpenMethod::Ihs, Some(&[2.0, 4.0, 4.0]), false)
            .unwrap();
    assert!((custom3.weights[0] - 0.2).abs() < 1e-6);
    assert!((custom3.weights[1] - 0.4).abs() < 1e-6);
    assert!((custom3.weights[2] - 0.4).abs() < 1e-6);
    assert_eq!(custom3.weights[3], 0.0);

    let custom4 = PansharpenParams::from_weights(
        PansharpenMethod::Weighted,
        Some(&[1.0, 2.0, 3.0, 4.0]),
        true,
    )
    .unwrap();
    assert!((custom4.weights[0] - 0.1).abs() < 1e-6);
    assert!((custom4.weights[3] - 0.4).abs() < 1e-6);

    // Length mismatches
    assert!(
        PansharpenParams::from_weights(PansharpenMethod::Brovey, Some(&[1.0, 1.0]), false).is_err()
    );
    assert!(
        PansharpenParams::from_weights(
            PansharpenMethod::Brovey,
            Some(&[1.0, 1.0, 1.0, 1.0]),
            false
        )
        .is_err()
    );
    assert!(
        PansharpenParams::from_weights(PansharpenMethod::Brovey, Some(&[1.0, 1.0, 1.0]), true)
            .is_err()
    );

    // Non-finite and non-positive sum
    assert!(
        PansharpenParams::from_weights(
            PansharpenMethod::Brovey,
            Some(&[f32::NAN, 1.0, 1.0]),
            false
        )
        .is_err()
    );
    assert!(
        PansharpenParams::from_weights(
            PansharpenMethod::Brovey,
            Some(&[f32::INFINITY, 1.0, 1.0]),
            false
        )
        .is_err()
    );
    assert!(
        PansharpenParams::from_weights(PansharpenMethod::Brovey, Some(&[0.0, 0.0, 0.0]), false)
            .is_err()
    );
    assert!(
        PansharpenParams::from_weights(PansharpenMethod::Brovey, Some(&[-2.0, 1.0, 1.0]), false)
            .is_err()
    );
    assert!(
        PansharpenParams::from_weights(PansharpenMethod::Brovey, Some(&[1e-7, 1e-7, 1e-7]), false)
            .is_err()
    );
}

#[test]
fn with_hpm_sigma_and_halo_radius_behaviour() {
    // Pointwise methods always have 0 halo/radius
    for method in [
        PansharpenMethod::Brovey,
        PansharpenMethod::Ihs,
        PansharpenMethod::Weighted,
    ] {
        let p = PansharpenParams::from_weights(method, None, false)
            .unwrap()
            .with_hpm_ratio(8.0);
        assert_eq!(p.hpm_radius(), 0);
        assert_eq!(p.hpm_halo(), 0);
    }

    // HPM sigma conversion and clamping
    let base = PansharpenParams::from_weights(PansharpenMethod::Hpm, None, false).unwrap();
    let s1 = base.with_hpm_sigma(2.0);
    // 1.7320508 * 2.0 - 0.5 = 2.964 -> round = 3.0 -> ratio = 6.0 -> radius = 3
    assert_eq!(s1.hpm_ratio, 6.0);
    assert_eq!(s1.hpm_radius(), 3);
    assert_eq!(s1.hpm_halo(), 3);

    // Very small positive sigma clamps box_r to 1.0 -> ratio 2.0
    assert_eq!(base.with_hpm_sigma(0.01).hpm_ratio, 2.0);
    // Large sigma clamps box_r to 16.0 -> ratio 32.0 -> radius 16
    let big = base.with_hpm_sigma(50.0);
    assert_eq!(big.hpm_ratio, 32.0);
    assert_eq!(big.hpm_radius(), 16);

    // Non-positive / non-finite sigma ignored
    assert_eq!(s1.with_hpm_sigma(0.0).hpm_ratio, 6.0);
    assert_eq!(s1.with_hpm_sigma(-1.0).hpm_ratio, 6.0);
    assert_eq!(s1.with_hpm_sigma(f32::NAN).hpm_ratio, 6.0);
    assert_eq!(s1.with_hpm_sigma(f32::INFINITY).hpm_ratio, 6.0);

    // Struct with manually constructed sub-1.0 hpm_ratio falls back to 2.0 -> radius 1
    let manual = PansharpenParams {
        method: PansharpenMethod::Hpm,
        hpm_ratio: 0.25,
        ..PansharpenParams::default()
    };
    assert_eq!(manual.hpm_radius(), 1);
}
