use super::*;

fn sample_shaded_relief(cast_shadows: bool, ambient_svf: f32, shadow_radius: u8) -> DemAlgorithm {
    DemAlgorithm::ShadedRelief {
        azimuth_deg: 315.0,
        altitude_deg: 45.0,
        z_factor: 1.0,
        blend_intensity: 0.5,
        multidirectional: false,
        cast_shadows,
        ambient_svf,
        shadow_radius,
        penumbra_deg: 0.53,
    }
}

#[test]
fn curvature_and_openness_kinds_exhaustive_properties() {
    assert_eq!(CurvatureKind::default(), CurvatureKind::Mean);
    for (idx, kind) in CurvatureKind::ALL.into_iter().enumerate() {
        assert_eq!(kind.gpu_submode(), idx as u32);
        assert_eq!(CurvatureKind::from_str_opt(kind.as_str()), Some(kind));
        assert_eq!(kind.to_string(), kind.as_str());
        assert_eq!(kind.as_str().parse::<CurvatureKind>().unwrap(), kind);
    }
    // Case-sensitive canonical names
    assert_eq!(CurvatureKind::from_str_opt("Mean"), None);
    assert_eq!(CurvatureKind::from_str_opt(""), None);
    assert!("invalid".parse::<CurvatureKind>().is_err());

    assert_eq!(OpennessKind::default(), OpennessKind::Positive);
    for (idx, kind) in OpennessKind::ALL.into_iter().enumerate() {
        assert_eq!(kind.gpu_submode(), idx as u32);
        assert_eq!(OpennessKind::from_str_opt(kind.as_str()), Some(kind));
        assert_eq!(kind.to_string(), kind.as_str());
        assert_eq!(kind.as_str().parse::<OpennessKind>().unwrap(), kind);
    }
    assert_eq!(OpennessKind::from_str_opt("Positive"), None);
    assert!("invalid".parse::<OpennessKind>().is_err());
}

#[test]
fn tpi_resolve_for_pixel_size_clamps_and_handles_invalid_inputs() {
    let tpi = |radius, radius_m, normalize| DemAlgorithm::Tpi {
        radius,
        radius_m,
        normalize,
    };

    // Normal resolution and rounding
    assert_eq!(
        tpi(1, Some(150.0), true).resolve_for_pixel_size(30.0),
        tpi(5, None, true)
    );
    // Clamps low to 1 and high to 32
    assert_eq!(
        tpi(10, Some(1.0), false).resolve_for_pixel_size(100.0),
        tpi(1, None, false)
    );
    assert_eq!(
        tpi(1, Some(10_000.0), false).resolve_for_pixel_size(10.0),
        tpi(32, None, false)
    );
    // Invalid radius_m or pixel_size_m falls back to clamped pixel radius
    for bad_rm in [0.0, -50.0, f32::NAN, f32::INFINITY] {
        assert_eq!(
            tpi(0, Some(bad_rm), false).resolve_for_pixel_size(10.0),
            tpi(1, None, false)
        );
        assert_eq!(
            tpi(50, Some(bad_rm), true).resolve_for_pixel_size(10.0),
            tpi(32, None, true)
        );
    }
    for bad_px in [0.0, -10.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            tpi(7, Some(300.0), false).resolve_for_pixel_size(bad_px),
            tpi(7, None, false)
        );
    }
    // Without radius_m, or non-Tpi variants, returned unchanged
    assert_eq!(
        tpi(4, None, true).resolve_for_pixel_size(10.0),
        tpi(4, None, true)
    );
    assert_eq!(
        DemAlgorithm::Aspect.resolve_for_pixel_size(10.0),
        DemAlgorithm::Aspect
    );

    // gpu_mode for Tpi boundaries
    assert_eq!(tpi(0, None, false).gpu_mode(), None);
    assert_eq!(tpi(1, None, false).gpu_mode(), Some(10));
    assert_eq!(tpi(2, None, false).gpu_mode(), Some(15));
    assert_eq!(tpi(32, None, false).gpu_mode(), Some(15));
    assert_eq!(tpi(33, None, false).gpu_mode(), None);
    assert_eq!(tpi(1, Some(100.0), false).gpu_mode(), None);
    assert_eq!(
        tpi(1, Some(100.0), false)
            .resolve_for_pixel_size(25.0)
            .gpu_mode(),
        Some(15)
    );
}

#[test]
fn shaded_relief_halo_clamping_and_horizon_flags() {
    let plain = sample_shaded_relief(false, 0.0, 32);
    assert_eq!(plain.halo_pixels(), 1);
    assert!(!plain.uses_horizon_lighting());
    assert!(!plain.uses_ground_meters());
    assert!(!plain.is_horizon());

    // shadow_radius clamps to [8, 64] when cast_shadows or ambient_svf > 0
    assert_eq!(sample_shaded_relief(true, 0.0, 2).halo_pixels(), 8);
    assert_eq!(sample_shaded_relief(true, 0.0, 24).halo_pixels(), 24);
    assert_eq!(sample_shaded_relief(false, 0.25, 100).halo_pixels(), 64);
    assert!(sample_shaded_relief(false, 0.25, 16).uses_horizon_lighting());
    assert!(sample_shaded_relief(false, 0.25, 16).uses_ground_meters());
    // Negative ambient_svf without cast_shadows does not enable horizon lighting
    assert!(!sample_shaded_relief(false, -0.5, 32).uses_horizon_lighting());
    assert_eq!(sample_shaded_relief(false, -0.5, 32).halo_pixels(), 1);
}

#[test]
fn nodata_height_and_classification_predicates() {
    let terrarium = DemAlgorithm::Terrarium {
        nodata_height: Some(0.0),
    };
    assert_eq!(terrarium.nodata_height(), Some(0.0));
    assert_eq!(
        terrarium.without_nodata_height(),
        DemAlgorithm::Terrarium {
            nodata_height: None
        }
    );
    assert!(terrarium.is_terrain_rgb_encoding());
    assert!(terrarium.is_pointwise_terrain());
    assert!(!terrarium.is_contours());
    assert!(terrarium.is_colorized_rgba());
    assert_eq!(terrarium.output_channels(), 3);
    assert_eq!(terrarium.halo_pixels(), 0);

    let trgb = DemAlgorithm::TerrainRgb {
        nodata_height: Some(-500.0),
    };
    assert_eq!(trgb.nodata_height(), Some(-500.0));
    assert_eq!(
        trgb.without_nodata_height(),
        DemAlgorithm::TerrainRgb {
            nodata_height: None
        }
    );
    assert!(trgb.is_terrain_rgb_encoding());
    assert!(trgb.is_pointwise_terrain());
    assert_eq!(trgb.halo_pixels(), 0);

    let contours = DemAlgorithm::Contours {
        increment: 10.0,
        thickness: 2,
        minz: 0.0,
        maxz: 1000.0,
    };
    assert_eq!(contours.nodata_height(), None);
    assert_eq!(contours.without_nodata_height(), contours);
    assert!(contours.is_contours());
    assert!(contours.is_pointwise_terrain());
    assert!(!contours.is_terrain_rgb_encoding());
    assert!(contours.is_colorized_rgba());
    assert_eq!(contours.halo_pixels(), 0);

    let svf = DemAlgorithm::Svf {
        radius: 16,
        directions: 8,
        z_factor: 1.0,
    };
    let openness = DemAlgorithm::Openness {
        kind: OpennessKind::Positive,
        radius: 12,
        directions: 8,
        z_factor: 1.0,
    };
    let shadows = DemAlgorithm::Shadows {
        azimuth_deg: 180.0,
        altitude_deg: 30.0,
        radius: 20,
        z_factor: 1.0,
        penumbra_deg: 0.5,
    };
    for alg in [svf, openness, shadows] {
        assert!(alg.is_horizon());
        assert!(alg.uses_ground_meters());
        assert!(!alg.is_pointwise_terrain());
        assert!(!alg.is_colorized_rgba());
        assert_eq!(alg.output_channels(), 1);
        assert_eq!(alg.nodata_height(), None);
    }
    assert_eq!(svf.halo_pixels(), 16);
    assert_eq!(openness.halo_pixels(), 12);
    assert_eq!(shadows.halo_pixels(), 20);
    assert_eq!(openness.gpu_submode(), 0);
    assert_eq!(svf.gpu_submode(), 0);

    // Non-normalized vs normalized gpu_submode
    assert_eq!(DemAlgorithm::Tri { normalize: false }.gpu_submode(), 0);
    assert_eq!(
        DemAlgorithm::Roughness { normalize: false }.gpu_submode(),
        0
    );
    assert_eq!(
        DemAlgorithm::Tpi {
            radius: 1,
            radius_m: None,
            normalize: true
        }
        .gpu_submode(),
        1
    );
    assert_eq!(
        DemAlgorithm::Tpi {
            radius: 1,
            radius_m: None,
            normalize: false
        }
        .gpu_submode(),
        0
    );
}
