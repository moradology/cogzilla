use super::*;
use crate::algorithms::{ParamDefault, lookup_algorithm};
use crate::pgstac_ops::BandAlgorithm;

fn param_f64(alg: &str, param: &str) -> f64 {
    let def = lookup_algorithm(alg).unwrap();
    let p = def.params.iter().find(|p| p.name == param).unwrap();
    match p.default {
        ParamDefault::Int(i) => i as f64,
        ParamDefault::Float(f) => f,
        other => panic!("expected numeric default for {alg}.{param}, got {other:?}"),
    }
}

fn param_bool(alg: &str, param: &str) -> bool {
    let def = lookup_algorithm(alg).unwrap();
    let p = def.params.iter().find(|p| p.name == param).unwrap();
    match p.default {
        ParamDefault::Bool(b) => b,
        other => panic!("expected bool default for {alg}.{param}, got {other:?}"),
    }
}

#[test]
fn dem_params_registry_and_band_algorithm_defaults_agree_919() {
    let dp = DemParams::default();
    let empty = serde_json::Map::new();
    let band_alg = |name: &str| {
        BandAlgorithm::from_checked_params(lookup_algorithm(name).unwrap(), &empty)
            .unwrap()
            .unwrap()
    };

    // Shaded relief: blend_intensity, altitude, z_factor, shadow_radius, penumbra_deg, etc.
    assert_eq!(
        f64::from(dp.blend_intensity),
        param_f64("shaded_relief", "blend_intensity") as f32 as f64
    );
    assert_eq!(
        dp.multidirectional,
        param_bool("shaded_relief", "multidirectional")
    );
    assert_eq!(dp.cast_shadows, param_bool("shaded_relief", "cast_shadows"));
    assert_eq!(
        f64::from(dp.ambient_svf),
        param_f64("shaded_relief", "ambient_svf")
    );
    assert_eq!(
        dp.shadow_radius as f64,
        param_f64("shaded_relief", "shadow_radius")
    );
    assert_eq!(
        f64::from(dp.penumbra_deg),
        param_f64("shaded_relief", "penumbra_deg") as f32 as f64
    );
    let (
        DemAlgorithm::ShadedRelief {
            azimuth_deg,
            altitude_deg,
            z_factor,
            blend_intensity,
            multidirectional,
            cast_shadows,
            ambient_svf,
            shadow_radius,
            penumbra_deg,
        },
        sr_defs,
    ) = resolve_dem_spec(AlgorithmId::ShadedRelief, &dp).unwrap()
    else {
        panic!("expected ShadedRelief")
    };
    let BandAlgorithm::ShadedRelief {
        azimuth: ba_az,
        altitude: ba_alt,
        z: ba_z,
        blend_intensity: ba_blend,
        multidirectional: ba_md,
        minz: ba_minz,
        maxz: ba_maxz,
        cast_shadows: ba_cs,
        ambient_svf: ba_svf,
        shadow_radius: ba_sr,
        penumbra_deg: ba_pen,
        ..
    } = band_alg("shaded_relief")
    else {
        panic!("expected BandAlgorithm::ShadedRelief")
    };
    assert_eq!(azimuth_deg, (ba_az as f32 - 90.0).rem_euclid(360.0));
    assert_eq!(ba_az, param_f64("shaded_relief", "azimuth"));
    assert_eq!(altitude_deg, ba_alt as f32);
    assert_eq!(ba_alt, param_f64("shaded_relief", "angle_altitude"));
    assert_eq!(z_factor, ba_z as f32);
    assert_eq!(blend_intensity, ba_blend as f32);
    assert_eq!(multidirectional, ba_md);
    assert_eq!(sr_defs.rescale, (ba_minz as f32, ba_maxz as f32));
    assert_eq!(cast_shadows, ba_cs);
    assert_eq!(ambient_svf, ba_svf as f32);
    assert_eq!(usize::from(shadow_radius), ba_sr);
    assert_eq!(penumbra_deg, ba_pen as f32);

    // SVF / Openness directions & radius
    assert_eq!(dp.directions as f64, param_f64("svf", "directions"));
    assert_eq!(dp.directions as f64, param_f64("openness", "directions"));
    let (DemAlgorithm::Svf { radius: svf_r, .. }, _) =
        resolve_dem_spec(AlgorithmId::Svf, &dp).unwrap()
    else {
        panic!("expected Svf")
    };
    assert_eq!(
        band_alg("svf").as_kernel_dem().unwrap().0,
        resolve_dem_algorithm(AlgorithmId::Svf, &dp).unwrap()
    );
    assert_eq!(svf_r as f64, param_f64("svf", "radius"));

    // Shadows
    assert_eq!(
        band_alg("shadows").as_kernel_dem().unwrap().0,
        resolve_dem_algorithm(AlgorithmId::Shadows, &dp).unwrap()
    );

    assert_eq!(param_f64("shadows", "azimuth"), DEFAULT_AZIMUTH_DEG);
    assert_eq!(
        param_f64("shadows", "altitude"),
        DEFAULT_SHADOWS_ALTITUDE_DEG
    );

    // Contours: increment, thickness, minz, maxz
    assert_eq!(
        f64::from(dp.contour_increment),
        param_f64("contours", "increment")
    );
    assert_eq!(
        f64::from(dp.contour_thickness),
        param_f64("contours", "thickness")
    );
    assert_eq!(f64::from(dp.contour_minz), param_f64("contours", "minz"));
    assert_eq!(f64::from(dp.contour_maxz), param_f64("contours", "maxz"));
    let BandAlgorithm::Contours {
        increment,
        thickness,
        minz,
        maxz,
    } = band_alg("contours")
    else {
        panic!("expected BandAlgorithm::Contours")
    };
    assert_eq!(
        (increment, thickness, minz, maxz),
        (35.0, 1.0, -12000.0, 8000.0)
    );
    assert_eq!(dp.contour_increment, increment as f32);
    assert_eq!(dp.contour_thickness, thickness as u32);
    assert_eq!(dp.contour_minz, minz as f32);
    assert_eq!(dp.contour_maxz, maxz as f32);

    // TPI / TRI / Roughness
    assert_eq!(dp.dem_normalize, param_bool("tri", "normalize"));
    assert_eq!(dp.dem_normalize, param_bool("roughness", "normalize"));
    assert_eq!(dp.dem_normalize, param_bool("tpi", "normalize"));
    let (
        DemAlgorithm::Tpi {
            radius: tpi_r,
            normalize: tpi_n,
            ..
        },
        _,
    ) = resolve_dem_spec(AlgorithmId::Tpi, &dp).unwrap()
    else {
        panic!("expected Tpi")
    };
    assert_eq!(
        band_alg("tpi").as_kernel_dem().unwrap().0,
        resolve_dem_algorithm(AlgorithmId::Tpi, &dp).unwrap()
    );
    assert_eq!(tpi_r as f64, param_f64("tpi", "radius"));
    assert!(!tpi_n);
}
