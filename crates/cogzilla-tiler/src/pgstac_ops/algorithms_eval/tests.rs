use super::*;

#[test]
fn contours_rejects_invalid_minz_maxz_without_panicking() {
    for (minz, maxz) in [
        (500.0, 500.0),
        (1000.0, 500.0),
        (f64::NAN, 100.0),
        (0.0, f64::NAN),
        (f64::NEG_INFINITY, 100.0),
        (0.0, f64::INFINITY),
    ] {
        let alg = BandAlgorithm::Contours {
            increment: 35.0,
            thickness: 1.0,
            minz,
            maxz,
        };
        let err = alg
            .apply(vec![vec![100.0, 200.0]], false, 2, (1.0, 1.0))
            .unwrap_err();
        assert!(
            err.to_string().contains("invalid contour bounds"),
            "unexpected err: {err}"
        );
    }

    let def = crate::algorithms::lookup_algorithm("contours").unwrap();
    let bad = serde_json::json!({"minz": 500, "maxz": 500});
    assert!(BandAlgorithm::from_checked_params(def, bad.as_object().unwrap()).is_err());
    let inv = serde_json::json!({"minz": 800, "maxz": 100});
    assert!(BandAlgorithm::from_checked_params(def, inv.as_object().unwrap()).is_err());
    let nan = serde_json::json!({"minz": "NaN", "maxz": 100});
    assert!(BandAlgorithm::from_checked_params(def, nan.as_object().unwrap()).is_err());
}

#[test]
fn slope_and_aspect_pair_non_square_pixel_axes_correctly_919() {
    // Pure X-ramp (dz/dcol = 10, dz/drow = 0) with non-square pixel (dx = 2.0, dy = 10.0).
    // True dz/dx = 10 / 2 = 5.0 -> slope = atan(5.0) ~= 78.69 deg, aspect = 270 deg (West).
    let x_ramp = vec![0.0, 10.0, 20.0, 0.0, 10.0, 20.0, 0.0, 10.0, 20.0];
    let (sx, _) = BandAlgorithm::Slope { buffer: 0, z: 1.0 }
        .apply(vec![x_ramp.clone()], false, 3, (2.0, 10.0))
        .unwrap();
    let (ax, _) = BandAlgorithm::Aspect { buffer: 0, z: 1.0 }
        .apply(vec![x_ramp], false, 3, (2.0, 10.0))
        .unwrap();
    let kernel_sx = cogzilla_kernel::eval_dem_stencil(
        cogzilla_kernel::DemStencil3x3::cross(10.0, 0.0, 10.0, 20.0, 10.0),
        0.5,
        0.1,
        cogzilla_kernel::DemAlgorithm::Slope { z_factor: 1.0 },
    );
    assert!(
        (sx[0][4] - f64::from(kernel_sx)).abs() < 1e-4,
        "X-ramp non-square slope mismatch: got {}, expected {}",
        sx[0][4],
        kernel_sx
    );
    assert!(
        (ax[0][4] - 270.0).abs() < 1e-4,
        "X-ramp aspect got {}",
        ax[0][4]
    );

    // Pure Y-ramp (dz/dcol = 0, dz/drow = 10) with non-square pixel (dx = 2.0, dy = 10.0).
    // True dz/dy = 10 / 10 = 1.0 -> slope = atan(1.0) = 45.0 deg, aspect = 0 deg (North).
    let y_ramp = vec![0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 20.0, 20.0, 20.0];
    let (sy, _) = BandAlgorithm::Slope { buffer: 0, z: 1.0 }
        .apply(vec![y_ramp.clone()], false, 3, (2.0, 10.0))
        .unwrap();
    let (ay, _) = BandAlgorithm::Aspect { buffer: 0, z: 1.0 }
        .apply(vec![y_ramp], false, 3, (2.0, 10.0))
        .unwrap();
    assert!(
        (sy[0][4] - 45.0).abs() < 1e-4,
        "Y-ramp non-square slope got {}",
        sy[0][4]
    );
    assert!(ay[0][4].abs() < 1e-4, "Y-ramp aspect got {}", ay[0][4]);
}

#[test]
fn bitonal_honors_custom_threshold_and_first_3_of_n_bands_919() {
    let def = crate::algorithms::lookup_algorithm("bitonal").unwrap();
    let custom = serde_json::json!({"threshold": 10.0});
    let alg = BandAlgorithm::from_checked_params(def, custom.as_object().unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(alg, BandAlgorithm::BitonalThreshold { threshold: 10.0 });

    // 1 band with custom threshold (strict >)
    let (out, names) = alg
        .apply(vec![vec![9.9, 10.0, 10.1, f64::NAN]], false, 4, (1.0, 1.0))
        .unwrap();
    assert_eq!(names, ["bitonal"]);
    assert_eq!(out[0][..3], [0.0, 0.0, 255.0]);
    assert!(out[0][3].is_nan());

    // 4 bands (RGBA) -> uses first 3 bands luma, ignoring band 4
    let (out4, _) = alg
        .apply(
            vec![
                vec![5.0, 20.0],
                vec![5.0, 20.0],
                vec![5.0, 20.0],
                vec![999.0, 0.0],
            ],
            false,
            2,
            (1.0, 1.0),
        )
        .unwrap();
    assert_eq!(out4[0], [0.0, 255.0]);

    // 2 bands -> error
    assert!(
        alg.apply(vec![vec![1.0], vec![2.0]], false, 1, (1.0, 1.0))
            .is_err()
    );
}

#[test]
fn tri_roughness_tpi_honor_normalize_and_radius_m_and_terrarium_names_919() {
    let spike = vec![10.0, 12.0, 14.0, 8.0, 25.0, 11.0, 6.0, 9.0, 15.0];
    let pixel = (10.0, 10.0);

    let tri_def = crate::algorithms::lookup_algorithm("tri").unwrap();
    let norm_json = serde_json::json!({"normalize": true});
    let tri_norm = BandAlgorithm::from_checked_params(tri_def, norm_json.as_object().unwrap())
        .unwrap()
        .unwrap();
    let (tri_raw, _) = BandAlgorithm::Tri
        .apply(vec![spike.clone()], false, 3, pixel)
        .unwrap();
    let (tri_n, _) = tri_norm
        .apply(vec![spike.clone()], false, 3, pixel)
        .unwrap();
    assert!((tri_n[0][4] - tri_raw[0][4] / 10.0).abs() < 1e-5);

    let rough_def = crate::algorithms::lookup_algorithm("roughness").unwrap();
    let rough_norm = BandAlgorithm::from_checked_params(rough_def, norm_json.as_object().unwrap())
        .unwrap()
        .unwrap();
    let (r_raw, _) = BandAlgorithm::Roughness
        .apply(vec![spike.clone()], false, 3, pixel)
        .unwrap();
    let (r_n, _) = rough_norm
        .apply(vec![spike.clone()], false, 3, pixel)
        .unwrap();
    assert!((r_n[0][4] - r_raw[0][4] / 10.0).abs() < 1e-5);

    let tpi_def = crate::algorithms::lookup_algorithm("tpi").unwrap();
    let tpi_norm = BandAlgorithm::from_checked_params(tpi_def, norm_json.as_object().unwrap())
        .unwrap()
        .unwrap();
    let (t_raw, _) = BandAlgorithm::Tpi { radius: 1 }
        .apply(vec![spike.clone()], false, 3, pixel)
        .unwrap();
    let (t_n, _) = tpi_norm.apply(vec![spike], false, 3, pixel).unwrap();
    assert!((t_n[0][4] - t_raw[0][4] / 10.0).abs() < 1e-5);

    // Multi-scale TPI with radius_m and normalize
    let grid_5x5: Vec<f64> = (0..25).map(|i| if i == 12 { 50.0 } else { 10.0 }).collect();
    let tpi_rm_json = serde_json::json!({"radius_m": 20.0, "normalize": true});
    let tpi_rm = BandAlgorithm::from_checked_params(tpi_def, tpi_rm_json.as_object().unwrap())
        .unwrap()
        .unwrap();
    let (t_ms_raw, _) = BandAlgorithm::Tpi { radius: 2 }
        .apply(vec![grid_5x5.clone()], false, 5, pixel)
        .unwrap();
    let (t_ms_norm, _) = tpi_rm.apply(vec![grid_5x5], false, 5, pixel).unwrap();
    // radius_m = 20m at dx = 10m -> resolved radius = 2, normalized by (2 * 10) = 20.0
    assert!((t_ms_norm[0][12] - t_ms_raw[0][12] / 20.0).abs() < 1e-5);

    // Terrarium band descriptions spelling fix
    let (_, terr_names) = BandAlgorithm::Terrarium
        .apply(vec![vec![100.0]], false, 1, (1.0, 1.0))
        .unwrap();
    assert_eq!(terr_names, ["terrarium_r", "terrarium_g", "terrarium_b"]);
}

#[test]
fn terrain_planes_match_kernel_bytes_and_preserve_missing_values() {
    use crate::algorithms::{AlgorithmId, resolve_dem_algorithm};
    use crate::{DemParams, TerrainRgbSpec};
    use cogzilla_kernel::{encode_terrain_pixel, terrain_missing_rgba};

    for (name, params, spec, expected) in [
        ("terrainrgb", "{}", TerrainRgbSpec::DEFAULT, [1, 134, 162]),
        (
            "terrainrgb",
            r#"{"baseval":-5,"interval":0.5}"#,
            TerrainRgbSpec::new(-5.0, 0.5).unwrap(),
            [0, 0, 10],
        ),
        ("terrarium", "{}", TerrainRgbSpec::DEFAULT, [128, 0, 64]),
    ] {
        let band = BandAlgorithm::parse_with_validator(name, Some(params), |name, map| {
            crate::algorithms::params::check(name, map).map_err(TilerError::BadRequest)
        })
        .unwrap()
        .unwrap();
        let id = if name == "terrarium" {
            AlgorithmId::Terrarium
        } else {
            AlgorithmId::TerrainRgb
        };
        let dem = resolve_dem_algorithm(
            id,
            &DemParams {
                terrain_rgb: spec,
                nodata_height: Some(0.25),
                ..Default::default()
            },
        )
        .unwrap();
        let heights = [
            0.25f32,
            0.75,
            -0.25,
            -0.75,
            -40000.0,
            32767.0,
            32767.75,
            40000.0,
            f32::NAN,
        ];
        let (planes, _) = band
            .apply(
                vec![heights.map(f64::from).to_vec()],
                false,
                heights.len(),
                (1.0, 1.0),
            )
            .unwrap();
        assert_eq!(encode_terrain_pixel(dem, 0.25), expected);
        assert_eq!(terrain_missing_rgba(dem)[..3], expected);
        assert_eq!(
            encode_terrain_pixel(dem.without_nodata_height(), 0.25),
            expected
        );
        if id == AlgorithmId::Terrarium {
            assert_eq!(encode_terrain_pixel(dem, 32767.75), [255, 255, 0]);
        } else {
            assert_eq!(encode_terrain_pixel(dem, -40000.0), [0; 3]);
        }
        for (i, &h) in heights.iter().enumerate() {
            if h.is_nan() {
                assert!(planes.iter().all(|p| p[i].is_nan()));
            } else {
                let rgb = encode_terrain_pixel(dem, h);
                for c in 0..3 {
                    assert_eq!(planes[c][i], f64::from(rgb[c]), "{name} {params} {h}");
                }
            }
        }
    }
    let alg = BandAlgorithm::TerrainRgb {
        baseval: 0.0,
        interval: 1.0,
    };
    assert!(
        alg.apply(vec![vec![0.0, 16_777_217.0]], false, 2, (1.0, 1.0))
            .is_err()
    );
}

#[test]
fn rgb_luma_uses_exact_integer_weights() {
    let values: Vec<_> = (0..=u16::MAX).map(f64::from).collect();
    let (out, _) = BandAlgorithm::Grayscale
        .apply(vec![values.clone(); 3], true, values.len(), (1., 1.))
        .unwrap();
    assert_eq!(out[0], values);
    let (out, _) = BandAlgorithm::Bitonal
        .apply(
            vec![vec![15., f64::NAN], vec![179.; 2], vec![153.; 2]],
            true,
            2,
            (1., 1.),
        )
        .unwrap();
    assert_eq!(out[0][0], 0.);
    assert!(out[0][1].is_nan());
}

#[test]
fn band_reduce_sample_variance_and_singleton_nan_3366() {
    // [2, 4, NaN] -> ddof=1 sample variance = 2.0, std = sqrt(2.0)
    let (var_out, _) = BandAlgorithm::Var
        .apply(
            vec![vec![2.0], vec![4.0], vec![f64::NAN]],
            false,
            1,
            (1.0, 1.0),
        )
        .unwrap();
    assert!((var_out[0][0] - 2.0).abs() < 1e-12);
    let (std_out, _) = BandAlgorithm::Std
        .apply(
            vec![vec![2.0], vec![4.0], vec![f64::NAN]],
            false,
            1,
            (1.0, 1.0),
        )
        .unwrap();
    assert!((std_out[0][0] - 2.0_f64.sqrt()).abs() < 1e-12);
    // Singleton valid band -> NaN
    let (single_var, _) = BandAlgorithm::Var
        .apply(vec![vec![5.0]], false, 1, (1.0, 1.0))
        .unwrap();
    assert!(single_var[0][0].is_nan());
}

#[test]
fn one_sided_gradient_quadratic_surface_3366() {
    // z = x^2 + 10*y^2 on a 3x3 grid (x in 0..3, y in 0..3):
    // numpy.gradient(edge_order=1): dz/dx = [1, 2, 3], dz/dy = [10, 20, 30].
    let mut z = Vec::with_capacity(9);
    for y in 0..3 {
        for x in 0..3 {
            z.push((x * x + 10 * y * y) as f64);
        }
    }
    let (slope, _) = BandAlgorithm::Slope { buffer: 0, z: 1.0 }
        .apply(vec![z], false, 3, (1.0, 1.0))
        .unwrap();
    // Center (1,1): dz/dx = 2, dz/dy = 20 -> hypot(2, 20).atan().to_degrees()
    let expected_center = 2.0_f64.hypot(20.0).atan().to_degrees();
    assert!((slope[0][4] - expected_center).abs() < 1e-4);
    // Corner (0,0): one-sided dz/dx = 1, dz/dy = 10 -> hypot(1, 10).atan().to_degrees()
    let expected_corner = 1.0_f64.hypot(10.0).atan().to_degrees();
    assert!((slope[0][0] - expected_corner).abs() < 1e-4);
}

#[test]
fn point_op_cast_truth_table_and_pgstac_multiband_parity_3386() {
    use crate::plan::eval::{PointOp, eval_point_op_f64};
    use cogzilla_raster::SampleType;

    let payload_nan = f64::from_bits(0x7ff8_0000_0000_0042);
    let inputs: &[f64] = &[
        payload_nan,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -0.0,
        -0.9,
        -1.9,
        -257.0,
        255.9,
        256.1,
        2_147_483_648.0,        // 2^31
        9_223_372_036_854_775_808.0,  // 2^63
        -9_223_372_036_854_775_808.0, // -2^63
    ];
    let expected_f64: &[f64] = &[
        payload_nan,
        255.0,
        0.0,
        0.0,
        0.0,
        0.0,
        255.0,
        255.0,
        255.0,
        0.0,
        0.0,
        255.0,
        0.0,
    ];
    let got_f64 = eval_point_op_f64(inputs, PointOp::Cast(SampleType::Uint8));
    assert_eq!(got_f64[0].to_bits(), payload_nan.to_bits());
    for i in 1..inputs.len() {
        assert_eq!(
            got_f64[i], expected_f64[i],
            "f64 cast mismatch at idx={i} input={}",
            inputs[i]
        );
    }

    // Multi-band pgSTAC cast returns empty replacement names and matches wrap_u8_f64 per band.
    let (planes, names) = BandAlgorithm::Cast
        .apply(
            vec![inputs.to_vec(), vec![-1.0, 256.0, f64::INFINITY]],
            false,
            inputs.len(),
            (1.0, 1.0),
        )
        .unwrap();
    assert!(names.is_empty());
    assert_eq!(planes.len(), 2);
    assert_eq!(planes[0][0].to_bits(), payload_nan.to_bits());
    assert_eq!(planes[0][1], 255.0);
    assert_eq!(planes[0][2], 0.0);
    assert_eq!(planes[1], vec![255.0, 0.0, 255.0]);

    // Differential check across wrap boundaries and adjacent representables.
    let mut probe = Vec::new();
    for base in [-512.0, -256.0, -1.0, 0.0, 1.0, 255.0, 256.0, 512.0] {
        for delta in [-1.5, -0.5, -1e-9, 0.0, 1e-9, 0.5, 1.5] {
            probe.push(base + delta);
        }
    }
    let cast_out = eval_point_op_f64(&probe, PointOp::Cast(SampleType::Uint8));
    for (v, out) in probe.iter().zip(cast_out.iter()) {
        assert_eq!(*out, crate::algorithm_math::wrap_u8_f64(*v), "input={v}");
    }

    // Zarr f32 domain prefilters non-finite inputs to NaN while preserving finite wrap parity.
    #[cfg(feature = "zarr")]
    {
        use crate::plan::eval::eval_point_op_f32;
        let f32_inputs: &[f32] = &[
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            -0.9,
            -1.9,
            -257.0,
            255.9,
            256.1,
            2_147_483_648.0,
            9_223_372_036_854_775_808.0,
            -9_223_372_036_854_775_808.0,
        ];
        let got_f32 = eval_point_op_f32(f32_inputs, PointOp::Cast(SampleType::Uint8));
        assert!(got_f32[0].is_nan());
        assert!(got_f32[1].is_nan());
        assert!(got_f32[2].is_nan());
        let expected_f32: &[f32] = &[
            0.0, 0.0, 0.0, 255.0, 255.0, 255.0, 0.0, 0.0, 255.0, 0.0,
        ];
        assert_eq!(&got_f32[3..], expected_f32);
    }
}
