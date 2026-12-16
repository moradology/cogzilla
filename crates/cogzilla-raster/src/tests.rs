use super::*;

#[test]
fn geographic_epsg_distinguishes_crs_types() {
    for code in [3819, 4272, 4326, 4720, 4979] {
        assert!(is_geographic_epsg(code), "EPSG:{code}");
    }
    // Projected, geocentric, and an out-of-range code that would truncate to 4326.
    for code in [3857, 4087, 4978, 65536 + 4326] {
        assert!(!is_geographic_epsg(code), "EPSG:{code}");
    }
}

#[test]
fn sample_type_facts_are_consistent() {
    let all = [
        SampleType::Bool,
        SampleType::Uint1,
        SampleType::Uint4,
        SampleType::Uint8,
        SampleType::Int8,
        SampleType::Uint12,
        SampleType::Uint16,
        SampleType::Int16,
        SampleType::Uint32,
        SampleType::Int32,
        SampleType::Uint64,
        SampleType::Int64,
        SampleType::Float16,
        SampleType::Float32,
        SampleType::Float64,
        SampleType::CInt16,
        SampleType::CInt32,
        SampleType::CFloat32,
        SampleType::CFloat64,
    ];
    for st in all {
        assert!(matches!(st.bytes_per_sample(), 1 | 2 | 4 | 8 | 16));
        let parsed = SampleType::from_numpy_name(st.numpy_name()).unwrap();
        if matches!(st, SampleType::Uint1 | SampleType::Uint4) {
            assert_eq!(parsed, SampleType::Uint8);
        } else if st == SampleType::Uint12 {
            assert_eq!(parsed, SampleType::Uint16);
        } else {
            assert_eq!(parsed, st);
        }
        assert!(matches!(st.npy_descr().len(), 3 | 4));
        assert!(!st.variant_name().is_empty());
        assert_eq!(st.variant_name(), format!("{st:?}"));
    }
    assert_eq!(SampleType::Uint1.reported_range(), Some((0.0, 255.0)));
    assert_eq!(SampleType::Uint1.storable_range(), Some((0.0, 1.0)));
    assert_eq!(SampleType::Uint4.reported_range(), Some((0.0, 255.0)));
    assert_eq!(SampleType::Uint4.storable_range(), Some((0.0, 15.0)));
    assert_eq!(SampleType::Uint12.reported_range(), Some((0.0, 65_535.0)));
    assert_eq!(SampleType::Uint12.storable_range(), Some((0.0, 4095.0)));
    assert_eq!(
        SampleType::Uint64.reported_range(),
        Some((0.0, u64::MAX as f32))
    );
    assert_eq!(
        SampleType::Uint64.storable_range(),
        Some((0.0, u64::MAX as f64))
    );
    assert_eq!(
        SampleType::Int64.reported_range(),
        Some((i64::MIN as f32, i64::MAX as f32))
    );
    assert_eq!(
        SampleType::Int64.storable_range(),
        Some((i64::MIN as f64, i64::MAX as f64))
    );
    assert_eq!(SampleType::Float16.reported_range(), None);
    assert_eq!(SampleType::Float16.storable_range(), None);
    assert_eq!(SampleType::Float32.reported_range(), None);
    assert_eq!(SampleType::Float32.storable_range(), None);
    assert_eq!(SampleType::Float64.reported_range(), None);
    assert_eq!(SampleType::Float64.storable_range(), None);
}

#[test]
fn sample_type_row_bytes_and_needs_f64() {
    // Sub-byte TIFF types pad each row to a byte boundary.
    assert_eq!(SampleType::Uint1.row_bytes(0, 1), Some(0));
    assert_eq!(SampleType::Uint1.row_bytes(1, 1), Some(1));
    assert_eq!(SampleType::Uint1.row_bytes(8, 1), Some(1));
    assert_eq!(SampleType::Uint1.row_bytes(9, 1), Some(2));
    assert_eq!(SampleType::Uint4.row_bytes(1, 1), Some(1));
    assert_eq!(SampleType::Uint4.row_bytes(2, 1), Some(1));
    assert_eq!(SampleType::Uint4.row_bytes(3, 1), Some(2));
    assert_eq!(SampleType::Uint4.row_bytes(3, 3), Some(5));
    assert_eq!(SampleType::Uint12.row_bytes(0, 1), Some(0));
    assert_eq!(SampleType::Uint12.row_bytes(1, 1), Some(2));
    assert_eq!(SampleType::Uint12.row_bytes(2, 1), Some(3));
    assert_eq!(SampleType::Uint12.row_bytes(3, 1), Some(5));
    assert_eq!(SampleType::Uint12.row_bytes(2, 3), Some(9));
    assert_eq!(SampleType::Uint16.row_bytes(256, 3), Some(256 * 3 * 2));
    assert_eq!(SampleType::Float64.row_bytes(10, 2), Some(160));
    // Overflow returns None rather than wrapping.
    assert_eq!(SampleType::Uint8.row_bytes(usize::MAX, 2), None);
    assert_eq!(SampleType::Float64.row_bytes(usize::MAX / 4, 1), None);

    // Exactly the 5 wide dtypes require f64 precision.
    assert!(SampleType::Uint32.needs_f64());
    assert!(SampleType::Int32.needs_f64());
    assert!(SampleType::Uint64.needs_f64());
    assert!(SampleType::Int64.needs_f64());
    assert!(SampleType::Float64.needs_f64());
    assert!(SampleType::CInt32.needs_f64());
    assert!(SampleType::CFloat64.needs_f64());
    for narrow in [
        SampleType::Bool,
        SampleType::Uint1,
        SampleType::Uint4,
        SampleType::Uint8,
        SampleType::Int8,
        SampleType::Uint12,
        SampleType::Uint16,
        SampleType::Int16,
        SampleType::Float16,
        SampleType::Float32,
        SampleType::CInt16,
        SampleType::CFloat32,
    ] {
        assert!(!narrow.needs_f64(), "{narrow:?} should not require f64");
    }
    assert_eq!(
        SampleType::from_numpy_name("complex64"),
        Some(SampleType::CFloat32)
    );
    assert_eq!(
        SampleType::from_numpy_name("complex128"),
        Some(SampleType::CFloat64)
    );
    assert_eq!(
        SampleType::from_numpy_name("cint16"),
        Some(SampleType::CInt16)
    );
    assert_eq!(
        SampleType::from_numpy_name("cint32"),
        Some(SampleType::CInt32)
    );
    assert_eq!(SampleType::from_numpy_name("float128"), None);
    assert_eq!(SampleType::from_numpy_name(""), None);
    assert_eq!(ComplexMode::from_str_opt("phase"), Some(ComplexMode::Phase));
    assert_eq!(
        ComplexMode::from_str_opt("Coherence"),
        Some(ComplexMode::Coherence)
    );
    assert_eq!(ComplexMode::from_str_opt("bogus"), None);
}

#[test]
fn dem_algorithm_and_pixel_selection_wire_codes() {
    assert_eq!(
        DemAlgorithm::Hillshade {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0
        }
        .gpu_mode(),
        Some(0)
    );
    assert_eq!(DemAlgorithm::Slope { z_factor: 1.0 }.gpu_mode(), Some(1));
    assert_eq!(DemAlgorithm::Aspect.gpu_mode(), Some(2));
    assert_eq!(
        DemAlgorithm::Terrarium {
            nodata_height: None
        }
        .gpu_mode(),
        Some(3)
    );
    assert_eq!(
        DemAlgorithm::TerrainRgb {
            nodata_height: None
        }
        .gpu_mode(),
        Some(4)
    );
    assert_eq!(
        DemAlgorithm::MultidirectionalHillshade {
            altitude_deg: 30.0,
            z_factor: 1.0
        }
        .gpu_mode(),
        Some(5)
    );
    assert_eq!(
        DemAlgorithm::ShadedRelief {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0,
            blend_intensity: 0.6,
            multidirectional: false,
            cast_shadows: false,
            ambient_svf: 0.0,
            shadow_radius: 32,
            penumbra_deg: 0.53,
        }
        .gpu_mode(),
        Some(6)
    );
    assert_eq!(
        DemAlgorithm::Curvature {
            kind: CurvatureKind::Mean,
            z_factor: 1.0
        }
        .gpu_mode(),
        Some(7)
    );
    assert_eq!(CurvatureKind::Mean.gpu_submode(), 0);
    assert_eq!(CurvatureKind::Profile.gpu_submode(), 1);
    assert_eq!(CurvatureKind::Planform.gpu_submode(), 2);
    assert_eq!(CurvatureKind::Tangential.gpu_submode(), 3);
    assert_eq!(CurvatureKind::Gaussian.gpu_submode(), 4);
    assert_eq!(DemAlgorithm::Tri { normalize: false }.gpu_mode(), Some(8));
    assert_eq!(DemAlgorithm::Tri { normalize: true }.gpu_submode(), 1);
    assert_eq!(
        DemAlgorithm::Roughness { normalize: false }.gpu_mode(),
        Some(9)
    );
    assert_eq!(DemAlgorithm::Roughness { normalize: true }.gpu_submode(), 1);
    assert_eq!(
        DemAlgorithm::Tpi {
            radius: 1,
            radius_m: None,
            normalize: false
        }
        .gpu_mode(),
        Some(10)
    );
    assert_eq!(
        DemAlgorithm::Tpi {
            radius: 16,
            radius_m: None,
            normalize: false
        }
        .gpu_mode(),
        Some(15)
    );
    assert_eq!(
        DemAlgorithm::Tpi {
            radius: 64,
            radius_m: None,
            normalize: false
        }
        .gpu_mode(),
        None
    );
    assert_eq!(
        DemAlgorithm::Tpi {
            radius: 1,
            radius_m: Some(600.0),
            normalize: true
        }
        .resolve_for_pixel_size(50.0),
        DemAlgorithm::Tpi {
            radius: 12,
            radius_m: None,
            normalize: true
        }
    );
    assert_eq!(
        DemAlgorithm::Tpi {
            radius: 1,
            radius_m: Some(600.0),
            normalize: true
        }
        .halo_pixels_for_pixel_size(1200.0),
        1
    );
    assert_eq!(DemAlgorithm::Tri { normalize: false }.halo_pixels(), 1);
    assert_eq!(
        DemAlgorithm::Tpi {
            radius: 16,
            radius_m: None,
            normalize: false
        }
        .halo_pixels(),
        16
    );
    assert_eq!(
        DemAlgorithm::Terrarium {
            nodata_height: None
        }
        .halo_pixels(),
        0
    );
    assert_eq!(DemAlgorithm::Slope { z_factor: 1.0 }.output_channels(), 1);
    assert!(
        DemAlgorithm::Curvature {
            kind: CurvatureKind::Mean,
            z_factor: 1.0
        }
        .uses_ground_meters()
    );
    assert!(DemAlgorithm::Tri { normalize: true }.uses_ground_meters());
    assert!(!DemAlgorithm::Tri { normalize: false }.uses_ground_meters());
    assert!(DemAlgorithm::Roughness { normalize: true }.uses_ground_meters());
    assert!(!DemAlgorithm::Roughness { normalize: false }.uses_ground_meters());
    assert!(
        DemAlgorithm::Tpi {
            radius: 4,
            radius_m: None,
            normalize: true
        }
        .uses_ground_meters()
    );
    assert!(
        DemAlgorithm::Tpi {
            radius: 1,
            radius_m: Some(100.0),
            normalize: true
        }
        .uses_ground_meters()
    );
    assert!(
        DemAlgorithm::Tpi {
            radius: 1,
            radius_m: Some(100.0),
            normalize: false
        }
        .uses_ground_meters()
    );
    assert!(
        !DemAlgorithm::Tpi {
            radius: 4,
            radius_m: None,
            normalize: false
        }
        .uses_ground_meters()
    );
    assert!(!DemAlgorithm::Slope { z_factor: 1.0 }.uses_ground_meters());
    assert!(!DemAlgorithm::Aspect.uses_ground_meters());
    assert_eq!(
        DemAlgorithm::Curvature {
            kind: CurvatureKind::Mean,
            z_factor: 1.0
        }
        .output_channels(),
        1
    );
    assert_eq!(
        DemAlgorithm::ShadedRelief {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0,
            blend_intensity: 0.6,
            multidirectional: false,
            cast_shadows: false,
            ambient_svf: 0.0,
            shadow_radius: 32,
            penumbra_deg: 0.53,
        }
        .output_channels(),
        3
    );
    assert_eq!(
        DemAlgorithm::ShadedRelief {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0,
            blend_intensity: 0.6,
            multidirectional: false,
            cast_shadows: false,
            ambient_svf: 0.0,
            shadow_radius: 32,
            penumbra_deg: 0.53,
        }
        .halo_pixels(),
        1
    );
    let sr_horizon = DemAlgorithm::ShadedRelief {
        azimuth_deg: 315.0,
        altitude_deg: 45.0,
        z_factor: 1.0,
        blend_intensity: 0.6,
        multidirectional: false,
        cast_shadows: true,
        ambient_svf: 0.4,
        shadow_radius: 48,
        penumbra_deg: 0.53,
    };
    assert_eq!(sr_horizon.halo_pixels(), 48);
    assert!(sr_horizon.uses_ground_meters());
    assert!(sr_horizon.uses_horizon_lighting());
    assert_eq!(
        DemAlgorithm::Svf {
            radius: 32,
            directions: 8,
            z_factor: 1.0
        }
        .gpu_mode(),
        Some(11)
    );
    assert_eq!(
        DemAlgorithm::Openness {
            kind: OpennessKind::Negative,
            radius: 24,
            directions: 16,
            z_factor: 1.0,
        }
        .gpu_mode(),
        Some(12)
    );
    assert_eq!(
        DemAlgorithm::Openness {
            kind: OpennessKind::Negative,
            radius: 24,
            directions: 16,
            z_factor: 1.0,
        }
        .gpu_submode(),
        1
    );
    assert_eq!(
        DemAlgorithm::Shadows {
            azimuth_deg: 315.0,
            altitude_deg: 25.0,
            radius: 64,
            z_factor: 1.0,
            penumbra_deg: 0.53,
        }
        .halo_pixels(),
        64
    );
    assert_eq!(
        OpennessKind::from_str_opt("positive"),
        Some(OpennessKind::Positive)
    );
    assert_eq!(
        OpennessKind::from_str_opt("negative"),
        Some(OpennessKind::Negative)
    );
    assert_eq!(OpennessKind::from_str_opt("bogus"), None);
    assert!(
        DemAlgorithm::Terrarium {
            nodata_height: None
        }
        .is_colorized_rgba()
    );
    assert!(!DemAlgorithm::Slope { z_factor: 1.0 }.is_colorized_rgba());
    assert_eq!(
        DemAlgorithm::Contours {
            increment: 10.0,
            thickness: 1,
            minz: 0.0,
            maxz: 100.0
        }
        .gpu_mode(),
        Some(14)
    );

    assert!(
        DemAlgorithm::Terrarium {
            nodata_height: None
        }
        .is_terrain_rgb_encoding()
    );
    assert!(
        DemAlgorithm::TerrainRgb {
            nodata_height: None
        }
        .is_terrain_rgb_encoding()
    );
    assert!(!DemAlgorithm::Aspect.is_terrain_rgb_encoding());
    assert!(!DemAlgorithm::Slope { z_factor: 1.0 }.is_terrain_rgb_encoding());
}

#[test]
fn named_enums_display_and_from_str_roundtrip() {
    for st in [
        SampleType::Bool,
        SampleType::Uint8,
        SampleType::Int8,
        SampleType::Uint16,
        SampleType::Int16,
        SampleType::Uint32,
        SampleType::Int32,
        SampleType::Uint64,
        SampleType::Int64,
        SampleType::Float16,
        SampleType::Float32,
        SampleType::Float64,
        SampleType::CInt16,
        SampleType::CInt32,
        SampleType::CFloat32,
        SampleType::CFloat64,
    ] {
        let s = st.to_string();
        assert_eq!(s.parse::<SampleType>().unwrap(), st);
    }
    let err = "bogus".parse::<SampleType>().unwrap_err();
    assert!(err.to_string().contains("float32"));

    for cm in [
        ComplexMode::Amplitude,
        ComplexMode::Intensity,
        ComplexMode::Db,
        ComplexMode::Phase,
        ComplexMode::Real,
        ComplexMode::Imag,
        ComplexMode::Coherence,
    ] {
        assert_eq!(cm.to_string().parse::<ComplexMode>().unwrap(), cm);
    }
    assert!(
        "bogus"
            .parse::<ComplexMode>()
            .unwrap_err()
            .to_string()
            .contains("amplitude")
    );

    for ck in [
        CurvatureKind::Mean,
        CurvatureKind::Profile,
        CurvatureKind::Planform,
        CurvatureKind::Tangential,
        CurvatureKind::Gaussian,
    ] {
        assert_eq!(ck.to_string().parse::<CurvatureKind>().unwrap(), ck);
    }
    assert!(
        "bogus"
            .parse::<CurvatureKind>()
            .unwrap_err()
            .to_string()
            .contains("mean")
    );

    for ok in [OpennessKind::Positive, OpennessKind::Negative] {
        assert_eq!(ok.to_string().parse::<OpennessKind>().unwrap(), ok);
    }
    assert!(
        "bogus"
            .parse::<OpennessKind>()
            .unwrap_err()
            .to_string()
            .contains("positive")
    );

    for pm in [
        PansharpenMethod::Brovey,
        PansharpenMethod::Ihs,
        PansharpenMethod::Weighted,
        PansharpenMethod::Hpm,
    ] {
        assert_eq!(pm.to_string().parse::<PansharpenMethod>().unwrap(), pm);
    }
    assert!(
        "bogus"
            .parse::<PansharpenMethod>()
            .unwrap_err()
            .to_string()
            .contains("brovey")
    );

    for sa in [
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
        SpeckleAlgorithm::RefinedLee {
            window: 7,
            looks: 1.0,
            to_db: false,
        },
    ] {
        assert_eq!(sa.to_string().parse::<SpeckleAlgorithm>().unwrap(), sa);
    }
    assert!(
        "bogus"
            .parse::<SpeckleAlgorithm>()
            .unwrap_err()
            .to_string()
            .contains("lee")
    );

    for op in [
        TemporalOp::Mean,
        TemporalOp::Std,
        TemporalOp::Min,
        TemporalOp::Max,
        TemporalOp::TrendSlope,
        TemporalOp::Anomaly,
        TemporalOp::Zscore,
        TemporalOp::HarmonicAmp,
        TemporalOp::HarmonicPhase,
        TemporalOp::DeseasonalizedAnomaly,
        TemporalOp::TheilSen,
        TemporalOp::CountAbove,
        TemporalOp::CountBelow,
        TemporalOp::DegreeDays,
    ] {
        assert_eq!(op.to_string().parse::<TemporalOp>().unwrap(), op);
    }
    assert!(
        "bogus"
            .parse::<TemporalOp>()
            .unwrap_err()
            .to_string()
            .contains("mean")
    );
}

#[test]
fn per_band_fill_respects_absent_and_invalid_masks() {
    let fill = NodataFill::PerBand(&[-20001., 20006., f64::NAN]);
    assert_eq!(fill.uniform(), None);
    assert_eq!(fill.missing(0, Some(255.)), -20001.);
    assert_eq!(fill.missing(1, Some(f64::MAX)), 20006.);
    assert!(fill.missing(2, Some(1.)).is_nan());
    assert!(fill.missing(3, Some(1.)).is_nan());
    assert_eq!(fill.missing(1, None), 20006.);
    assert!(fill.missing(2, None).is_nan());
    for mask in [Some(0.), Some(f64::MIN), Some(f64::NAN)] {
        assert!(fill.missing(0, mask).is_nan());
    }
    let raw = NodataFill::Uniform(Some(-9999.));
    assert_eq!(raw.missing(1, None), -9999.);
    assert_eq!(raw.missing(1, Some(1.)), -9999.);
    assert!(raw.missing(1, Some(0.)).is_nan());
}

#[test]
fn mask_validity_retype_and_exact_int_conversions() {
    // is_valid_mask_sample
    assert!(is_valid_mask_sample(255.0));
    assert!(is_valid_mask_sample(f64::MIN_POSITIVE));
    assert!(!is_valid_mask_sample(0.0));
    assert!(!is_valid_mask_sample(-0.0));
    assert!(!is_valid_mask_sample(-1.0));
    assert!(!is_valid_mask_sample(f64::from(f32::MIN)));
    assert!(!is_valid_mask_sample(f64::NAN));
    assert!(!is_valid_mask_sample(f64::INFINITY));
    assert!(!is_valid_mask_sample(f64::NEG_INFINITY));

    // retype_value_with_mask
    assert_eq!(
        retype_value_with_mask(f64::NAN, Some(255.0), Some(-9999.0)),
        -9999.0
    );
    assert_eq!(retype_value_with_mask(f64::NAN, Some(1.0), None), 0.0);
    assert!(retype_value_with_mask(f64::NAN, Some(0.0), Some(-9999.0)).is_nan());
    assert!(retype_value_with_mask(f64::NAN, Some(-1.0), Some(-9999.0)).is_nan());
    assert!(retype_value_with_mask(f64::NAN, Some(f64::NAN), Some(-9999.0)).is_nan());
    assert!(retype_value_with_mask(f64::NAN, None, Some(-9999.0)).is_nan());
    assert_eq!(
        retype_value_with_mask(42.5, Some(255.0), Some(-9999.0)),
        42.5
    );
    assert_eq!(
        retype_value_with_mask(f64::INFINITY, Some(255.0), Some(-9999.0)),
        f64::INFINITY
    );

    // exact_i64_from_f64
    assert_eq!(exact_i64_from_f64(0.0), Some(0));
    assert_eq!(exact_i64_from_f64(-0.0), Some(0));
    assert_eq!(exact_i64_from_f64(-42.0), Some(-42));
    assert_eq!(exact_i64_from_f64(i64::MIN as f64), Some(i64::MIN));
    assert_eq!(
        exact_i64_from_f64(9_223_372_036_854_774_784.0),
        Some(9_223_372_036_854_774_784)
    );
    // 2^63 (i64::MAX as f64) is out of range for i64
    assert_eq!(exact_i64_from_f64(i64::MAX as f64), None);
    assert_eq!(exact_i64_from_f64(-9_223_372_036_854_777_856.0), None);
    assert_eq!(exact_i64_from_f64(1.5), None);
    assert_eq!(exact_i64_from_f64(f64::NAN), None);
    assert_eq!(exact_i64_from_f64(f64::INFINITY), None);

    // exact_u64_from_f64
    assert_eq!(exact_u64_from_f64(0.0), Some(0));
    assert_eq!(exact_u64_from_f64(-0.0), Some(0));
    assert_eq!(
        exact_u64_from_f64(18_446_744_073_709_549_568.0),
        Some(18_446_744_073_709_549_568)
    );
    // 2^64 (u64::MAX as f64) is out of range for u64
    assert_eq!(exact_u64_from_f64(u64::MAX as f64), None);
    assert_eq!(exact_u64_from_f64(-1.0), None);
    assert_eq!(exact_u64_from_f64(0.25), None);
    assert_eq!(exact_u64_from_f64(f64::NAN), None);
    assert_eq!(exact_u64_from_f64(f64::NEG_INFINITY), None);
}

#[test]
fn f32_npy_shape_valid_and_malformed_headers() {
    let make_npy = |header: &str| {
        let hb = header.as_bytes();
        let mut out = Vec::with_capacity(10 + hb.len());
        out.extend_from_slice(b"\x93NUMPY\x01\x00");
        out.extend_from_slice(&(hb.len() as u16).to_le_bytes());
        out.extend_from_slice(hb);
        out
    };

    let npy_1d = make_npy("{'descr': '<f4', 'fortran_order': False, 'shape': (12,), }\n");
    assert_eq!(f32_npy_shape(&npy_1d), Some((vec![12], npy_1d.len())));

    let npy_3d = make_npy("{'descr': '<f4', 'fortran_order': False, 'shape': (3, 256, 256), }\n");
    assert_eq!(
        f32_npy_shape(&npy_3d),
        Some((vec![3, 256, 256], npy_3d.len()))
    );

    let npy_scalar = make_npy("{'descr': '<f4', 'fortran_order': False, 'shape': (), }\n");
    assert_eq!(f32_npy_shape(&npy_scalar), Some((vec![], npy_scalar.len())));

    for shape in ["2,,3", ",", "2, ,3", "4,,", ",4"] {
        let header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({shape})}}");
        assert!(parse_npy_header(&make_npy(&header)).is_none(), "{shape}");
    }
    let spaced = make_npy("{'descr' :'<f4', 'fortran_order':False, 'shape' :  ( 2, 3, )}");
    assert_eq!(f32_npy_shape(&spaced), Some((vec![2, 3], spaced.len())));

    // Malformed / rejected headers
    assert_eq!(f32_npy_shape(b"short"), None);
    assert_eq!(f32_npy_shape(b"\x93NUMPY\x02\x00\x00\x00"), None);
    // Header length exceeds buffer
    assert_eq!(f32_npy_shape(b"\x93NUMPY\x01\x00\xff\x00abc"), None);
    // Wrong descr / fortran_order / missing shape / non-numeric dim
    assert_eq!(
        f32_npy_shape(&make_npy(
            "{'descr': '<f8', 'fortran_order': False, 'shape': (4,)}"
        )),
        None
    );
    assert_eq!(
        f32_npy_shape(&make_npy(
            "{'descr': '<f4', 'fortran_order': True, 'shape': (4,)}"
        )),
        None
    );
    assert_eq!(
        f32_npy_shape(&make_npy(
            "{'descr': '<f4', 'fortran_order': False, 'shape': (abc,)}"
        )),
        None
    );
    assert_eq!(
        f32_npy_shape(&make_npy("{'descr': '<f4', 'fortran_order': False}")),
        None
    );
    // Invalid UTF-8 in header
    let mut bad_utf8 = b"\x93NUMPY\x01\x00\x02\x00".to_vec();
    bad_utf8.extend_from_slice(&[0xFF, 0xFE]);
    assert_eq!(f32_npy_shape(&bad_utf8), None);
}

#[test]
fn bboxes_intersect_and_sample_type_complex_and_complex_mode() {
    // bboxes_intersect
    let a = [0.0, 0.0, 10.0, 10.0];
    assert!(bboxes_intersect(a, [5.0, 5.0, 15.0, 15.0]));
    assert!(bboxes_intersect(a, [10.0, 10.0, 20.0, 20.0])); // touching corner
    assert!(!bboxes_intersect(a, [10.1, 0.0, 20.0, 10.0]));
    assert!(!bboxes_intersect(a, [0.0, -5.0, 10.0, -0.1]));
    assert!(!bboxes_intersect(a, [f64::NAN, 0.0, 5.0, 5.0]));

    // SampleType is_complex & component_bytes invariant
    let all = [
        SampleType::Bool,
        SampleType::Uint1,
        SampleType::Uint4,
        SampleType::Uint8,
        SampleType::Int8,
        SampleType::Uint12,
        SampleType::Uint16,
        SampleType::Int16,
        SampleType::Uint32,
        SampleType::Int32,
        SampleType::Uint64,
        SampleType::Int64,
        SampleType::Float16,
        SampleType::Float32,
        SampleType::Float64,
        SampleType::CInt16,
        SampleType::CInt32,
        SampleType::CFloat32,
        SampleType::CFloat64,
    ];
    for st in all {
        if st.is_complex() {
            assert_eq!(st.component_bytes() * 2, st.bytes_per_sample(), "st={st:?}");
            assert_eq!(st.reported_range(), None);
            assert_eq!(st.storable_range(), None);
        } else {
            assert_eq!(st.component_bytes(), st.bytes_per_sample(), "st={st:?}");
        }
    }
    assert_eq!(
        SampleType::from_numpy_name("CInt16"),
        Some(SampleType::CInt16)
    );
    assert_eq!(
        SampleType::from_numpy_name("CInt32"),
        Some(SampleType::CInt32)
    );
    assert_eq!(
        SampleType::from_numpy_name("CFloat32"),
        Some(SampleType::CFloat32)
    );
    assert_eq!(
        SampleType::from_numpy_name("CFloat64"),
        Some(SampleType::CFloat64)
    );
    assert_eq!(SampleType::Uint12.row_bytes(usize::MAX / 3 + 1, 1), None);
    assert_eq!(SampleType::CFloat64.row_bytes(4, 2), Some(128));

    // ComplexMode aliases, default, is_coherence, default_rescale
    assert_eq!(ComplexMode::default(), ComplexMode::Amplitude);
    assert_eq!(
        ComplexMode::from_str_opt("amp"),
        Some(ComplexMode::Amplitude)
    );
    assert_eq!(
        ComplexMode::from_str_opt("MAG"),
        Some(ComplexMode::Amplitude)
    );
    assert_eq!(
        ComplexMode::from_str_opt("magnitude"),
        Some(ComplexMode::Amplitude)
    );
    assert_eq!(
        ComplexMode::from_str_opt("power"),
        Some(ComplexMode::Intensity)
    );
    assert_eq!(
        ComplexMode::from_str_opt("pwr"),
        Some(ComplexMode::Intensity)
    );
    assert_eq!(ComplexMode::from_str_opt("angle"), Some(ComplexMode::Phase));
    assert_eq!(ComplexMode::from_str_opt("re"), Some(ComplexMode::Real));
    assert_eq!(ComplexMode::from_str_opt("im"), Some(ComplexMode::Imag));
    assert_eq!(
        ComplexMode::from_str_opt("coh"),
        Some(ComplexMode::Coherence)
    );
    assert_eq!(
        ComplexMode::from_str_opt("this_is_over_sixteen_chars"),
        None
    );

    assert!(ComplexMode::Coherence.is_coherence());
    assert!(!ComplexMode::Amplitude.is_coherence());
    assert_eq!(ComplexMode::Db.default_rescale(), (-25.0, 0.0));
    assert_eq!(
        ComplexMode::Phase.default_rescale(),
        (-std::f32::consts::PI, std::f32::consts::PI)
    );
    assert_eq!(ComplexMode::Coherence.default_rescale(), (0.0, 1.0));
    assert_eq!(ComplexMode::Intensity.default_rescale(), (0.0, 1.0));
}

#[test]
fn safe_rescale_denom_handles_tiny_nan_zero_and_infinite_spans() {
    assert_eq!(safe_rescale_denom(0.0, 1e-15), 1e-15);
    assert_eq!(safe_rescale_denom(5.0, 5.0), 1e-20);
    assert_eq!(safe_rescale_denom(f32::NAN, 1.0), 1.0);
    assert_eq!(safe_rescale_denom(0.0, f32::NAN), 1.0);
    assert_eq!(safe_rescale_denom(-3e38, 3e38), f32::INFINITY);
    assert_eq!(255.0 / safe_rescale_denom(-3e38, 3e38), 0.0);
    assert_eq!(safe_rescale_denom(10.0, 2.0), -8.0);
}

#[test]
fn rescale_truncates_after_division() {
    let samples = [79.0, 158.0, f32::from_bits(0x42cdffff)];
    let spans = [237.0, 237.0, 103.0];
    for (start, end, expected) in [
        ([0.0; 3], spans, [85, 170, 254]),
        (spans, [0.0; 3], [170, 85, 0]),
        (spans, spans, [0; 3]),
    ] {
        let ramps = RescaleSpec::rgb(start, end);
        assert_eq!(
            std::array::from_fn(|i| ramps[i].apply_u8(samples[i])),
            expected
        );
    }
}

#[test]
fn rescale_preserves_integer_endpoints() {
    for span in 1..=u16::MAX {
        let (min, max) = (27.0, 27.0 + f32::from(span));
        let ramp = RescaleSpec::new(min, max);
        assert_eq!(ramp.apply_u8(min), 0, "span {span}");
        assert_eq!(ramp.apply_u8(max), 255, "span {span}");
    }
    let values = [
        0.,
        27.,
        130.5,
        234.,
        255.,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
    ];
    assert_eq!(
        values.map(|v| RescaleSpec::new(27., 234.).apply_u8(v)),
        [0, 0, 127, 255, 255, 0, 255, 0]
    );
    assert_eq!(
        values.map(|v| RescaleSpec::new(234., 27.).apply_u8(v)),
        [255, 255, 127, 0, 0, 255, 0, 0]
    );
    assert_eq!(
        values.map(|v| RescaleSpec::new(27., 27.).apply_u8(v)),
        [0; 8]
    );
    for ramp in [
        RescaleSpec::new(f32::NAN, 234.),
        RescaleSpec::new(27., f32::NAN),
    ] {
        assert_eq!(values.map(|v| ramp.apply_u8(v)), [0; 8]);
    }
}

#[test]
fn checked_boolean_environment_distinguishes_typos_from_absence() {
    use env_parse::{env_bool_checked, env_truthy};
    const KEY: &str = "COGZILLA_TEST_BOOL_CHECKED";
    if std::env::var_os("COGZILLA_TEST_BOOL_CHILD").is_some() {
        assert_eq!(env_bool_checked(KEY).unwrap(), None);
        assert_eq!(
            env_bool_checked("COGZILLA_TEST_BOOL_CHILD").unwrap(),
            Some(true)
        );
        assert_eq!(
            env_bool_checked("COGZILLA_TEST_BOOL_FALSE").unwrap(),
            Some(false)
        );
        assert!(env_bool_checked("COGZILLA_TEST_BOOL_TYPO").is_err());
        assert!(!env_truthy("COGZILLA_TEST_BOOL_TYPO"));
        return;
    }
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .arg("checked_boolean_environment_distinguishes_typos_from_absence")
        .env_remove(KEY)
        .env("COGZILLA_TEST_BOOL_CHILD", " Yes ")
        .env("COGZILLA_TEST_BOOL_FALSE", "off")
        .env("COGZILLA_TEST_BOOL_TYPO", "treu")
        .output()
        .unwrap();
    assert!(
        child.status.success(),
        "{}",
        String::from_utf8_lossy(&child.stdout)
    );
}
