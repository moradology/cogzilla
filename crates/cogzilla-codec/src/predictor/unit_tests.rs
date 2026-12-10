use super::*;

fn assert_block_stats_eq(got: BlockStats, exp: BlockStats, ctx: &str) {
    assert_eq!(got.all_nodata, exp.all_nodata, "all_nodata mismatch: {ctx}");
    assert_eq!(got.no_nodata, exp.no_nodata, "no_nodata mismatch: {ctx}");
    if exp.min.is_nan() {
        assert!(got.min.is_nan(), "expected NaN min: {ctx}");
    } else {
        assert_eq!(got.min.to_bits(), exp.min.to_bits(), "min mismatch: {ctx}");
    }
    if exp.max.is_nan() {
        assert!(got.max.is_nan(), "expected NaN max: {ctx}");
    } else {
        assert_eq!(got.max.to_bits(), exp.max.to_bits(), "max mismatch: {ctx}");
    }
}

#[test]
fn validate_tile_buf_accepts_exact_oversized_and_zero_dims() {
    assert_eq!(validate_tile_buf(24, 3, 2, 1, 4).unwrap(), (6, 3, 12));
    // Trailing extra bytes are permitted.
    assert_eq!(validate_tile_buf(100, 3, 2, 4, 2).unwrap(), (6, 12, 24));
    // Zero dimensions succeed with empty buffers.
    assert_eq!(validate_tile_buf(0, 0, 4, 3, 4).unwrap(), (0, 0, 0));
    assert_eq!(validate_tile_buf(0, 4, 0, 3, 4).unwrap(), (0, 12, 48));
    assert_eq!(validate_tile_buf(0, 4, 4, 0, 4).unwrap(), (16, 0, 0));
}

#[test]
fn validate_tile_buf_rejects_short_and_overflowing_dims() {
    assert!(matches!(
        validate_tile_buf(23, 3, 2, 1, 4),
        Err(CodecError::SizeMismatch {
            expected: 24,
            got: 23
        })
    ));
    // Overflow in w * bands_in_tile.
    assert!(matches!(
        validate_tile_buf(64, 2, 1, usize::MAX, 1),
        Err(CodecError::SizeMismatch {
            expected: usize::MAX,
            got: 64
        })
    ));
    // Overflow in samples_per_row * bytes_per_sample.
    assert!(matches!(
        validate_tile_buf(64, 1, 1, (usize::MAX / 2) + 1, 2),
        Err(CodecError::SizeMismatch {
            expected: usize::MAX,
            got: 64
        })
    ));
    // Overflow in row_bytes * h.
    assert!(matches!(
        validate_tile_buf(64, 1, 2, usize::MAX / 2, 2),
        Err(CodecError::SizeMismatch {
            expected: usize::MAX,
            got: 64
        })
    ));
}

#[test]
fn finalize_stats_handles_all_nodata_all_valid_and_mixed() {
    assert_block_stats_eq(
        finalize_stats(false, true, f32::INFINITY, f32::NEG_INFINITY),
        BlockStats::ALL_NODATA,
        "all nodata",
    );
    assert_block_stats_eq(
        finalize_stats(false, false, f32::INFINITY, f32::NEG_INFINITY),
        BlockStats::ALL_NODATA,
        "empty tile",
    );
    assert_block_stats_eq(
        finalize_stats(true, false, -12.5, 42.25),
        BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: -12.5,
            max: 42.25,
        },
        "all valid",
    );
    assert_block_stats_eq(
        finalize_stats(true, true, -12.5, 42.25),
        BlockStats {
            all_nodata: false,
            no_nodata: false,
            min: -12.5,
            max: 42.25,
        },
        "mixed valid and nodata",
    );
}

#[test]
fn check_val_f32_and_f64_handle_nan_signed_zero_infinities_and_nodata() {
    // f32
    let (v, nd) = check_val(f32::NAN, None);
    assert!(v.is_nan() && nd);
    let (v, nd) = check_val(f32::from_bits(0xFFC0_0001), Some(-9999.0));
    assert!(v.is_nan() && nd);
    let (v, nd) = check_val(-9999.0, Some(-9999.0));
    assert!(v.is_nan() && nd);
    // IEEE 754: -0.0 == 0.0
    let (v, nd) = check_val(-0.0, Some(0.0));
    assert!(v.is_nan() && nd);
    // Preserves -0.0 sign bit and subnormals when not nodata.
    let (v, nd) = check_val(-0.0, Some(1.0));
    assert!(!nd && v.to_bits() == (-0.0f32).to_bits());
    let sub32 = f32::from_bits(1);
    let (v, nd) = check_val(sub32, None);
    assert!(!nd && v.to_bits() == sub32.to_bits());
    let (v, nd) = check_val(f32::INFINITY, Some(-9999.0));
    assert!(!nd && v == f32::INFINITY);
    let (v, nd) = check_val(f32::NEG_INFINITY, None);
    assert!(!nd && v == f32::NEG_INFINITY);

    // f64
    let (v, nd) = check_val_f64(f64::NAN, None);
    assert!(v.is_nan() && nd);
    let (v, nd) = check_val_f64(-9999.0, Some(-9999.0));
    assert!(v.is_nan() && nd);
    let (v, nd) = check_val_f64(-0.0, Some(0.0));
    assert!(v.is_nan() && nd);
    let (v, nd) = check_val_f64(-0.0, Some(1.0));
    assert!(!nd && v.to_bits() == (-0.0f64).to_bits());
    let sub64 = f64::from_bits(1);
    let (v, nd) = check_val_f64(sub64, None);
    assert!(!nd && v.to_bits() == sub64.to_bits());
    let (v, nd) = check_val_f64(f64::INFINITY, Some(0.0));
    assert!(!nd && v == f64::INFINITY);
}

#[test]
fn clamp_f64_stat_clamps_finite_extremes_and_preserves_non_finite() {
    assert_eq!(clamp_f64_stat(0.0), 0.0f32);
    assert_eq!(clamp_f64_stat(-123.5), -123.5f32);
    assert_eq!(clamp_f64_stat(1e100), f32::MAX);
    assert_eq!(clamp_f64_stat(f64::MAX), f32::MAX);
    assert_eq!(clamp_f64_stat(-1e100), f32::MIN);
    assert_eq!(clamp_f64_stat(f64::MIN), f32::MIN);
    assert_eq!(clamp_f64_stat(f64::INFINITY), f32::INFINITY);
    assert_eq!(clamp_f64_stat(f64::NEG_INFINITY), f32::NEG_INFINITY);
    assert!(clamp_f64_stat(f64::NAN).is_nan());
}

#[test]
fn check_complex_f32_and_f64_normalize_nodata_non_finite_and_track_amplitude() {
    // f32 complex
    let mut av = false;
    let mut an = false;
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;

    // Valid (3, 4) -> amp 5.0
    let (re, im) = check_complex_f32(3.0, 4.0, Some(-9999.0), &mut av, &mut an, &mut mn, &mut mx);
    assert_eq!((re, im), (3.0, 4.0));
    assert!(av && !an && (mn - 5.0).abs() < 1e-6 && (mx - 5.0).abs() < 1e-6);

    // Nodata sentinel forms: (nd, 0.0), (nd, -0.0), (nd, nd)
    for (r, i) in [(-9999.0, 0.0), (-9999.0, -0.0), (-9999.0, -9999.0)] {
        let (re, im) = check_complex_f32(r, i, Some(-9999.0), &mut av, &mut an, &mut mn, &mut mx);
        assert!(re.is_nan() && im.is_nan());
    }
    assert!(an);

    // Non-matching imaginary component with re == nd is valid, not nodata.
    let (re, im) = check_complex_f32(
        -9999.0,
        1.0,
        Some(-9999.0),
        &mut av,
        &mut an,
        &mut mn,
        &mut mx,
    );
    assert_eq!((re, im), (-9999.0, 1.0));
    assert!(mx > 9998.0);

    // Non-finite real or imaginary becomes (NaN, NaN).
    for (r, i) in [
        (f32::NAN, 1.0),
        (1.0, f32::NAN),
        (f32::INFINITY, 0.0),
        (0.0, f32::NEG_INFINITY),
    ] {
        let (re, im) = check_complex_f32(r, i, None, &mut av, &mut an, &mut mn, &mut mx);
        assert!(re.is_nan() && im.is_nan());
    }

    // f64 complex
    let mut av64 = false;
    let mut an64 = false;
    let mut mn64 = f64::INFINITY;
    let mut mx64 = f64::NEG_INFINITY;

    let (re, im) = check_complex_f64(
        -5.0,
        12.0,
        Some(-9999.0),
        &mut av64,
        &mut an64,
        &mut mn64,
        &mut mx64,
    );
    assert_eq!((re, im), (-5.0, 12.0));
    assert!(av64 && !an64 && (mn64 - 13.0).abs() < 1e-12 && (mx64 - 13.0).abs() < 1e-12);

    let (re, im) = check_complex_f64(
        -9999.0,
        0.0,
        Some(-9999.0),
        &mut av64,
        &mut an64,
        &mut mn64,
        &mut mx64,
    );
    assert!(re.is_nan() && im.is_nan() && an64);

    let (re, im) = check_complex_f64(
        -9999.0,
        -9999.0,
        Some(-9999.0),
        &mut av64,
        &mut an64,
        &mut mn64,
        &mut mx64,
    );
    assert!(re.is_nan() && im.is_nan());

    let (re, im) = check_complex_f64(
        0.0,
        -9999.0,
        Some(-9999.0),
        &mut av64,
        &mut an64,
        &mut mn64,
        &mut mx64,
    );
    assert_eq!((re, im), (0.0, -9999.0));
    assert!((mx64 - 9999.0).abs() < 1e-12);

    let (re, im) = check_complex_f64(
        1.0,
        f64::INFINITY,
        None,
        &mut av64,
        &mut an64,
        &mut mn64,
        &mut mx64,
    );
    assert!(re.is_nan() && im.is_nan());
}

#[test]
fn prefix_sum_scalar_roundtrips_horizontal_diff_across_strides_and_wrapping() {
    for stride in [1usize, 2, 3, 4, 5, 7, 8, 16] {
        for len in [
            0usize, 1, 2, 3, 4, 5, 7, 15, 16, 17, 31, 32, 33, 48, 49, 64, 65,
        ] {
            // `prefix_sum_scalar` stride-3 fast path expects len == 0 or len >= 3.
            if stride == 3 && (len == 1 || len == 2) {
                continue;
            }
            for pattern in 0..4u8 {
                let orig: Vec<u8> = (0..len)
                    .map(|i| match pattern {
                        0 => 0xFF,
                        1 => {
                            if i % 2 == 0 {
                                0x80
                            } else {
                                0x7F
                            }
                        }
                        2 => (i as u8).wrapping_mul(17).wrapping_add(1),
                        _ => ((i.wrapping_mul(131) ^ (i >> 2) ^ 0xA5) & 0xFF) as u8,
                    })
                    .collect();
                let mut diff = orig.clone();
                for i in (stride..len).rev() {
                    diff[i] = diff[i].wrapping_sub(diff[i - stride]);
                }
                prefix_sum_scalar(&mut diff, stride);
                assert_eq!(
                    diff, orig,
                    "roundtrip mismatch stride={stride} len={len} pattern={pattern}"
                );
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn prefix_sum_stride1_neon_matches_scalar_exhaustive_tails_and_wrapping() {
    let mut lens: Vec<usize> = (0..=67).collect();
    lens.extend([127, 128, 129, 255, 256, 257]);
    for len in lens {
        for pattern in 0..4u8 {
            let input: Vec<u8> = (0..len)
                .map(|i| match pattern {
                    0 => 0xFF,
                    1 => 0x01,
                    2 => 0x80,
                    _ => ((i.wrapping_mul(59) ^ (i >> 3) ^ 0xC3) & 0xFF) as u8,
                })
                .collect();
            let mut expected = input.clone();
            let mut got = input;
            prefix_sum_scalar(&mut expected, 1);
            // SAFETY: NEON is mandatory on `aarch64`; bounds are checked inside `prefix_sum_stride1_simd`.
            unsafe { prefix_sum_stride1_simd(&mut got) };
            assert_eq!(
                got, expected,
                "stride1 NEON mismatch len={len} pattern={pattern}"
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn prefix_sum_stride3_neon_matches_scalar_exhaustive_tails_and_wrapping() {
    let mut lens: Vec<usize> = vec![0];
    lens.extend(3..=105);
    lens.extend([143, 144, 145, 287, 288, 291]);
    for len in lens {
        for pattern in 0..4u8 {
            let input: Vec<u8> = (0..len)
                .map(|i| match pattern {
                    0 => 0xFF,
                    1 => 0x01,
                    2 => 0x80,
                    _ => ((i.wrapping_mul(67) ^ (i >> 2) ^ 0x5A) & 0xFF) as u8,
                })
                .collect();
            let mut expected = input.clone();
            let mut got = input;
            prefix_sum_scalar(&mut expected, 3);
            // SAFETY: NEON is mandatory on `aarch64`; bounds are checked inside `prefix_sum_stride3_simd`.
            unsafe { prefix_sum_stride3_simd(&mut got) };
            assert_eq!(
                got, expected,
                "stride3 NEON mismatch len={len} pattern={pattern}"
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn prefix_sum_stride1_avx2_matches_scalar_exhaustive_tails_and_wrapping() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    let mut lens: Vec<usize> = (0..=67).collect();
    lens.extend([127, 128, 129, 255, 256, 257]);
    for len in lens {
        for pattern in 0..4u8 {
            let input: Vec<u8> = (0..len)
                .map(|i| match pattern {
                    0 => 0xFF,
                    1 => 0x01,
                    2 => 0x80,
                    _ => ((i.wrapping_mul(59) ^ (i >> 3) ^ 0xC3) & 0xFF) as u8,
                })
                .collect();
            let mut expected = input.clone();
            let mut got = input;
            prefix_sum_scalar(&mut expected, 1);
            // SAFETY: AVX2 availability verified above; bounds are checked inside `prefix_sum_stride1_simd`.
            unsafe { prefix_sum_stride1_simd(&mut got) };
            assert_eq!(
                got, expected,
                "stride1 AVX2 mismatch len={len} pattern={pattern}"
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn prefix_sum_stride3_avx2_matches_scalar_exhaustive_tails_and_wrapping() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    let mut lens: Vec<usize> = vec![0];
    lens.extend(3..=105);
    lens.extend([143, 144, 145, 287, 288, 291]);
    for len in lens {
        for pattern in 0..4u8 {
            let input: Vec<u8> = (0..len)
                .map(|i| match pattern {
                    0 => 0xFF,
                    1 => 0x01,
                    2 => 0x80,
                    _ => ((i.wrapping_mul(67) ^ (i >> 2) ^ 0x5A) & 0xFF) as u8,
                })
                .collect();
            let mut expected = input.clone();
            let mut got = input;
            prefix_sum_scalar(&mut expected, 3);
            // SAFETY: AVX2 availability verified above; bounds are checked inside `prefix_sum_stride3_simd`.
            unsafe { prefix_sum_stride3_simd(&mut got) };
            assert_eq!(
                got, expected,
                "stride3 AVX2 mismatch len={len} pattern={pattern}"
            );
        }
    }
}
