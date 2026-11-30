use cogzilla_tiff::ByteOrder;

use super::*;
use crate::CodecError;
use crate::slab::BandData;

#[test]
fn u8_rgb3_pred1_and_pred2_match_scalar_across_widths_and_nodata() {
    for &(w, h) in &[(1u32, 1u32), (7, 3), (15, 2), (16, 4), (17, 5), (63, 7), (256, 4)] {
        let pixels = (w * h) as usize;
        let raw: Vec<u8> = (0..pixels * 3)
            .map(|i| ((i.wrapping_mul(37) ^ (i >> 3)) & 0xFF) as u8)
            .collect();

        for horizontal_diff in [false, true] {
            for nodata in [None, Some(0.0f32), Some(255.0f32)] {
                let bands = reconstruct_u8(&raw, w, h, 3, horizontal_diff, nodata).unwrap();
                assert_eq!(bands.len(), 3);

                // Scalar reference
                let mut expected = raw.clone();
                if horizontal_diff {
                    for y in 0..h as usize {
                        let row = &mut expected[y * (w as usize) * 3..(y + 1) * (w as usize) * 3];
                        let mut acc = [0u8; 3];
                        for px in row.chunks_exact_mut(3) {
                            for b in 0..3 {
                                acc[b] = acc[b].wrapping_add(px[b]);
                                px[b] = acc[b];
                            }
                        }
                    }
                }
                let nd_u8 = nodata.map(|v| v as u8);
                let mut av = [false; 3];
                let mut an = [false; 3];
                let mut mn = [255u8; 3];
                let mut mx = [0u8; 3];
                for px in expected.chunks_exact(3) {
                    for b in 0..3 {
                        if nd_u8 == Some(px[b]) {
                            an[b] = true;
                        } else {
                            av[b] = true;
                            mn[b] = mn[b].min(px[b]);
                            mx[b] = mx[b].max(px[b]);
                        }
                    }
                }

                for b in 0..3 {
                    let BandData::RgbU8Channel { ref rgb, .. } = bands[b].data else {
                        panic!("expected RgbU8Channel");
                    };
                    assert_eq!(rgb.as_ref(), expected.as_slice());
                    let exp_stats = finalize_stats(
                        av[b],
                        an[b],
                        if av[b] { mn[b] as f32 } else { f32::INFINITY },
                        if av[b] { mx[b] as f32 } else { f32::NEG_INFINITY },
                    );
                    assert_eq!(bands[b].stats.all_nodata, exp_stats.all_nodata);
                    assert_eq!(bands[b].stats.no_nodata, exp_stats.no_nodata);
                    assert_eq!(bands[b].stats.min.to_bits(), exp_stats.min.to_bits());
                    assert_eq!(bands[b].stats.max.to_bits(), exp_stats.max.to_bits());
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn prefix_sum_stride3_neon_matches_scalar() {
    for len in [0usize, 3, 6, 45, 48, 51, 96, 1536, 6144] {
        let input: Vec<u8> = (0..len)
            .map(|i| ((i.wrapping_mul(29) ^ (i >> 2)) & 0xFF) as u8)
            .collect();
        let mut a = input.clone();
        let mut b = input;
        prefix_sum_scalar(&mut a, 3);
        // SAFETY: NEON is mandatory on `aarch64`; `prefix_sum_stride3_neon` bounds all accesses to `b.len()`.
        unsafe { prefix_sum_stride3_neon(&mut b) };
        assert_eq!(a, b, "mismatch for len={len}");
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn prefix_sum_stride3_avx2_matches_scalar() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    for len in [0usize, 3, 6, 12, 15, 18, 24, 48, 51, 96, 1536, 6144] {
        let input: Vec<u8> = (0..len)
            .map(|i| ((i.wrapping_mul(29) ^ (i >> 2)) & 0xFF) as u8)
            .collect();
        let mut a = input.clone();
        let mut b = input;
        prefix_sum_scalar(&mut a, 3);
        // SAFETY: AVX2 availability verified above; `prefix_sum_stride3_avx2` bounds all accesses to `b.len()`.
        unsafe { prefix_sum_stride3_avx2(&mut b) };
        assert_eq!(a, b, "mismatch for len={len}");
    }
}

#[test]
fn reconstruct_uint12_unpacks_odd_and_even_rows_with_nodata() {
    // 3 pixels x 2 rows, 1 band -> 3 samples/row -> 5 bytes/row (MSB-first 12-bit packed)
    // Row 0: [0xABC (2748), 0x123 (291), 0xFFF (4095)] -> bytes: AB C1 23 FF F0
    // Row 1: [0x000 (0),    0x800 (2048), 0x001 (1)]   -> bytes: 00 08 00 00 10
    let raw = [
        0xABu8, 0xC1, 0x23, 0xFF, 0xF0, // row 0
        0x00, 0x08, 0x00, 0x00, 0x10, // row 1
    ];
    let bands = reconstruct_uint12(&raw, 3, 2, 1, Some(0.0)).unwrap();
    assert_eq!(bands.len(), 1);
    match &bands[0].data {
        BandData::U16 { data, nodata } => {
            assert_eq!(&**data, &[2748, 291, 4095, 0, 2048, 1]);
            assert_eq!(*nodata, Some(0));
        }
        _ => panic!("expected BandData::U16"),
    }
    assert!(!bands[0].stats.all_nodata);
    assert!(!bands[0].stats.no_nodata);
    assert_eq!(bands[0].stats.min, 1.0);
    assert_eq!(bands[0].stats.max, 4095.0);
}

#[test]
fn f16_to_f32_handles_normals_subnormals_inf_nan_and_neg_zero() {
    assert_eq!(f16_to_f32(0x0000), 0.0);
    assert!(f16_to_f32(0x8000).is_sign_negative() && f16_to_f32(0x8000) == 0.0);
    assert_eq!(f16_to_f32(0x3C00), 1.0);
    assert_eq!(f16_to_f32(0xBC00), -1.0);
    assert_eq!(f16_to_f32(0x4200), 3.0);
    assert_eq!(f16_to_f32(0x7BFF), 65504.0);
    // Smallest positive subnormal: 2^-24
    assert_eq!(f16_to_f32(0x0001), 2.0_f32.powi(-24));
    assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
    assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
    assert!(f16_to_f32(0x7E00).is_nan());
    // Quantized float16 nodata matching (e.g. GDAL_NODATA="-9999.0" -> stored f16 -10000.0)
    assert_eq!(quantize_f16_nodata(-9999.0), -10000.0);
    assert_eq!(quantize_f16_nodata(65504.0), 65504.0);
    assert_eq!(quantize_f16_nodata(0.0), 0.0);
    assert_eq!(quantize_f16_nodata(1.5), 1.5);
    assert_eq!(quantize_f16_nodata(100_000.0), f32::INFINITY);
}

#[test]
fn reconstruct_f16_supports_none_horizontal_and_floating_point_predictors() {
    // 2x2 single-band values: [1.0 (0x3C00), 3.0 (0x4200); -2.0 (0xC000), -4.0 (0xC400, nodata)]
    let bits: [u16; 4] = [0x3C00, 0x4200, 0xC000, 0xC400];
    let mut raw_le = Vec::new();
    for b in bits {
        raw_le.extend_from_slice(&b.to_le_bytes());
    }
    let bands = reconstruct_f16_uncompressed(&raw_le, 2, 2, 1, ByteOrder::Little, Some(-4.0)).unwrap();
    assert_eq!(bands.len(), 1);
    let vals: Vec<f32> = (0..4).map(|i| bands[0].data.get_f32(i)).collect();
    assert_eq!(vals[0], 1.0);
    assert_eq!(vals[1], 3.0);
    assert_eq!(vals[2], -2.0);
    assert!(vals[3].is_nan());
    assert_eq!(bands[0].stats.min, -2.0);
    assert_eq!(bands[0].stats.max, 3.0);
    assert!(!bands[0].stats.no_nodata);

    // Predictor::FloatingPoint (2-plane MSB-first + horizontal byte delta per row)
    let mut raw_p3 = Vec::new();
    for row in 0..2 {
        let s0 = bits[row * 2].to_be_bytes();
        let s1 = bits[row * 2 + 1].to_be_bytes();
        let planes = [s0[0], s1[0], s0[1], s1[1]];
        let mut enc = [0u8; 4];
        enc[0] = planes[0];
        for i in 1..4 {
            enc[i] = planes[i].wrapping_sub(planes[i - 1]);
        }
        raw_p3.extend_from_slice(&enc);
    }
    let bands_p3 = reconstruct_f16(
        &mut raw_p3,
        2,
        2,
        1,
        ByteOrder::Little,
        cogzilla_tiff::Predictor::FloatingPoint,
        Some(-4.0),
    )
    .unwrap();
    assert_eq!(bands_p3[0].data.get_f32(0), 1.0);
    assert_eq!(bands_p3[0].data.get_f32(1), 3.0);
    assert_eq!(bands_p3[0].data.get_f32(2), -2.0);
    assert!(bands_p3[0].data.get_f32(3).is_nan());

    // Predictor::HorizontalInt (16-bit wrapping delta per row, Big-Endian)
    let mut raw_p2 = Vec::new();
    for row in 0..2 {
        let d0 = bits[row * 2];
        let d1 = bits[row * 2 + 1].wrapping_sub(d0);
        raw_p2.extend_from_slice(&d0.to_be_bytes());
        raw_p2.extend_from_slice(&d1.to_be_bytes());
    }
    let bands_p2 = reconstruct_f16(
        &mut raw_p2,
        2,
        2,
        1,
        ByteOrder::Big,
        cogzilla_tiff::Predictor::HorizontalInt,
        Some(-4.0),
    )
    .unwrap();
    assert_eq!(bands_p2[0].data.get_f32(0), 1.0);
    assert_eq!(bands_p2[0].data.get_f32(1), 3.0);
    assert_eq!(bands_p2[0].data.get_f32(2), -2.0);
    assert!(bands_p2[0].data.get_f32(3).is_nan());
}

#[test]
fn complex_cint16_cfloat32_cfloat64_predictors_decode_with_component_stride() {
    // 1. CFloat32 Predictor 3 (4 byte-planes at component stride 2 * 1 = 2 per pixel)
    let pairs: [(f32, f32); 4] = [(1.5, -2.25), (-0.75, 4.5), (0.0, -3.0), (12.25, 0.5)];
    let mut raw_cf32_p3 = Vec::new();
    for row in 0..2 {
        let comps = [
            pairs[row * 2].0,
            pairs[row * 2].1,
            pairs[row * 2 + 1].0,
            pairs[row * 2 + 1].1,
        ];
        let mut planes = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for &c in &comps {
            let be = c.to_be_bytes();
            for p in 0..4 {
                planes[p].push(be[p]);
            }
        }
        let mut row_bytes = Vec::new();
        for p in &planes {
            row_bytes.extend_from_slice(p);
        }
        // Apply TIFF Predictor 3 horizontal byte diff at component stride 2:
        for i in (2..row_bytes.len()).rev() {
            row_bytes[i] = row_bytes[i].wrapping_sub(row_bytes[i - 2]);
        }
        raw_cf32_p3.extend_from_slice(&row_bytes);
    }
    let bands = reconstruct_complex_float(
        &[],
        Some(&mut raw_cf32_p3),
        2,
        2,
        1,
        false,
        ByteOrder::Little,
        cogzilla_tiff::Predictor::FloatingPoint,
        None,
    )
    .unwrap();
    assert_eq!(bands.len(), 1);
    for (i, &(want_re, want_im)) in pairs.iter().enumerate() {
        let (re, im) = bands[0].data.get_complex_f32(i);
        assert!((re - want_re).abs() < 1e-6 && (im - want_im).abs() < 1e-6);
    }

    // 2. CInt16 Predictor 2 (i16 component stride 2, avoiding carry leak across re/im)
    let ipairs: [(i16, i16); 4] = [(10, -20), (-300, 400), (32000, -32000), (-15, 25)];
    let mut raw_ci16_p2 = Vec::new();
    for row in 0..2 {
        let (r0, i0) = ipairs[row * 2];
        let (r1, i1) = ipairs[row * 2 + 1];
        raw_ci16_p2.extend_from_slice(&r0.to_be_bytes());
        raw_ci16_p2.extend_from_slice(&i0.to_be_bytes());
        raw_ci16_p2.extend_from_slice(&r1.wrapping_sub(r0).to_be_bytes());
        raw_ci16_p2.extend_from_slice(&i1.wrapping_sub(i0).to_be_bytes());
    }
    let ibands = reconstruct_complex_int(
        &raw_ci16_p2,
        2,
        2,
        1,
        false,
        ByteOrder::Big,
        true,
        None,
    )
    .unwrap();
    for (i, &(want_re, want_im)) in ipairs.iter().enumerate() {
        let (re, im) = ibands[0].data.get_complex_f32(i);
        assert_eq!(re, want_re as f32);
        assert_eq!(im, want_im as f32);
    }

    // 3. CFloat64 Predictor 3 (8 byte-planes at component stride 2)
    let dpairs: [(f64, f64); 2] = [(1.125e9, -2.5e-4), (-3.75, 42.125)];
    let mut raw_cf64_p3 = Vec::new();
    let dcomps = [dpairs[0].0, dpairs[0].1, dpairs[1].0, dpairs[1].1];
    let mut dplanes = vec![Vec::new(); 8];
    for &c in &dcomps {
        let be = c.to_be_bytes();
        for p in 0..8 {
            dplanes[p].push(be[p]);
        }
    }
    let mut drow = Vec::new();
    for p in &dplanes {
        drow.extend_from_slice(p);
    }
    for i in (2..drow.len()).rev() {
        drow[i] = drow[i].wrapping_sub(drow[i - 2]);
    }
    raw_cf64_p3.extend_from_slice(&drow);
    let dbands = reconstruct_complex_float(
        &[],
        Some(&mut raw_cf64_p3),
        2,
        1,
        1,
        true,
        ByteOrder::Little,
        cogzilla_tiff::Predictor::FloatingPoint,
        None,
    )
    .unwrap();
    for (i, &(want_re, want_im)) in dpairs.iter().enumerate() {
        let (re, im) = dbands[0].data.get_complex_f64(i);
        assert!((re - want_re).abs() < 1e-12 && (im - want_im).abs() < 1e-12);
    }
}

#[test]
fn encode_predictor2_le_roundtrips_bit_exact_across_widths_and_bands() {
    for &(w, h) in &[(1u32, 1u32), (3, 2), (7, 5), (15, 3), (16, 4), (17, 3), (33, 2)] {
        let pixels = (w * h) as usize;
        for bands in [1usize, 2, 3, 4, 5] {
            // u8
            let raw_u8: Vec<u8> = (0..pixels * bands)
                .map(|i| ((i.wrapping_mul(73) ^ (i >> 2)) & 0xFF) as u8)
                .collect();
            let mut enc_u8 = raw_u8.clone();
            encode_predictor2_le(&mut enc_u8, w, h, bands, 1).unwrap();
            let dec_u8 = reconstruct_u8(&enc_u8, w, h, bands, true, None).unwrap();
            assert_eq!(dec_u8.len(), bands);
            for b in 0..bands {
                for p in 0..pixels {
                    let expected = raw_u8[p * bands + b] as f32;
                    assert_eq!(dec_u8[b].data.get_f32(p), expected, "u8 w={w} bands={bands}");
                }
            }

            // u16
            let raw_u16: Vec<u16> = (0..pixels * bands)
                .map(|i| (i.wrapping_mul(997) ^ (i << 5)) as u16)
                .collect();
            let mut enc_u16: Vec<u8> = raw_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
            encode_predictor2_le(&mut enc_u16, w, h, bands, 2).unwrap();
            let dec_u16 = reconstruct_u16(&enc_u16, w, h, bands, ByteOrder::Little, true, None).unwrap();
            for b in 0..bands {
                let BandData::U16 { ref data, .. } = dec_u16[b].data else {
                    panic!("expected U16");
                };
                for p in 0..pixels {
                    assert_eq!(data[p], raw_u16[p * bands + b], "u16 w={w} bands={bands}");
                }
            }

            // i16
            let raw_i16: Vec<i16> = (0..pixels * bands)
                .map(|i| (i.wrapping_mul(1231) as i16).wrapping_sub(15000))
                .collect();
            let mut enc_i16: Vec<u8> = raw_i16.iter().flat_map(|v| v.to_le_bytes()).collect();
            encode_predictor2_le(&mut enc_i16, w, h, bands, 2).unwrap();
            let dec_i16 = reconstruct_i16(&enc_i16, w, h, bands, ByteOrder::Little, true, None).unwrap();
            for b in 0..bands {
                for p in 0..pixels {
                    assert_eq!(
                        dec_i16[b].data.get_f32(p),
                        raw_i16[p * bands + b] as f32,
                        "i16 w={w} bands={bands}"
                    );
                }
            }

            // u32 & i32 via reconstruct_int32
            let raw_i32: Vec<i32> = (0..pixels * bands)
                .map(|i| (i as i32).wrapping_mul(100_003).wrapping_sub(50_000_000))
                .collect();
            let mut enc_i32: Vec<u8> = raw_i32.iter().flat_map(|v| v.to_le_bytes()).collect();
            encode_predictor2_le(&mut enc_i32, w, h, bands, 4).unwrap();
            let dec_i32 = reconstruct_int32(&enc_i32, w, h, bands, ByteOrder::Little, true, true, None).unwrap();
            for b in 0..bands {
                for p in 0..pixels {
                    assert_eq!(
                        dec_i32[b].data.get_f64(p),
                        raw_i32[p * bands + b] as f64,
                        "i32 w={w} bands={bands}"
                    );
                }
            }

            // u64 & i64 via reconstruct_int64 (including values within exact f64 range)
            let raw_i64: Vec<i64> = (0..pixels * bands)
                .map(|i| (i as i64).wrapping_mul(1_000_000_007).wrapping_sub(1_000_000_000_000))
                .collect();
            let mut enc_i64: Vec<u8> = raw_i64.iter().flat_map(|v| v.to_le_bytes()).collect();
            encode_predictor2_le(&mut enc_i64, w, h, bands, 8).unwrap();
            let dec_i64 = reconstruct_int64(&enc_i64, w, h, bands, ByteOrder::Little, true, true, None).unwrap();
            for b in 0..bands {
                for p in 0..pixels {
                    assert_eq!(
                        dec_i64[b].data.get_f64(p),
                        raw_i64[p * bands + b] as f64,
                        "i64 w={w} bands={bands}"
                    );
                }
            }
        }
    }
}

#[test]
fn encode_predictor3_roundtrips_bit_exact_across_widths_and_bands() {
    for &(w, h) in &[(1u32, 1u32), (3, 2), (7, 5), (15, 3), (16, 4), (17, 3), (33, 2)] {
        let pixels = (w * h) as usize;
        for bands in [1usize, 2, 3, 4, 5] {
            // f32
            let raw_f32: Vec<f32> = (0..pixels * bands)
                .map(|i| {
                    if i % 13 == 0 {
                        f32::NAN
                    } else if i % 17 == 1 {
                        f32::INFINITY
                    } else {
                        (i as f32) * 0.375 - 100.25
                    }
                })
                .collect();
            let mut enc_f32: Vec<u8> = raw_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
            encode_predictor3_f32(&mut enc_f32, w, h, bands).unwrap();
            let dec_f32 = reconstruct_predictor3(&mut enc_f32, w, h, bands, None).unwrap();
            assert_eq!(dec_f32.len(), bands);
            for b in 0..bands {
                for p in 0..pixels {
                    let exp = raw_f32[p * bands + b];
                    let got = dec_f32[b].data.get_f32(p);
                    if exp.is_nan() {
                        assert!(got.is_nan(), "f32 NaN mismatch w={w} bands={bands}");
                    } else {
                        assert_eq!(got.to_bits(), exp.to_bits(), "f32 bits w={w} bands={bands}");
                    }
                }
            }

            // f64
            let raw_f64: Vec<f64> = (0..pixels * bands)
                .map(|i| {
                    if i % 11 == 0 {
                        f64::NAN
                    } else {
                        (i as f64) * 1.125 - 5000.5
                    }
                })
                .collect();
            let mut enc_f64: Vec<u8> = raw_f64.iter().flat_map(|v| v.to_le_bytes()).collect();
            encode_predictor3_f64(&mut enc_f64, w, h, bands).unwrap();
            let dec_f64 = reconstruct_f64(
                &mut enc_f64,
                w,
                h,
                bands,
                ByteOrder::Little,
                cogzilla_tiff::Predictor::FloatingPoint,
                None,
            )
            .unwrap();
            for b in 0..bands {
                let BandData::F64(ref slice) = dec_f64[b].data else {
                    panic!("expected F64");
                };
                for p in 0..pixels {
                    let exp = raw_f64[p * bands + b];
                    let got = slice[p];
                    if exp.is_nan() {
                        assert!(got.is_nan(), "f64 NaN mismatch w={w} bands={bands}");
                    } else {
                        assert_eq!(got.to_bits(), exp.to_bits(), "f64 bits w={w} bands={bands}");
                    }
                }
            }

            // f16
            let raw_f16: Vec<u16> = (0..pixels * bands)
                .map(|i| match i % 5 {
                    0 => 0x3C00, // 1.0
                    1 => 0xC000, // -2.0
                    2 => 0x4500, // 5.0
                    3 => 0x0000, // 0.0
                    _ => 0x7E00, // NaN
                })
                .collect();
            let mut enc_f16: Vec<u8> = raw_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
            encode_predictor3_f16(&mut enc_f16, w, h, bands).unwrap();
            let dec_f16 = reconstruct_f16(
                &mut enc_f16,
                w,
                h,
                bands,
                ByteOrder::Little,
                cogzilla_tiff::Predictor::FloatingPoint,
                None,
            )
            .unwrap();
            for b in 0..bands {
                for p in 0..pixels {
                    let exp = f16_to_f32(raw_f16[p * bands + b]);
                    let got = dec_f16[b].data.get_f32(p);
                    if exp.is_nan() {
                        assert!(got.is_nan(), "f16 NaN mismatch w={w} bands={bands}");
                    } else {
                        assert_eq!(got, exp, "f16 mismatch w={w} bands={bands}");
                    }
                }
            }
        }
    }
}

#[test]
fn reconstruct_functions_reject_short_and_empty_slices_without_panicking() {
    let mut short = [0u8; 3];
    let mut empty: [u8; 0] = [];
    for buf_len in [0usize, 3] {
        let immut: &[u8] = if buf_len == 0 { &empty } else { &short };
        let mut mut_buf = immut.to_vec();

        assert!(matches!(
            reconstruct_predictor1(immut, 2, 2, 1, ByteOrder::Little, None),
            Err(CodecError::SizeMismatch { expected: 16, got }) if got == buf_len
        ));
        assert!(matches!(
            reconstruct_predictor2(immut, 2, 2, 1, ByteOrder::Little, None),
            Err(CodecError::SizeMismatch { expected: 16, got }) if got == buf_len
        ));
        assert!(matches!(
            reconstruct_predictor3(&mut mut_buf, 2, 2, 1, None),
            Err(CodecError::SizeMismatch { expected: 16, got }) if got == buf_len
        ));
        assert!(matches!(
            reconstruct_u8(immut, 2, 2, 1, false, None),
            Err(CodecError::SizeMismatch { expected: 4, got }) if got == buf_len
        ));
        assert!(matches!(
            reconstruct_u8(immut, 2, 2, 3, true, None),
            Err(CodecError::SizeMismatch { expected: 12, got }) if got == buf_len
        ));
        assert!(matches!(
            reconstruct_i8(immut, 2, 2, 1, false, None),
            Err(CodecError::SizeMismatch { expected: 4, got }) if got == buf_len
        ));
        assert!(matches!(
            reconstruct_u16(immut, 2, 2, 1, ByteOrder::Little, true, None),
            Err(CodecError::SizeMismatch { expected: 8, got }) if got == buf_len
        ));
        assert!(matches!(
            reconstruct_i16(immut, 2, 2, 1, ByteOrder::Little, false, None),
            Err(CodecError::SizeMismatch { expected: 8, got }) if got == buf_len
        ));
        assert!(matches!(
            reconstruct_int32(immut, 2, 2, 1, ByteOrder::Little, true, false, None),
            Err(CodecError::SizeMismatch { expected: 16, got }) if got == buf_len
        ));
        assert!(matches!(
            reconstruct_int64(immut, 2, 2, 1, ByteOrder::Little, false, true, None),
            Err(CodecError::SizeMismatch { expected: 32, got }) if got == buf_len
        ));
        assert!(matches!(
            reconstruct_subbyte(immut, 16, 2, 1, 1, None),
            Err(CodecError::SizeMismatch { expected: 4, got }) if got == buf_len
        ));
        assert!(matches!(
            reconstruct_subbyte(immut, 4, 2, 1, 4, None),
            Err(CodecError::SizeMismatch { expected: 4, got }) if got == buf_len
        ));
        assert!(matches!(
            reconstruct_uint12(immut, 3, 2, 1, None),
            Err(CodecError::SizeMismatch { expected: 10, got }) if got == buf_len
        ));
        assert!(matches!(
            reconstruct_f16_uncompressed(immut, 2, 2, 1, ByteOrder::Little, None),
            Err(CodecError::SizeMismatch { expected: 8, got }) if got == buf_len
        ));
        for pred in [
            cogzilla_tiff::Predictor::None,
            cogzilla_tiff::Predictor::HorizontalInt,
            cogzilla_tiff::Predictor::FloatingPoint,
        ] {
            assert!(matches!(
                reconstruct_f16(&mut mut_buf, 2, 2, 1, ByteOrder::Little, pred, None),
                Err(CodecError::SizeMismatch { expected: 8, got }) if got == buf_len
            ));
            assert!(matches!(
                reconstruct_f64(&mut mut_buf, 2, 2, 1, ByteOrder::Little, pred, None),
                Err(CodecError::SizeMismatch { expected: 32, got }) if got == buf_len
            ));
        }
        assert!(matches!(
            reconstruct_f64_uncompressed(immut, 2, 2, 1, ByteOrder::Little, None),
            Err(CodecError::SizeMismatch { expected: 32, got }) if got == buf_len
        ));
        assert!(matches!(
            reconstruct_complex_float(
                immut,
                None,
                2,
                2,
                1,
                false,
                ByteOrder::Little,
                cogzilla_tiff::Predictor::None,
                None,
            ),
            Err(CodecError::SizeMismatch { expected: 32, got }) if got == buf_len
        ));
        assert!(matches!(
            reconstruct_complex_float(
                &[],
                Some(&mut mut_buf),
                2,
                2,
                1,
                true,
                ByteOrder::Little,
                cogzilla_tiff::Predictor::FloatingPoint,
                None,
            ),
            Err(CodecError::SizeMismatch { expected: 64, got }) if got == buf_len
        ));
        assert!(matches!(
            reconstruct_complex_int(immut, 2, 2, 1, false, ByteOrder::Little, false, None),
            Err(CodecError::SizeMismatch { expected: 16, got }) if got == buf_len
        ));
        assert!(matches!(
            reconstruct_complex_int(immut, 2, 2, 1, true, ByteOrder::Little, true, None),
            Err(CodecError::SizeMismatch { expected: 32, got }) if got == buf_len
        ));
    }

    // Unsupported bit depth for reconstruct_subbyte
    assert!(matches!(
        reconstruct_subbyte(&short, 2, 2, 1, 2, None),
        Err(CodecError::Unsupported(_))
    ));

    // Missing mutable buffer for reconstruct_complex_float with Predictor::FloatingPoint
    assert!(matches!(
        reconstruct_complex_float(
            &short,
            None,
            1,
            1,
            1,
            false,
            ByteOrder::Little,
            cogzilla_tiff::Predictor::FloatingPoint,
            None,
        ),
        Err(CodecError::Unsupported(_))
    ));

    // Ensure reconstruct_f16 with Predictor::None succeeds on a valid buffer (no unreachable!)
    let mut f16_one = 0x3C00u16.to_le_bytes().to_vec();
    let bands = reconstruct_f16(
        &mut f16_one,
        1,
        1,
        1,
        ByteOrder::Little,
        cogzilla_tiff::Predictor::None,
        None,
    )
    .unwrap();
    assert_eq!(bands[0].data.get_f32(0), 1.0);
    let _ = &mut short;
    let _ = &mut empty;
}

#[test]
fn reconstruct_functions_reject_overflowing_dimensions_without_panicking() {
    let mut buf = [0u8; 16];
    let big_w = u32::MAX;
    let big_h = u32::MAX;
    let big_b = usize::MAX;

    assert!(matches!(
        reconstruct_predictor1(&buf, big_w, big_h, big_b, ByteOrder::Little, None),
        Err(CodecError::SizeMismatch { .. })
    ));
    assert!(matches!(
        reconstruct_predictor2(&buf, big_w, big_h, big_b, ByteOrder::Little, None),
        Err(CodecError::SizeMismatch { .. })
    ));
    assert!(matches!(
        reconstruct_predictor3(&mut buf, big_w, big_h, big_b, None),
        Err(CodecError::SizeMismatch { .. })
    ));
    assert!(matches!(
        reconstruct_u8(&buf, big_w, big_h, big_b, false, None),
        Err(CodecError::SizeMismatch { .. })
    ));
    assert!(matches!(
        reconstruct_i8(&buf, big_w, big_h, big_b, false, None),
        Err(CodecError::SizeMismatch { .. })
    ));
    assert!(matches!(
        reconstruct_u16(&buf, big_w, big_h, big_b, ByteOrder::Little, false, None),
        Err(CodecError::SizeMismatch { .. })
    ));
    assert!(matches!(
        reconstruct_i16(&buf, big_w, big_h, big_b, ByteOrder::Little, false, None),
        Err(CodecError::SizeMismatch { .. })
    ));
    assert!(matches!(
        reconstruct_int32(&buf, big_w, big_h, big_b, ByteOrder::Little, false, false, None),
        Err(CodecError::SizeMismatch { .. })
    ));
    assert!(matches!(
        reconstruct_int64(&buf, big_w, big_h, big_b, ByteOrder::Little, false, false, None),
        Err(CodecError::SizeMismatch { .. })
    ));
    assert!(matches!(
        reconstruct_subbyte(&buf, big_w, big_h, big_b, 1, None),
        Err(CodecError::SizeMismatch { .. })
    ));
    assert!(matches!(
        reconstruct_uint12(&buf, big_w, big_h, big_b, None),
        Err(CodecError::SizeMismatch { .. })
    ));
    assert!(matches!(
        reconstruct_f16_uncompressed(&buf, big_w, big_h, big_b, ByteOrder::Little, None),
        Err(CodecError::SizeMismatch { .. })
    ));
    assert!(matches!(
        reconstruct_f16(
            &mut buf,
            big_w,
            big_h,
            big_b,
            ByteOrder::Little,
            cogzilla_tiff::Predictor::FloatingPoint,
            None,
        ),
        Err(CodecError::SizeMismatch { .. })
    ));
    assert!(matches!(
        reconstruct_f64_uncompressed(&buf, big_w, big_h, big_b, ByteOrder::Little, None),
        Err(CodecError::SizeMismatch { .. })
    ));
    assert!(matches!(
        reconstruct_f64(
            &mut buf,
            big_w,
            big_h,
            big_b,
            ByteOrder::Little,
            cogzilla_tiff::Predictor::HorizontalInt,
            None,
        ),
        Err(CodecError::SizeMismatch { .. })
    ));
    assert!(matches!(
        reconstruct_complex_float(
            &buf,
            None,
            big_w,
            big_h,
            big_b,
            true,
            ByteOrder::Little,
            cogzilla_tiff::Predictor::None,
            None,
        ),
        Err(CodecError::SizeMismatch { .. })
    ));
    assert!(matches!(
        reconstruct_complex_int(&buf, big_w, big_h, big_b, true, ByteOrder::Little, false, None),
        Err(CodecError::SizeMismatch { .. })
    ));
}

#[test]
fn encode_predictor_functions_reject_malformed_inputs_without_panicking() {
    let mut short = [0u8; 3];
    assert!(matches!(
        encode_predictor2_le(&mut short, 4, 4, 1, 3),
        Err(CodecError::Unsupported(_))
    ));
    assert!(matches!(
        encode_predictor2_le(&mut short, 4, 4, 0, 1),
        Err(CodecError::Unsupported(_))
    ));
    assert!(matches!(
        encode_predictor2_le(&mut short, 4, 4, 1, 1),
        Err(CodecError::SizeMismatch { expected: 16, got: 3 })
    ));
    assert!(matches!(
        encode_predictor2_le(&mut short, u32::MAX, u32::MAX, usize::MAX / 2, 8),
        Err(CodecError::SizeMismatch { .. })
    ));

    assert!(matches!(
        encode_predictor3_f32(&mut short, 4, 4, 0),
        Err(CodecError::Unsupported(_))
    ));
    assert!(matches!(
        encode_predictor3_f32(&mut short, 4, 4, 1),
        Err(CodecError::SizeMismatch { expected: 64, got: 3 })
    ));
    assert!(matches!(
        encode_predictor3_f64(&mut short, 4, 4, 1),
        Err(CodecError::SizeMismatch { expected: 128, got: 3 })
    ));
    assert!(matches!(
        encode_predictor3_f16(&mut short, 4, 4, 1),
        Err(CodecError::SizeMismatch { expected: 32, got: 3 })
    ));
    assert!(matches!(
        encode_predictor3_f32(&mut short, u32::MAX, u32::MAX, usize::MAX / 2),
        Err(CodecError::SizeMismatch { .. })
    ));
}
