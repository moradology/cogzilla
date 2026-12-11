use crate::ByteOrder;

use super::*;

fn prefix_sum_scalar(row: &mut [u8], stride: usize) {
    for i in stride..row.len() {
        row[i] = row[i].wrapping_add(row[i - stride]);
    }
}

use crate::CodecError;
use crate::slab::BandData;

#[test]
fn u8_rgb3_pred1_and_pred2_match_scalar_across_widths_and_nodata() {
    for &(w, h) in &[
        (1u32, 1u32),
        (7, 3),
        (15, 2),
        (16, 4),
        (17, 5),
        (63, 7),
        (256, 4),
    ] {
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
                        if av[b] {
                            mx[b] as f32
                        } else {
                            f32::NEG_INFINITY
                        },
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
        // SAFETY: NEON is mandatory on `aarch64`; `prefix_sum_stride3_simd` bounds all accesses to `b.len()`.
        deltiff_prefix_sum_row(&mut b, 3);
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
        // SAFETY: AVX2 availability verified above; `prefix_sum_stride3_simd` bounds all accesses to `b.len()`.
        deltiff_prefix_sum_row(&mut b, 3);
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
    let bands =
        reconstruct_f16_uncompressed(&raw_le, 2, 2, 1, ByteOrder::Little, Some(-4.0)).unwrap();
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
        crate::Predictor::FloatingPoint,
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
        crate::Predictor::HorizontalInt,
        Some(-4.0),
    )
    .unwrap();
    assert_eq!(bands_p2[0].data.get_f32(0), 1.0);
    assert_eq!(bands_p2[0].data.get_f32(1), 3.0);
    assert_eq!(bands_p2[0].data.get_f32(2), -2.0);
    assert!(bands_p2[0].data.get_f32(3).is_nan());
}

#[test]
fn complex_predictor2_matches_libtiff_4_7_2_strips() {
    // Inflated TIFFWriteEncodedStrip output for CInt16 [(1,7),(0,7)] and
    // CFloat32 [(2,1),(1,1)], written with TIFFOpen modes "wl" and "wb".
    for (byte_order, ints, floats) in [
        (
            ByteOrder::Little,
            [1, 0, 7, 0, 255, 255, 255, 255],
            [
                0, 0, 0, 64, 0, 0, 128, 63, 0, 0, 128, 255, 255, 255, 255, 255,
            ],
        ),
        (
            ByteOrder::Big,
            [0, 7, 0, 1, 255, 255, 255, 255],
            [
                63, 128, 0, 0, 64, 0, 0, 0, 255, 255, 255, 255, 255, 128, 0, 0,
            ],
        ),
    ] {
        let tile = ReconstructTileSpec {
            tile_w: 2,
            tile_h: 1,
            bands_in_tile: 1,
            byte_order,
        };
        let i = reconstruct_complex_int(&ints, tile, false, true, None).unwrap();
        let f = reconstruct_complex_float(
            &floats,
            None,
            tile,
            false,
            crate::Predictor::HorizontalInt,
            None,
        )
        .unwrap();
        assert_eq!(i[0].data.get_complex_f32(0), (1.0, 7.0));
        assert_eq!(i[0].data.get_complex_f32(1), (0.0, 7.0));
        assert_eq!(f[0].data.get_complex_f32(0), (2.0, 1.0));
        assert_eq!(f[0].data.get_complex_f32(1), (1.0, 1.0));
    }
}

#[test]
fn predictor1_signaling_nan_preserves_extrema_and_zero_stats_are_canonical() {
    for byte_order in [ByteOrder::Little, ByteOrder::Big] {
        let decode = |row: [f32; 16]| {
            let raw: Vec<_> = row
                .into_iter()
                .flat_map(|v| match byte_order {
                    ByteOrder::Little => v.to_le_bytes(),
                    ByteOrder::Big => v.to_be_bytes(),
                })
                .collect();
            reconstruct_predictor1(&raw, 16, 1, 1, byte_order, None)
                .unwrap()
                .remove(0)
        };
        let mut row = [1.0; 16];
        row[4] = f32::from_bits(0x7f80_0001);
        for extreme in [-9.0f32, 9.0] {
            row[0] = extreme;
            let band = decode(row);
            assert_eq!(
                (band.stats.min, band.stats.max),
                (extreme.min(1.0), extreme.max(1.0))
            );
            assert_eq!(band.data.get_f32(4).to_bits(), f32::NAN.to_bits());
        }
        let mut zeros = [0.0; 16];
        zeros[1] = -0.0;
        let band = decode(zeros);
        assert_eq!((band.stats.min.to_bits(), band.stats.max.to_bits()), (0, 0));
        assert_eq!(band.data.get_f32(1).to_bits(), (-0.0f32).to_bits());
    }
}

#[test]
fn float_predictors_canonicalize_nan_in_simd_lanes_and_tail() {
    for width in [17, 33] {
        let mut row = vec![1.0f32; width];
        row[0] = f32::from_bits(0x7fc1_2345);
        row[width - 1] = row[0];
        let raw: Vec<_> = row.into_iter().flat_map(f32::to_le_bytes).collect();
        let w = width as u32;
        let le = ByteOrder::Little;
        let mut p2 = raw.clone();
        let mut p3 = raw.clone();
        encode_predictor2_le(&mut p2, w, 1, 1, 4).unwrap();
        encode_predictor3_f32(&mut p3, w, 1, 1).unwrap();
        for bands in [
            reconstruct_predictor1(&raw, w, 1, 1, le, None),
            reconstruct_predictor2(&p2, w, 1, 1, le, None),
            reconstruct_predictor3(&mut p3, w, 1, 1, None),
        ] {
            let band = &bands.unwrap()[0];
            for i in [0, width - 1] {
                assert_eq!(band.data.get_f32(i).to_bits(), f32::NAN.to_bits());
            }
        }
    }
}

#[test]
fn complex_float_predictor3_decodes_with_component_stride() {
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
        ReconstructTileSpec {
            tile_w: 2,
            tile_h: 2,
            bands_in_tile: 1,
            byte_order: ByteOrder::Little,
        },
        false,
        crate::Predictor::FloatingPoint,
        None,
    )
    .unwrap();
    assert_eq!(bands.len(), 1);
    for (i, &(want_re, want_im)) in pairs.iter().enumerate() {
        let (re, im) = bands[0].data.get_complex_f32(i);
        assert!((re - want_re).abs() < 1e-6 && (im - want_im).abs() < 1e-6);
    }

    // 2. CFloat64 Predictor 3 (8 byte-planes at component stride 2)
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
        ReconstructTileSpec {
            tile_w: 2,
            tile_h: 1,
            bands_in_tile: 1,
            byte_order: ByteOrder::Little,
        },
        true,
        crate::Predictor::FloatingPoint,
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
    for &(w, h) in &[
        (1u32, 1u32),
        (3, 2),
        (7, 5),
        (15, 3),
        (16, 4),
        (17, 3),
        (33, 2),
    ] {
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
                    assert_eq!(
                        dec_u8[b].data.get_f32(p),
                        expected,
                        "u8 w={w} bands={bands}"
                    );
                }
            }

            // u16
            let raw_u16: Vec<u16> = (0..pixels * bands)
                .map(|i| (i.wrapping_mul(997) ^ (i << 5)) as u16)
                .collect();
            let mut enc_u16: Vec<u8> = raw_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
            encode_predictor2_le(&mut enc_u16, w, h, bands, 2).unwrap();
            let dec_u16 =
                reconstruct_u16(&enc_u16, w, h, bands, ByteOrder::Little, true, None).unwrap();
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
            let dec_i16 =
                reconstruct_i16(&enc_i16, w, h, bands, ByteOrder::Little, true, None).unwrap();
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
            let dec_i32 = reconstruct_int32(
                &enc_i32,
                ReconstructTileSpec {
                    tile_w: w,
                    tile_h: h,
                    bands_in_tile: bands,
                    byte_order: ByteOrder::Little,
                },
                true,
                true,
                None,
            )
            .unwrap();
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
                .map(|i| {
                    (i as i64)
                        .wrapping_mul(1_000_000_007)
                        .wrapping_sub(1_000_000_000_000)
                })
                .collect();
            let mut enc_i64: Vec<u8> = raw_i64.iter().flat_map(|v| v.to_le_bytes()).collect();
            encode_predictor2_le(&mut enc_i64, w, h, bands, 8).unwrap();
            let dec_i64 = reconstruct_int64(
                &enc_i64,
                ReconstructTileSpec {
                    tile_w: w,
                    tile_h: h,
                    bands_in_tile: bands,
                    byte_order: ByteOrder::Little,
                },
                true,
                true,
                None,
            )
            .unwrap();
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
    for &(w, h) in &[
        (1u32, 1u32),
        (3, 2),
        (7, 5),
        (15, 3),
        (16, 4),
        (17, 3),
        (33, 2),
    ] {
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
                crate::Predictor::FloatingPoint,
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
                crate::Predictor::FloatingPoint,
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
            reconstruct_int32(immut, ReconstructTileSpec { tile_w: 2, tile_h: 2, bands_in_tile: 1, byte_order: ByteOrder::Little }, true, false, None),
            Err(CodecError::SizeMismatch { expected: 16, got }) if got == buf_len
        ));
        assert!(matches!(
            reconstruct_int64(immut, ReconstructTileSpec { tile_w: 2, tile_h: 2, bands_in_tile: 1, byte_order: ByteOrder::Little }, false, true, None),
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
            crate::Predictor::None,
            crate::Predictor::HorizontalInt,
            crate::Predictor::FloatingPoint,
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
            reconstruct_complex_float(immut, None, ReconstructTileSpec { tile_w: 2, tile_h: 2, bands_in_tile: 1, byte_order: ByteOrder::Little }, false, crate::Predictor::None, None),
            Err(CodecError::SizeMismatch { expected: 32, got }) if got == buf_len
        ));
        assert!(matches!(
            reconstruct_complex_float(&[], Some(&mut mut_buf), ReconstructTileSpec { tile_w: 2, tile_h: 2, bands_in_tile: 1, byte_order: ByteOrder::Little }, true, crate::Predictor::FloatingPoint, None),
            Err(CodecError::SizeMismatch { expected: 64, got }) if got == buf_len
        ));
        assert!(matches!(
            reconstruct_complex_int(immut, ReconstructTileSpec { tile_w: 2, tile_h: 2, bands_in_tile: 1, byte_order: ByteOrder::Little }, false, false, None),
            Err(CodecError::SizeMismatch { expected: 16, got }) if got == buf_len
        ));
        assert!(matches!(
            reconstruct_complex_int(immut, ReconstructTileSpec { tile_w: 2, tile_h: 2, bands_in_tile: 1, byte_order: ByteOrder::Little }, true, true, None),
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
            ReconstructTileSpec {
                tile_w: 1,
                tile_h: 1,
                bands_in_tile: 1,
                byte_order: ByteOrder::Little
            },
            false,
            crate::Predictor::FloatingPoint,
            None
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
        crate::Predictor::None,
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
        reconstruct_int32(
            &buf,
            ReconstructTileSpec {
                tile_w: big_w,
                tile_h: big_h,
                bands_in_tile: big_b,
                byte_order: ByteOrder::Little
            },
            false,
            false,
            None
        ),
        Err(CodecError::SizeMismatch { .. })
    ));
    assert!(matches!(
        reconstruct_int64(
            &buf,
            ReconstructTileSpec {
                tile_w: big_w,
                tile_h: big_h,
                bands_in_tile: big_b,
                byte_order: ByteOrder::Little
            },
            false,
            false,
            None
        ),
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
            crate::Predictor::FloatingPoint,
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
            crate::Predictor::HorizontalInt,
            None,
        ),
        Err(CodecError::SizeMismatch { .. })
    ));
    assert!(matches!(
        reconstruct_complex_float(
            &buf,
            None,
            ReconstructTileSpec {
                tile_w: big_w,
                tile_h: big_h,
                bands_in_tile: big_b,
                byte_order: ByteOrder::Little
            },
            true,
            crate::Predictor::None,
            None
        ),
        Err(CodecError::SizeMismatch { .. })
    ));
    assert!(matches!(
        reconstruct_complex_int(
            &buf,
            ReconstructTileSpec {
                tile_w: big_w,
                tile_h: big_h,
                bands_in_tile: big_b,
                byte_order: ByteOrder::Little
            },
            true,
            false,
            None
        ),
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
        Err(CodecError::SizeMismatch {
            expected: 16,
            got: 3
        })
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
        Err(CodecError::SizeMismatch {
            expected: 64,
            got: 3
        })
    ));
    assert!(matches!(
        encode_predictor3_f64(&mut short, 4, 4, 1),
        Err(CodecError::SizeMismatch {
            expected: 128,
            got: 3
        })
    ));
    assert!(matches!(
        encode_predictor3_f16(&mut short, 4, 4, 1),
        Err(CodecError::SizeMismatch {
            expected: 32,
            got: 3
        })
    ));
    assert!(matches!(
        encode_predictor3_f32(&mut short, u32::MAX, u32::MAX, usize::MAX / 2),
        Err(CodecError::SizeMismatch { .. })
    ));
}

const ODD_WIDTHS: &[u32] = &[1, 3, 7, 15, 16, 17, 31, 32, 33, 65];
const BAND_COUNTS: &[usize] = &[1, 2, 3, 4];

fn assert_stats_eq(got: crate::slab::BlockStats, exp: crate::slab::BlockStats, ctx: &str) {
    assert_eq!(got.all_nodata, exp.all_nodata, "all_nodata mismatch: {ctx}");
    assert_eq!(got.no_nodata, exp.no_nodata, "no_nodata mismatch: {ctx}");
    assert_eq!(got.min.to_bits(), exp.min.to_bits(), "min mismatch: {ctx}");
    assert_eq!(got.max.to_bits(), exp.max.to_bits(), "max mismatch: {ctx}");
}

#[cfg(target_arch = "aarch64")]
#[test]
fn prefix_sum_stride1_neon_matches_scalar() {
    for len in [
        0usize, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 127, 128, 129, 513,
    ] {
        let input: Vec<u8> = (0..len)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 3) ^ 0x5A) & 0xFF) as u8)
            .collect();
        let mut a = input.clone();
        let mut b = input;
        prefix_sum_scalar(&mut a, 1);
        // SAFETY: NEON is mandatory on `aarch64`; `prefix_sum_stride1_simd` bounds all accesses to `b.len()`.
        deltiff_prefix_sum_row(&mut b, 1);
        assert_eq!(a, b, "prefix_sum_stride1_neon mismatch for len={len}");
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn prefix_sum_stride1_avx2_matches_scalar() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    for len in [
        0usize, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 127, 128, 129, 513,
    ] {
        let input: Vec<u8> = (0..len)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 3) ^ 0x5A) & 0xFF) as u8)
            .collect();
        let mut a = input.clone();
        let mut b = input;
        prefix_sum_scalar(&mut a, 1);
        // SAFETY: AVX2 availability verified above; `prefix_sum_stride1_simd` bounds all accesses to `b.len()`.
        deltiff_prefix_sum_row(&mut b, 1);
        assert_eq!(a, b, "prefix_sum_stride1_avx2 mismatch for len={len}");
    }
}

#[test]
fn reconstruct_predictor1_matches_scalar_across_odd_widths_and_bands() {
    let h = 3u32;
    for &w in ODD_WIDTHS {
        let pixels = (w * h) as usize;
        for &bands in BAND_COUNTS {
            let vals: Vec<f32> = (0..pixels * bands)
                .map(|i| match i % 19 {
                    0 => -9999.0,
                    5 => f32::NAN,
                    11 => -0.0,
                    17 => 1.5e-20,
                    _ => (i as f32) * 0.25 - 42.5,
                })
                .collect();

            for bo in [ByteOrder::Little, ByteOrder::Big] {
                let raw: Vec<u8> = vals
                    .iter()
                    .flat_map(|v| match bo {
                        ByteOrder::Little => v.to_le_bytes(),
                        ByteOrder::Big => v.to_be_bytes(),
                    })
                    .collect();

                for nodata in [None, Some(-9999.0f32)] {
                    let out = reconstruct_predictor1(&raw, w, h, bands, bo, nodata).unwrap();
                    assert_eq!(out.len(), bands);

                    for b in 0..bands {
                        let mut any_valid = false;
                        let mut any_nodata = false;
                        let mut mn = f32::INFINITY;
                        let mut mx = f32::NEG_INFINITY;
                        for p in 0..pixels {
                            let (exp_v, is_nd) = check_val(vals[p * bands + b], nodata);
                            let got_v = out[b].data.get_f32(p);
                            if is_nd {
                                any_nodata = true;
                                assert!(
                                    got_v.is_nan(),
                                    "pred1 NaN mismatch w={w} bands={bands} bo={bo:?} b={b} p={p}"
                                );
                            } else {
                                any_valid = true;
                                mn = mn.min(exp_v);
                                mx = mx.max(exp_v);
                                assert_eq!(
                                    got_v.to_bits(),
                                    exp_v.to_bits(),
                                    "pred1 bits mismatch w={w} bands={bands} bo={bo:?} b={b} p={p}"
                                );
                            }
                        }
                        let exp_stats = finalize_stats(any_valid, any_nodata, mn, mx);
                        assert_stats_eq(
                            out[b].stats,
                            exp_stats,
                            &format!("pred1 w={w} bands={bands} bo={bo:?} nd={nodata:?} b={b}"),
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn reconstruct_predictor2_types_match_scalar_across_odd_widths_and_bands() {
    let h = 3u32;
    for &w in ODD_WIDTHS {
        let pixels = (w * h) as usize;
        for &bands in BAND_COUNTS {
            // 1. u8 horizontal differencing
            let raw_u8: Vec<u8> = (0..pixels * bands)
                .map(|i| ((i.wrapping_mul(43) ^ (i >> 2) ^ 0x3C) & 0xFF) as u8)
                .collect();
            let mut exp_u8 = raw_u8.clone();
            for row in exp_u8.chunks_exact_mut((w as usize) * bands) {
                prefix_sum_scalar(row, bands);
            }
            for nodata in [None, Some(0.0f32)] {
                let got_u8 = reconstruct_u8(&raw_u8, w, h, bands, true, nodata).unwrap();
                assert_eq!(got_u8.len(), bands);
                for b in 0..bands {
                    let mut av = false;
                    let mut an = false;
                    let mut mn = f32::INFINITY;
                    let mut mx = f32::NEG_INFINITY;
                    for p in 0..pixels {
                        let v = exp_u8[p * bands + b];
                        let is_nd = nodata == Some(v as f32);
                        let got = got_u8[b].data.get_f32(p);
                        if is_nd {
                            an = true;
                            assert!(
                                got.is_nan(),
                                "u8 pred2 nodata w={w} bands={bands} b={b} p={p}"
                            );
                        } else {
                            av = true;
                            mn = mn.min(v as f32);
                            mx = mx.max(v as f32);
                            assert_eq!(got, v as f32, "u8 pred2 w={w} bands={bands} b={b} p={p}");
                        }
                    }
                    assert_stats_eq(
                        got_u8[b].stats,
                        finalize_stats(av, an, mn, mx),
                        &format!("u8 pred2 w={w} bands={bands} nd={nodata:?} b={b}"),
                    );
                }
            }

            // 2. u16 horizontal differencing (LE & BE)
            let raw_u16_vals: Vec<u16> = (0..pixels * bands)
                .map(|i| ((i.wrapping_mul(733) ^ (i << 3)) & 0xFFFF) as u16)
                .collect();
            let mut exp_u16 = raw_u16_vals.clone();
            for row in exp_u16.chunks_exact_mut((w as usize) * bands) {
                for i in bands..row.len() {
                    row[i] = row[i].wrapping_add(row[i - bands]);
                }
            }
            for bo in [ByteOrder::Little, ByteOrder::Big] {
                let raw_bytes: Vec<u8> = raw_u16_vals
                    .iter()
                    .flat_map(|v| match bo {
                        ByteOrder::Little => v.to_le_bytes(),
                        ByteOrder::Big => v.to_be_bytes(),
                    })
                    .collect();
                let got_u16 =
                    reconstruct_u16(&raw_bytes, w, h, bands, bo, true, Some(0.0)).unwrap();
                for b in 0..bands {
                    let BandData::U16 { ref data, .. } = got_u16[b].data else {
                        panic!("expected BandData::U16");
                    };
                    for p in 0..pixels {
                        assert_eq!(
                            data[p],
                            exp_u16[p * bands + b],
                            "u16 pred2 w={w} bands={bands} bo={bo:?} b={b} p={p}"
                        );
                    }
                }
            }

            // 3. i16 horizontal differencing (LE & BE)
            let raw_i16_vals: Vec<i16> = (0..pixels * bands)
                .map(|i| (i.wrapping_mul(521) as i16).wrapping_sub(8000))
                .collect();
            let mut exp_i16 = raw_i16_vals.clone();
            for row in exp_i16.chunks_exact_mut((w as usize) * bands) {
                for i in bands..row.len() {
                    row[i] = row[i].wrapping_add(row[i - bands]);
                }
            }
            for bo in [ByteOrder::Little, ByteOrder::Big] {
                let raw_bytes: Vec<u8> = raw_i16_vals
                    .iter()
                    .flat_map(|v| match bo {
                        ByteOrder::Little => v.to_le_bytes(),
                        ByteOrder::Big => v.to_be_bytes(),
                    })
                    .collect();
                let got_i16 = reconstruct_i16(&raw_bytes, w, h, bands, bo, true, None).unwrap();
                for b in 0..bands {
                    for p in 0..pixels {
                        assert_eq!(
                            got_i16[b].data.get_f32(p),
                            exp_i16[p * bands + b] as f32,
                            "i16 pred2 w={w} bands={bands} bo={bo:?} b={b} p={p}"
                        );
                    }
                }
            }

            // 4. int32 (i32 & u32) horizontal differencing (LE & BE)
            let raw_i32_vals: Vec<i32> = (0..pixels * bands)
                .map(|i| (i as i32).wrapping_mul(10_007).wrapping_sub(500_000))
                .collect();
            let mut exp_i32 = raw_i32_vals.clone();
            for row in exp_i32.chunks_exact_mut((w as usize) * bands) {
                for i in bands..row.len() {
                    row[i] = row[i].wrapping_add(row[i - bands]);
                }
            }
            for bo in [ByteOrder::Little, ByteOrder::Big] {
                let raw_bytes: Vec<u8> = raw_i32_vals
                    .iter()
                    .flat_map(|v| match bo {
                        ByteOrder::Little => v.to_le_bytes(),
                        ByteOrder::Big => v.to_be_bytes(),
                    })
                    .collect();
                let got_i32 = reconstruct_int32(
                    &raw_bytes,
                    ReconstructTileSpec {
                        tile_w: w,
                        tile_h: h,
                        bands_in_tile: bands,
                        byte_order: bo,
                    },
                    true,
                    true,
                    None,
                )
                .unwrap();
                for b in 0..bands {
                    for p in 0..pixels {
                        assert_eq!(
                            got_i32[b].data.get_f64(p),
                            exp_i32[p * bands + b] as f64,
                            "i32 pred2 w={w} bands={bands} bo={bo:?} b={b} p={p}"
                        );
                    }
                }
                let got_u32 = reconstruct_int32(
                    &raw_bytes,
                    ReconstructTileSpec {
                        tile_w: w,
                        tile_h: h,
                        bands_in_tile: bands,
                        byte_order: bo,
                    },
                    false,
                    true,
                    None,
                )
                .unwrap();
                for b in 0..bands {
                    for p in 0..pixels {
                        assert_eq!(
                            got_u32[b].data.get_f64(p),
                            (exp_i32[p * bands + b] as u32) as f64,
                            "u32 pred2 w={w} bands={bands} bo={bo:?} b={b} p={p}"
                        );
                    }
                }
            }

            // 5. f32 reconstruct_predictor2 (32-bit wrapping delta per sample, LE & BE)
            let target_f32: Vec<f32> = (0..pixels * bands)
                .map(|i| (i as f32) * 0.5 - 30.25)
                .collect();
            let mut delta_u32: Vec<u32> = target_f32.iter().map(|v| v.to_bits()).collect();
            for row in delta_u32.chunks_exact_mut((w as usize) * bands) {
                for i in (bands..row.len()).rev() {
                    row[i] = row[i].wrapping_sub(row[i - bands]);
                }
            }
            for bo in [ByteOrder::Little, ByteOrder::Big] {
                let raw_bytes: Vec<u8> = delta_u32
                    .iter()
                    .flat_map(|v| match bo {
                        ByteOrder::Little => v.to_le_bytes(),
                        ByteOrder::Big => v.to_be_bytes(),
                    })
                    .collect();
                let got_f32 = reconstruct_predictor2(&raw_bytes, w, h, bands, bo, None).unwrap();
                for b in 0..bands {
                    for p in 0..pixels {
                        assert_eq!(
                            got_f32[b].data.get_f32(p).to_bits(),
                            target_f32[p * bands + b].to_bits(),
                            "f32 pred2 w={w} bands={bands} bo={bo:?} b={b} p={p}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn reconstruct_predictor3_f32_and_f64_match_scalar_across_odd_widths_and_bands() {
    let h = 3u32;
    for &w in ODD_WIDTHS {
        let pixels = (w * h) as usize;
        for &bands in BAND_COUNTS {
            let row_samples = (w as usize) * bands;

            // --- f32 Predictor 3 ---
            let raw_f32_vals: Vec<f32> = (0..pixels * bands)
                .map(|i| match i % 23 {
                    0 => -9999.0,
                    7 => f32::NAN,
                    13 => -0.0,
                    _ => (i as f32) * 0.375 - 128.5,
                })
                .collect();
            let mut enc_f32: Vec<u8> = raw_f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            encode_predictor3_f32(&mut enc_f32, w, h, bands).unwrap();

            // Scalar Predictor 3 reference decode
            let mut scalar_rows = enc_f32.clone();
            let mut scalar_f32 = vec![vec![0.0f32; pixels]; bands];
            for y in 0..h as usize {
                let row = &mut scalar_rows[y * row_samples * 4..(y + 1) * row_samples * 4];
                prefix_sum_scalar(row, bands);
                for x in 0..w as usize {
                    for b in 0..bands {
                        let s = x * bands + b;
                        let bytes = [
                            row[s],
                            row[row_samples + s],
                            row[2 * row_samples + s],
                            row[3 * row_samples + s],
                        ];
                        scalar_f32[b][y * (w as usize) + x] = f32::from_be_bytes(bytes);
                    }
                }
            }

            for nodata in [None, Some(-9999.0f32)] {
                let mut buf = enc_f32.clone();
                let got = reconstruct_predictor3(&mut buf, w, h, bands, nodata).unwrap();
                assert_eq!(got.len(), bands);
                for b in 0..bands {
                    let mut av = false;
                    let mut an = false;
                    let mut mn = f32::INFINITY;
                    let mut mx = f32::NEG_INFINITY;
                    for p in 0..pixels {
                        let (exp_v, is_nd) = check_val(scalar_f32[b][p], nodata);
                        let got_v = got[b].data.get_f32(p);
                        if is_nd {
                            an = true;
                            assert!(
                                got_v.is_nan(),
                                "f32 pred3 NaN w={w} bands={bands} b={b} p={p}"
                            );
                        } else {
                            av = true;
                            mn = mn.min(exp_v);
                            mx = mx.max(exp_v);
                            assert_eq!(
                                got_v.to_bits(),
                                exp_v.to_bits(),
                                "f32 pred3 bits w={w} bands={bands} b={b} p={p}"
                            );
                        }
                    }
                    assert_stats_eq(
                        got[b].stats,
                        finalize_stats(av, an, mn, mx),
                        &format!("f32 pred3 w={w} bands={bands} nd={nodata:?} b={b}"),
                    );
                }
            }

            // --- f64 Predictor 3 ---
            let raw_f64_vals: Vec<f64> = (0..pixels * bands)
                .map(|i| match i % 23 {
                    0 => -9999.0,
                    7 => f64::NAN,
                    _ => (i as f64) * 1.125 - 4096.25,
                })
                .collect();
            let mut enc_f64: Vec<u8> = raw_f64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            encode_predictor3_f64(&mut enc_f64, w, h, bands).unwrap();

            let mut scalar_rows_64 = enc_f64.clone();
            let mut scalar_f64 = vec![vec![0.0f64; pixels]; bands];
            for y in 0..h as usize {
                let row = &mut scalar_rows_64[y * row_samples * 8..(y + 1) * row_samples * 8];
                prefix_sum_scalar(row, bands);
                for x in 0..w as usize {
                    for b in 0..bands {
                        let s = x * bands + b;
                        let mut bytes = [0u8; 8];
                        for (plane, byte) in bytes.iter_mut().enumerate() {
                            *byte = row[plane * row_samples + s];
                        }
                        scalar_f64[b][y * (w as usize) + x] = f64::from_be_bytes(bytes);
                    }
                }
            }

            for nodata in [None, Some(-9999.0f64)] {
                let mut buf = enc_f64.clone();
                let got = reconstruct_f64(
                    &mut buf,
                    w,
                    h,
                    bands,
                    ByteOrder::Little,
                    crate::Predictor::FloatingPoint,
                    nodata,
                )
                .unwrap();
                assert_eq!(got.len(), bands);
                for b in 0..bands {
                    let BandData::F64(ref slice) = got[b].data else {
                        panic!("expected BandData::F64");
                    };
                    for p in 0..pixels {
                        let (exp_v, is_nd) = check_val_f64(scalar_f64[b][p], nodata);
                        let got_v = slice[p];
                        if is_nd {
                            assert!(
                                got_v.is_nan(),
                                "f64 pred3 NaN w={w} bands={bands} b={b} p={p}"
                            );
                        } else {
                            assert_eq!(
                                got_v.to_bits(),
                                exp_v.to_bits(),
                                "f64 pred3 bits w={w} bands={bands} b={b} p={p}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn hostile_truncated_buffers_across_odd_widths_and_bands_return_err() {
    let h = 2u32;
    for &w in ODD_WIDTHS {
        let pixels = (w * h) as usize;
        for &bands in BAND_COUNTS {
            let expected_1 = pixels * bands;
            let expected_2 = pixels * bands * 2;
            let expected_4 = pixels * bands * 4;
            let expected_8 = pixels * bands * 8;

            for &(exp, trunc) in &[(expected_1, expected_1 - 1), (expected_1, expected_1 / 2)] {
                let buf = vec![0u8; trunc];
                assert!(matches!(
                    reconstruct_u8(&buf, w, h, bands, false, None),
                    Err(CodecError::SizeMismatch { expected, got }) if expected == exp && got == trunc
                ));
                assert!(matches!(
                    reconstruct_u8(&buf, w, h, bands, true, None),
                    Err(CodecError::SizeMismatch { expected, got }) if expected == exp && got == trunc
                ));
            }

            for &(exp, trunc) in &[(expected_2, expected_2 - 1), (expected_2, expected_2 / 2)] {
                let buf = vec![0u8; trunc];
                assert!(matches!(
                    reconstruct_u16(&buf, w, h, bands, ByteOrder::Little, true, None),
                    Err(CodecError::SizeMismatch { expected, got }) if expected == exp && got == trunc
                ));
                assert!(matches!(
                    reconstruct_i16(&buf, w, h, bands, ByteOrder::Big, true, None),
                    Err(CodecError::SizeMismatch { expected, got }) if expected == exp && got == trunc
                ));
            }

            for &(exp, trunc) in &[(expected_4, expected_4 - 1), (expected_4, expected_4 / 2)] {
                let mut buf = vec![0u8; trunc];
                assert!(matches!(
                    reconstruct_predictor1(&buf, w, h, bands, ByteOrder::Little, None),
                    Err(CodecError::SizeMismatch { expected, got }) if expected == exp && got == trunc
                ));
                assert!(matches!(
                    reconstruct_predictor2(&buf, w, h, bands, ByteOrder::Little, None),
                    Err(CodecError::SizeMismatch { expected, got }) if expected == exp && got == trunc
                ));
                assert!(matches!(
                    reconstruct_predictor3(&mut buf, w, h, bands, None),
                    Err(CodecError::SizeMismatch { expected, got }) if expected == exp && got == trunc
                ));
                assert!(matches!(
                    reconstruct_int32(&buf, ReconstructTileSpec { tile_w: w, tile_h: h, bands_in_tile: bands, byte_order: ByteOrder::Little }, true, true, None),
                    Err(CodecError::SizeMismatch { expected, got }) if expected == exp && got == trunc
                ));
            }

            for &(exp, trunc) in &[(expected_8, expected_8 - 1), (expected_8, expected_8 / 2)] {
                let mut buf = vec![0u8; trunc];
                assert!(matches!(
                    reconstruct_f64(
                        &mut buf,
                        w,
                        h,
                        bands,
                        ByteOrder::Little,
                        crate::Predictor::FloatingPoint,
                        None,
                    ),
                    Err(CodecError::SizeMismatch { expected, got }) if expected == exp && got == trunc
                ));
            }
        }
    }
}

#[test]
fn u16_and_u8_slabs_store_compact_bytes_with_exact_nodata() {
    // 16x2 u16 tile with Predictor 2 (horizontal diff): row 0 = [0, 10, 20, ...], nodata = 0
    let w = 16u32;
    let h = 2u32;
    let mut raw_u16 = Vec::new();
    for y in 0..h {
        let mut prev = 0u16;
        for x in 0..w {
            let val = if x == 0 && y == 0 {
                0u16
            } else {
                (y * 100 + x * 10) as u16
            };
            let diff = val.wrapping_sub(prev);
            raw_u16.extend_from_slice(&diff.to_le_bytes());
            prev = val;
        }
    }
    let bands = reconstruct_u16(&raw_u16, w, h, 1, ByteOrder::Little, true, Some(0.0)).unwrap();
    assert_eq!(bands.len(), 1);
    assert!(matches!(bands[0].data, BandData::U16 { .. }));
    assert_eq!(bands[0].data.byte_len(), (w * h * 2) as usize); // 2 B/px (2x less than f32)
    assert!(bands[0].data.get_f32(0).is_nan());
    assert_eq!(bands[0].data.get_f32(1), 10.0);
    assert_eq!(bands[0].data.get_f32(16), 100.0);
    assert!(!bands[0].stats.no_nodata);
    assert_eq!(bands[0].stats.min, 10.0);
    assert_eq!(bands[0].stats.max, 250.0);

    // 16x2 u8 tile with nodata = 255
    let mut raw_u8 = vec![42u8; (w * h) as usize];
    raw_u8[0] = 255;
    let bands8 = reconstruct_u8(&raw_u8, w, h, 1, false, Some(255.0)).unwrap();
    assert!(matches!(bands8[0].data, BandData::U8 { .. }));
    assert_eq!(bands8[0].data.byte_len(), (w * h) as usize); // 1 B/px (4x less than f32)
    assert!(bands8[0].data.get_f32(0).is_nan());
    assert_eq!(bands8[0].data.get_f32(1), 42.0);
    assert_eq!(bands8[0].stats.min, 42.0);
    assert_eq!(bands8[0].stats.max, 42.0);
}

#[test]
fn chunky_3band_u8_uses_shared_interleaved_rgb_slab() {
    let raw: Vec<u8> = (0..24u8).collect();
    let bands = reconstruct_u8(&raw, 4, 2, 3, false, None).unwrap();
    assert_eq!(bands.len(), 3);
    let ptrs: Vec<*const u8> = bands
        .iter()
        .enumerate()
        .map(|(ch, b)| match &b.data {
            BandData::RgbU8Channel { rgb, channel, .. } => {
                assert_eq!(*channel as usize, ch);
                assert_eq!(b.data.byte_len(), 8);
                rgb.as_ptr()
            }
            _ => panic!("expected BandData::RgbU8Channel"),
        })
        .collect();
    assert_eq!(ptrs[0], ptrs[1]);
    assert_eq!(ptrs[1], ptrs[2]);
    assert_eq!(bands[0].data.get_f32(3), 9.0);
    assert_eq!(bands[1].data.get_f32(3), 10.0);
    assert_eq!(bands[2].data.get_f32(3), 11.0);

    let p2 = vec![
        10, 20, 30, 1, 2, 3, 1, 2, 3, 1, 2, 3, 5, 6, 7, 5, 6, 7, 5, 6, 7, 5, 6, 7,
    ];
    let b_p2 = reconstruct_u8(&p2, 4, 2, 3, true, None).unwrap();
    assert_eq!(b_p2[0].data.get_f32(3), 13.0);
    assert_eq!(b_p2[1].data.get_f32(3), 26.0);
    assert_eq!(b_p2[2].data.get_f32(3), 39.0);
    assert_eq!(b_p2[0].data.get_f32(5), 10.0);
}

#[test]
fn reconstruct_int64_exact_preserves_values_beyond_2_pow_53_and_exact_nodata() {
    let u64_vals: [u64; 6] = [
        9_007_199_254_740_992,
        9_007_199_254_740_993,
        9_007_199_254_740_995,
        u64::MAX - 1,
        u64::MAX,
        0,
    ];
    let i64_vals: [i64; 6] = [
        -9_007_199_254_740_992,
        -9_007_199_254_740_993,
        -9_007_199_254_740_995,
        i64::MIN + 1,
        9_007_199_254_740_993,
        i64::MAX - 1,
    ];

    for horiz in [false, true] {
        // Unsigned 64-bit, Predictor 1 and Predictor 2, with exact nodata = 9007199254740993.
        let mut raw_u64: Vec<u8> = u64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        if horiz {
            encode_predictor2_le(&mut raw_u64, 3, 2, 1, 8).unwrap();
        }
        let bands = reconstruct_int64_exact(
            &raw_u64,
            ReconstructTileSpec {
                tile_w: 3,
                tile_h: 2,
                bands_in_tile: 1,
                byte_order: ByteOrder::Little,
            },
            false,
            horiz,
            None,
            Some(9_007_199_254_740_993),
        )
        .unwrap();
        assert_eq!(bands.len(), 1);
        assert!(matches!(bands[0].data, BandData::U64 { .. }));
        // 9007199254740992 shares f64 representation with 9007199254740993 but must NOT be masked!
        assert_eq!(bands[0].data.get_u64(0), Some(9_007_199_254_740_992));
        assert_eq!(bands[0].data.get_u64(1), None);
        assert_eq!(bands[0].data.get_u64(2), Some(9_007_199_254_740_995));
        assert_eq!(bands[0].data.get_u64(3), Some(u64::MAX - 1));
        assert_eq!(bands[0].data.get_u64(4), Some(u64::MAX));
        assert_eq!(bands[0].data.get_u64(5), Some(0));

        // Signed 64-bit, Predictor 1 and Predictor 2, with exact nodata = -9007199254740993.
        let mut raw_i64: Vec<u8> = i64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        if horiz {
            encode_predictor2_le(&mut raw_i64, 3, 2, 1, 8).unwrap();
        }
        let bands = reconstruct_int64_exact(
            &raw_i64,
            ReconstructTileSpec {
                tile_w: 3,
                tile_h: 2,
                bands_in_tile: 1,
                byte_order: ByteOrder::Little,
            },
            true,
            horiz,
            Some(-9_007_199_254_740_993),
            None,
        )
        .unwrap();
        assert_eq!(bands.len(), 1);
        assert!(matches!(bands[0].data, BandData::I64 { .. }));
        assert_eq!(bands[0].data.get_i64(0), Some(-9_007_199_254_740_992));
        assert_eq!(bands[0].data.get_i64(1), None);
        assert_eq!(bands[0].data.get_i64(2), Some(-9_007_199_254_740_995));
        assert_eq!(bands[0].data.get_i64(3), Some(i64::MIN + 1));
        assert_eq!(bands[0].data.get_i64(4), Some(9_007_199_254_740_993));
        assert_eq!(bands[0].data.get_i64(5), Some(i64::MAX - 1));
    }
}

#[test]
fn predictor2_roundtrips_u8_u16_i16_u32_i32_odd_widths_single_pixel_and_big_endian() {
    for &(w, h) in &[(1u32, 1u32), (1, 5), (5, 1), (3, 3), (17, 3)] {
        let pixels = (w * h) as usize;
        for bands in [1usize, 3] {
            // u8 single-pixel and odd-width horizontal differencing
            let raw_u8: Vec<u8> = (0..pixels * bands)
                .map(|i| ((i.wrapping_mul(53) ^ (i >> 1)) & 0xFF) as u8)
                .collect();
            let mut enc_u8 = raw_u8.clone();
            encode_predictor2_le(&mut enc_u8, w, h, bands, 1).unwrap();
            let dec_u8 = reconstruct_u8(&enc_u8, w, h, bands, true, None).unwrap();
            for b in 0..bands {
                for p in 0..pixels {
                    assert_eq!(
                        dec_u8[b].data.get_f32(p),
                        f32::from(raw_u8[p * bands + b]),
                        "u8 w={w} h={h} bands={bands}"
                    );
                }
            }

            // u16 Big-Endian horizontal differencing
            let raw_u16: Vec<u16> = (0..pixels * bands)
                .map(|i| (i.wrapping_mul(1021) ^ (i << 3)) as u16)
                .collect();
            let mut enc_u16_be = Vec::with_capacity(raw_u16.len() * 2);
            for y in 0..h as usize {
                let row = &raw_u16[y * w as usize * bands..(y + 1) * w as usize * bands];
                for i in 0..row.len() {
                    let v = if i >= bands {
                        row[i].wrapping_sub(row[i - bands])
                    } else {
                        row[i]
                    };
                    enc_u16_be.extend_from_slice(&v.to_be_bytes());
                }
            }
            let dec_u16 =
                reconstruct_u16(&enc_u16_be, w, h, bands, ByteOrder::Big, true, None).unwrap();
            for b in 0..bands {
                let BandData::U16 { ref data, .. } = dec_u16[b].data else {
                    panic!("expected U16");
                };
                for p in 0..pixels {
                    assert_eq!(
                        data[p],
                        raw_u16[p * bands + b],
                        "u16 BE w={w} h={h} bands={bands}"
                    );
                }
            }

            // i16 Big-Endian horizontal differencing
            let raw_i16: Vec<i16> = (0..pixels * bands)
                .map(|i| (i.wrapping_mul(733) as i16).wrapping_sub(12_000))
                .collect();
            let mut enc_i16_be = Vec::with_capacity(raw_i16.len() * 2);
            for y in 0..h as usize {
                let row = &raw_i16[y * w as usize * bands..(y + 1) * w as usize * bands];
                for i in 0..row.len() {
                    let v = if i >= bands {
                        row[i].wrapping_sub(row[i - bands])
                    } else {
                        row[i]
                    };
                    enc_i16_be.extend_from_slice(&v.to_be_bytes());
                }
            }
            let dec_i16 =
                reconstruct_i16(&enc_i16_be, w, h, bands, ByteOrder::Big, true, None).unwrap();
            for b in 0..bands {
                for p in 0..pixels {
                    assert_eq!(
                        dec_i16[b].data.get_f32(p),
                        f32::from(raw_i16[p * bands + b]),
                        "i16 BE w={w} h={h} bands={bands}"
                    );
                }
            }

            // u32 LE + BE horizontal differencing
            let raw_u32: Vec<u32> = (0..pixels * bands)
                .map(|i| (i as u32).wrapping_mul(1_000_003).wrapping_add(7))
                .collect();
            let mut enc_u32_le: Vec<u8> = raw_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
            encode_predictor2_le(&mut enc_u32_le, w, h, bands, 4).unwrap();
            let dec_u32_le = reconstruct_int32(
                &enc_u32_le,
                ReconstructTileSpec {
                    tile_w: w,
                    tile_h: h,
                    bands_in_tile: bands,
                    byte_order: ByteOrder::Little,
                },
                false,
                true,
                None,
            )
            .unwrap();
            for b in 0..bands {
                for p in 0..pixels {
                    assert_eq!(
                        dec_u32_le[b].data.get_f64(p),
                        f64::from(raw_u32[p * bands + b]),
                        "u32 LE w={w} h={h} bands={bands}"
                    );
                }
            }

            // i32 Big-Endian horizontal differencing
            let raw_i32: Vec<i32> = (0..pixels * bands)
                .map(|i| (i as i32).wrapping_mul(250_007).wrapping_sub(1_000_000))
                .collect();
            let mut enc_i32_be = Vec::with_capacity(raw_i32.len() * 4);
            for y in 0..h as usize {
                let row = &raw_i32[y * w as usize * bands..(y + 1) * w as usize * bands];
                for i in 0..row.len() {
                    let v = if i >= bands {
                        row[i].wrapping_sub(row[i - bands])
                    } else {
                        row[i]
                    };
                    enc_i32_be.extend_from_slice(&v.to_be_bytes());
                }
            }
            let dec_i32_be = reconstruct_int32(
                &enc_i32_be,
                ReconstructTileSpec {
                    tile_w: w,
                    tile_h: h,
                    bands_in_tile: bands,
                    byte_order: ByteOrder::Big,
                },
                true,
                true,
                None,
            )
            .unwrap();
            for b in 0..bands {
                for p in 0..pixels {
                    assert_eq!(
                        dec_i32_be[b].data.get_f64(p),
                        f64::from(raw_i32[p * bands + b]),
                        "i32 BE w={w} h={h} bands={bands}"
                    );
                }
            }
        }
    }
}

#[test]
fn predictor3_roundtrips_f32_and_f64_special_values_and_single_pixel_edges() {
    let f32_specials = [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        f32::MIN_POSITIVE,
        f32::from_bits(1), // smallest positive subnormal
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        12345.625,
    ];
    let f64_specials = [
        0.0f64,
        -0.0,
        1.0,
        -1.0,
        f64::MIN_POSITIVE,
        f64::from_bits(1), // smallest positive subnormal
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        -987_654.321_012_5,
    ];

    for &(w, h) in &[(1u32, 1u32), (1, 4), (5, 1), (7, 3)] {
        let pixels = (w * h) as usize;
        for bands in [1usize, 3] {
            // f32
            let vals_f32: Vec<f32> = (0..pixels * bands)
                .map(|i| f32_specials[i % f32_specials.len()])
                .collect();
            let mut enc_f32: Vec<u8> = vals_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
            encode_predictor3_f32(&mut enc_f32, w, h, bands).unwrap();
            let dec_f32 = reconstruct_predictor3(&mut enc_f32, w, h, bands, None).unwrap();
            for b in 0..bands {
                for p in 0..pixels {
                    let want = vals_f32[p * bands + b];
                    let got = dec_f32[b].data.get_f32(p);
                    if want.is_nan() {
                        assert!(got.is_nan(), "f32 NaN mismatch w={w} h={h} bands={bands}");
                    } else {
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "f32 bit mismatch w={w} h={h} bands={bands} p={p}"
                        );
                    }
                }
            }

            // f64
            let vals_f64: Vec<f64> = (0..pixels * bands)
                .map(|i| f64_specials[i % f64_specials.len()])
                .collect();
            let mut enc_f64: Vec<u8> = vals_f64.iter().flat_map(|v| v.to_le_bytes()).collect();
            encode_predictor3_f64(&mut enc_f64, w, h, bands).unwrap();
            let dec_f64 = reconstruct_f64(
                &mut enc_f64,
                w,
                h,
                bands,
                ByteOrder::Little,
                crate::Predictor::FloatingPoint,
                None,
            )
            .unwrap();
            for b in 0..bands {
                for p in 0..pixels {
                    let want = vals_f64[p * bands + b];
                    let got = dec_f64[b].data.get_f64(p);
                    if want.is_nan() {
                        assert!(got.is_nan(), "f64 NaN mismatch w={w} h={h} bands={bands}");
                    } else {
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "f64 bit mismatch w={w} h={h} bands={bands} p={p}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn predictor2_u8_roundtrip_and_scalar_parity(
            w in 1u32..=65,
            h in 1u32..=4,
            bands in 1usize..=4,
            seed in any::<u64>(),
        ) {
            let pixels = (w * h) as usize;
            let raw: Vec<u8> = (0..pixels * bands)
                .map(|i| {
                    let x = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    ((x ^ (x >> 32)) & 0xFF) as u8
                })
                .collect();

            let mut encoded = raw.clone();
            encode_predictor2_le(&mut encoded, w, h, bands, 1).unwrap();

            // Scalar horizontal prefix-sum reference on encoded bytes.
            let mut scalar = encoded.clone();
            let row_bytes = (w as usize) * bands;
            for y in 0..h as usize {
                prefix_sum_scalar(&mut scalar[y * row_bytes..(y + 1) * row_bytes], bands);
            }
            prop_assert_eq!(&scalar, &raw);

            let decoded = reconstruct_u8(&encoded, w, h, bands, true, None).unwrap();
            prop_assert_eq!(decoded.len(), bands);
            for b in 0..bands {
                for p in 0..pixels {
                    prop_assert_eq!(decoded[b].data.get_f32(p) as u8, raw[p * bands + b]);
                }
            }
        }

        #[test]
        fn predictor2_u16_roundtrip_and_scalar_parity(
            w in 1u32..=65,
            h in 1u32..=4,
            bands in 1usize..=4,
            seed in any::<u64>(),
        ) {
            let pixels = (w * h) as usize;
            let vals: Vec<u16> = (0..pixels * bands)
                .map(|i| {
                    let x = seed.wrapping_add((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                    ((x ^ (x >> 31)) & 0xFFFF) as u16
                })
                .collect();
            let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut encoded = raw.clone();
            encode_predictor2_le(&mut encoded, w, h, bands, 2).unwrap();

            let decoded =
                reconstruct_u16(&encoded, w, h, bands, ByteOrder::Little, true, None).unwrap();
            prop_assert_eq!(decoded.len(), bands);
            for b in 0..bands {
                for p in 0..pixels {
                    prop_assert_eq!(decoded[b].data.get_f32(p) as u16, vals[p * bands + b]);
                }
            }
        }

        #[test]
        fn predictor3_f32_roundtrip_and_scalar_parity(
            w in 1u32..=65,
            h in 1u32..=4,
            bands in 1usize..=4,
            seed in any::<u64>(),
        ) {
            let pixels = (w * h) as usize;
            let vals: Vec<f32> = (0..pixels * bands)
                .map(|i| {
                    let x = seed.wrapping_add((i as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
                    let bits = ((x ^ (x >> 29)) as u32) & 0x7F7F_FFFF; // finite positive/zero
                    let signed = if (x & 1) == 0 { bits } else { bits | 0x8000_0000 };
                    f32::from_bits(signed)
                })
                .collect();
            let mut encoded: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            encode_predictor3_f32(&mut encoded, w, h, bands).unwrap();

            // Scalar reference unshuffle after prefix sum on encoded bytes.
            let mut scalar_enc = encoded.clone();
            let row_bytes = (w as usize) * bands * 4;
            let samples_per_row = (w as usize) * bands;
            let mut scalar_vals = Vec::with_capacity(pixels * bands);
            for y in 0..h as usize {
                let row = &mut scalar_enc[y * row_bytes..(y + 1) * row_bytes];
                prefix_sum_scalar(row, bands);
                for s in 0..samples_per_row {
                    let b0 = row[s];
                    let b1 = row[samples_per_row + s];
                    let b2 = row[2 * samples_per_row + s];
                    let b3 = row[3 * samples_per_row + s];
                    scalar_vals.push(f32::from_be_bytes([b0, b1, b2, b3]));
                }
            }
            for (got, want) in scalar_vals.iter().zip(vals.iter()) {
                prop_assert_eq!(got.to_bits(), want.to_bits());
            }

            let decoded = reconstruct_predictor3(&mut encoded, w, h, bands, None).unwrap();
            prop_assert_eq!(decoded.len(), bands);
            for b in 0..bands {
                for p in 0..pixels {
                    let want = vals[p * bands + b];
                    let got = decoded[b].data.get_f32(p);
                    prop_assert_eq!(got.to_bits(), want.to_bits());
                }
            }
        }
    }
}
