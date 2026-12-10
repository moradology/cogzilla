use super::*;
use crate::predictor::clamp_f64_stat;
use crate::slab::BlockStats;

fn assert_stats_eq(got: BlockStats, exp: BlockStats, ctx: &str) {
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
fn f16_exhaustive_65536_bit_roundtrip() {
    for bits in 0u16..=u16::MAX {
        let f = f16_to_f32(bits);
        let rt = f32_to_f16_bits(f);
        if f.is_nan() {
            assert!(
                f16_to_f32(rt).is_nan(),
                "NaN lost for bits={bits:#06x} -> rt={rt:#06x}"
            );
            assert_eq!(
                rt & 0x8000,
                bits & 0x8000,
                "NaN sign lost for bits={bits:#06x}"
            );
        } else {
            assert_eq!(
                rt, bits,
                "f16 roundtrip mismatch for bits={bits:#06x} (f={f}) -> rt={rt:#06x}"
            );
        }
    }
}

#[test]
fn f32_to_f16_bits_round_to_nearest_even_and_overflow_underflow_edges() {
    // Normal ties-to-even around 1.0 (0x3C00) and 1.0 + 2^-10 (0x3C01).
    let ulp10 = 2.0f32.powi(-10);
    let half_ulp = ulp10 * 0.5;
    assert_eq!(f32_to_f16_bits(1.0 + half_ulp), 0x3C00); // tie -> even (0)
    assert_eq!(f32_to_f16_bits(1.0 + ulp10 + half_ulp), 0x3C02); // tie -> even (2)
    assert_eq!(f32_to_f16_bits(1.0 + half_ulp + 2.0f32.powi(-23)), 0x3C01); // above tie -> up

    // Subnormal ties-to-even around smallest subnormal 2^-24 (0x0001).
    let min_sub = 2.0f32.powi(-24);
    assert_eq!(f32_to_f16_bits(min_sub * 0.5), 0x0000); // tie -> even (0)
    assert_eq!(f32_to_f16_bits(-min_sub * 0.5), 0x8000); // negative zero preserved
    assert_eq!(f32_to_f16_bits(min_sub * 0.5001), 0x0001);
    assert_eq!(f32_to_f16_bits(min_sub * 1.5), 0x0002); // tie between 1 and 2 -> even (2)
    assert_eq!(f32_to_f16_bits(min_sub * 2.5), 0x0002); // tie between 2 and 3 -> even (2)

    // Subnormal-to-normal carry: midpoint between 0x03FF and 0x0400 rounds to even (0x0400).
    let min_norm = 2.0f32.powi(-14);
    assert_eq!(f32_to_f16_bits(min_norm - min_sub * 0.5), 0x0400);

    // Underflow well below subnormal range preserves sign.
    assert_eq!(f32_to_f16_bits(1e-20), 0x0000);
    assert_eq!(f32_to_f16_bits(-1e-20), 0x8000);
    assert_eq!(f32_to_f16_bits(f32::MIN_POSITIVE), 0x0000);

    // Overflow boundary: max finite f16 is 65504.0 (0x7BFF); 65520.0 ties to even -> +Inf.
    assert_eq!(f32_to_f16_bits(65504.0), 0x7BFF);
    assert_eq!(f32_to_f16_bits(65519.996), 0x7BFF);
    assert_eq!(f32_to_f16_bits(65520.0), 0x7C00);
    assert_eq!(f32_to_f16_bits(-65520.0), 0xFC00);
    assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
    assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
    assert!(f16_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
    assert!(f16_to_f32(f32_to_f16_bits(-f32::NAN)).is_nan());

    // quantize_f16_nodata idempotence and GDAL nodata mapping.
    for &v in &[-9999.0f32, -32768.0, -0.1, 0.0, 1.5, 65504.0] {
        let q = quantize_f16_nodata(v);
        assert_eq!(quantize_f16_nodata(q).to_bits(), q.to_bits());
    }
    assert!(quantize_f16_nodata(f32::NAN).is_nan());
}

#[test]
fn reconstruct_predictor1_simd_and_scalar_tail_transitions_and_all_nodata() {
    let widths = [1u32, 3, 7, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65];
    for &w in &widths {
        let pixels = w as usize;

        // 1. All-nodata (mix of NaN and finite nodata sentinel).
        let all_nd: Vec<f32> = (0..pixels)
            .map(|i| if i % 2 == 0 { -9999.0 } else { f32::NAN })
            .collect();
        let raw_nd: Vec<u8> = all_nd.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bands =
            reconstruct_predictor1(&raw_nd, w, 1, 1, ByteOrder::Little, Some(-9999.0)).unwrap();
        assert_stats_eq(
            bands[0].stats,
            BlockStats::ALL_NODATA,
            &format!("all_nd w={w}"),
        );
        for p in 0..pixels {
            assert!(
                bands[0].data.get_f32(p).is_nan(),
                "expected NaN at p={p} w={w}"
            );
        }

        // 2. Valid-in-tail-only (all pixels before the last are nodata; last pixel is valid).
        let mut tail_valid = vec![-9999.0f32; pixels];
        tail_valid[pixels - 1] = 7.25;
        let raw_tv: Vec<u8> = tail_valid.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bands =
            reconstruct_predictor1(&raw_tv, w, 1, 1, ByteOrder::Little, Some(-9999.0)).unwrap();
        let exp_stats = finalize_stats(true, pixels > 1, 7.25, 7.25);
        assert_stats_eq(bands[0].stats, exp_stats, &format!("tail_valid w={w}"));
        assert_eq!(bands[0].data.get_f32(pixels - 1), 7.25);

        // 3. Nodata-in-tail-only (all pixels before the last are valid; last pixel is nodata).
        let mut tail_nd: Vec<f32> = (0..pixels).map(|i| (i as f32) * 1.5 - 10.0).collect();
        tail_nd[pixels - 1] = -9999.0;
        let raw_tn: Vec<u8> = tail_nd.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bands =
            reconstruct_predictor1(&raw_tn, w, 1, 1, ByteOrder::Little, Some(-9999.0)).unwrap();
        if pixels == 1 {
            assert_stats_eq(bands[0].stats, BlockStats::ALL_NODATA, "tail_nd w=1");
        } else {
            let exp_min = -10.0f32;
            let exp_max = ((pixels - 2) as f32) * 1.5 - 10.0;
            assert_stats_eq(
                bands[0].stats,
                finalize_stats(true, true, exp_min, exp_max),
                &format!("tail_nd w={w}"),
            );
        }
        assert!(bands[0].data.get_f32(pixels - 1).is_nan());

        // 4. nodata = Some(f32::NAN) only masks NaN pixels, preserving finite values.
        let vals: Vec<f32> = (0..pixels).map(|i| (i as f32) - 5.0).collect();
        let raw_vals: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bands =
            reconstruct_predictor1(&raw_vals, w, 1, 1, ByteOrder::Little, Some(f32::NAN)).unwrap();
        assert_stats_eq(
            bands[0].stats,
            finalize_stats(true, false, -5.0, (pixels - 1) as f32 - 5.0),
            &format!("nan_nodata w={w}"),
        );
    }

    // 5. Unaligned input slices (offsets 1, 2, 3) + extra trailing padding bytes.
    let vals: Vec<f32> = (0..35).map(|i| (i as f32) * 0.5 - 8.0).collect();
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    for offset in 1usize..=3 {
        let mut padded = vec![0xAAu8; offset];
        padded.extend_from_slice(&raw);
        padded.extend_from_slice(&[0x55; 7]);
        let bands =
            reconstruct_predictor1(&padded[offset..], 35, 1, 1, ByteOrder::Little, None).unwrap();
        for (i, &want) in vals.iter().enumerate() {
            assert_eq!(bands[0].data.get_f32(i).to_bits(), want.to_bits());
        }
        assert_stats_eq(
            bands[0].stats,
            finalize_stats(true, false, -8.0, 9.0),
            &format!("unaligned offset={offset}"),
        );
    }

    // 6. Zero-dimension tile succeeds with ALL_NODATA stats.
    let z = reconstruct_predictor1(&[], 0, 4, 1, ByteOrder::Little, None).unwrap();
    assert_eq!(z.len(), 1);
    assert_stats_eq(z[0].stats, BlockStats::ALL_NODATA, "zero dim");
}

#[test]
fn reconstruct_predictor1_multiband_independent_band_stats_and_byte_orders() {
    let w = 7u32;
    let h = 3u32;
    let pixels = (w * h) as usize;
    let bands_count = 3usize;
    // Band 0: all valid (including -0.0 and subnormal)
    // Band 1: all nodata (-9999.0 and NaN)
    // Band 2: mixed valid and nodata
    let mut interleaved = Vec::with_capacity(pixels * bands_count);
    for p in 0..pixels {
        let b0 = if p == 0 {
            -0.0f32
        } else if p == 1 {
            f32::from_bits(1)
        } else {
            (p as f32) * 2.0
        };
        let b1 = if p % 2 == 0 { -9999.0 } else { f32::NAN };
        let b2 = if p % 3 == 0 { -9999.0 } else { -(p as f32) };
        interleaved.extend_from_slice(&[b0, b1, b2]);
    }

    for bo in [ByteOrder::Little, ByteOrder::Big] {
        let raw: Vec<u8> = interleaved
            .iter()
            .flat_map(|v| match bo {
                ByteOrder::Little => v.to_le_bytes(),
                ByteOrder::Big => v.to_be_bytes(),
            })
            .collect();
        let out = reconstruct_predictor1(&raw, w, h, bands_count, bo, Some(-9999.0)).unwrap();
        assert_eq!(out.len(), 3);

        // Band 0: all valid, -0.0 and subnormal bit-exact.
        assert!(out[0].stats.no_nodata && !out[0].stats.all_nodata);
        assert_eq!(out[0].data.get_f32(0).to_bits(), (-0.0f32).to_bits());
        assert_eq!(out[0].data.get_f32(1).to_bits(), 1u32);
        assert_eq!(out[0].stats.max, ((pixels - 1) as f32) * 2.0);

        // Band 1: all nodata.
        assert_stats_eq(
            out[1].stats,
            BlockStats::ALL_NODATA,
            &format!("b1 bo={bo:?}"),
        );

        // Band 2: mixed.
        assert!(!out[2].stats.all_nodata && !out[2].stats.no_nodata);
        assert_eq!(out[2].stats.min, -((pixels - 1) as f32));
        assert_eq!(out[2].stats.max, -1.0);
    }
}

#[test]
fn reconstruct_subbyte_1bit_msb_first_row_padding_multiband_and_nodata() {
    // Explicit MSB-first single-byte check: 0b1011_0100 -> [1, 0, 1, 1, 0, 1, 0, 0]
    let out = reconstruct_subbyte(&[0b1011_0100], 8, 1, 1, 1, None).unwrap();
    let BandData::U8 { ref data, nodata } = out[0].data else {
        panic!("expected BandData::U8");
    };
    assert_eq!(nodata, None);
    assert_eq!(&**data, &[1, 0, 1, 1, 0, 1, 0, 0]);
    assert_stats_eq(
        out[0].stats,
        finalize_stats(true, false, 0.0, 1.0),
        "1bit basic",
    );

    // Multi-row, odd widths, multi-band with non-zero trailing pad bits per row.
    for &w in &[1u32, 3, 7, 8, 9, 15, 16, 17] {
        let h = 3u32;
        for bands in [1usize, 2, 3, 4] {
            let samples_per_row = (w as usize) * bands;
            let row_bytes = samples_per_row.div_ceil(8);
            let mut raw = vec![0xFFu8; row_bytes * (h as usize)]; // fill with 1s so pad bits are non-zero
            let mut expected = vec![vec![0u8; (w * h) as usize]; bands];

            for y in 0..h as usize {
                let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
                // Clear data bits, keep trailing pad bits set to 1.
                for s in 0..samples_per_row {
                    let bit = ((y * 7 + s * 3 + 1) & 1) as u8;
                    let byte_idx = s >> 3;
                    let shift = 7 - (s & 7);
                    if bit == 0 {
                        row[byte_idx] &= !(1u8 << shift);
                    } else {
                        row[byte_idx] |= 1u8 << shift;
                    }
                    let x = s / bands;
                    let b = s % bands;
                    expected[b][y * (w as usize) + x] = bit;
                }
            }

            for nd in [
                None,
                Some(0.0f32),
                Some(1.0),
                Some(0.5),
                Some(-1.0),
                Some(256.0),
                Some(f32::NAN),
            ] {
                let decoded = reconstruct_subbyte(&raw, w, h, bands, 1, nd).unwrap();
                assert_eq!(decoded.len(), bands);
                let exp_nd = nd
                    .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 255.0 && v.fract() == 0.0)
                    .map(|v| v as u8);
                for b in 0..bands {
                    let BandData::U8 { ref data, nodata } = decoded[b].data else {
                        panic!("expected BandData::U8");
                    };
                    assert_eq!(nodata, exp_nd);
                    assert_eq!(
                        &**data,
                        expected[b].as_slice(),
                        "1bit w={w} bands={bands} b={b}"
                    );
                }
            }
        }
    }

    // All-nodata 1-bit tile.
    let zeros = [0u8; 2];
    let nd_only = reconstruct_subbyte(&zeros, 5, 2, 1, 1, Some(0.0)).unwrap();
    assert_stats_eq(nd_only[0].stats, BlockStats::ALL_NODATA, "1bit all nodata");
}

#[test]
fn reconstruct_subbyte_4bit_msb_first_row_padding_multiband_and_nodata() {
    // Explicit MSB-first nibble check: 0xA5 -> [10, 5]
    let out = reconstruct_subbyte(&[0xA5], 2, 1, 1, 4, None).unwrap();
    let BandData::U8 { ref data, nodata } = out[0].data else {
        panic!("expected BandData::U8");
    };
    assert_eq!(nodata, None);
    assert_eq!(&**data, &[0xA, 0x5]);
    assert_stats_eq(
        out[0].stats,
        finalize_stats(true, false, 5.0, 10.0),
        "4bit basic",
    );

    // Multi-row, odd/even widths, multi-band with non-zero trailing pad nibbles per row.
    for &w in &[1u32, 2, 3, 5, 16, 17] {
        let h = 3u32;
        for bands in [1usize, 2, 3, 4] {
            let samples_per_row = (w as usize) * bands;
            let row_bytes = samples_per_row.div_ceil(2);
            let mut raw = vec![0xFFu8; row_bytes * (h as usize)]; // non-zero pad nibble
            let mut expected = vec![vec![0u8; (w * h) as usize]; bands];

            for y in 0..h as usize {
                let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
                for s in 0..samples_per_row {
                    let nib = ((y * 5 + s * 3 + 2) & 0x0F) as u8;
                    let byte_idx = s >> 1;
                    if (s & 1) == 0 {
                        row[byte_idx] = (nib << 4) | (row[byte_idx] & 0x0F);
                    } else {
                        row[byte_idx] = (row[byte_idx] & 0xF0) | nib;
                    }
                    let x = s / bands;
                    let b = s % bands;
                    expected[b][y * (w as usize) + x] = nib;
                }
            }

            let decoded = reconstruct_subbyte(&raw, w, h, bands, 4, Some(15.0)).unwrap();
            assert_eq!(decoded.len(), bands);
            for b in 0..bands {
                let BandData::U8 { ref data, nodata } = decoded[b].data else {
                    panic!("expected BandData::U8");
                };
                assert_eq!(nodata, Some(15));
                assert_eq!(
                    &**data,
                    expected[b].as_slice(),
                    "4bit w={w} bands={bands} b={b}"
                );
            }
        }
    }

    // Unsupported sub-byte bit depths return Err(Unsupported).
    for bad_bits in [0u8, 2, 3, 5, 8, 16] {
        assert!(matches!(
            reconstruct_subbyte(&[0u8; 16], 2, 2, 1, bad_bits, None),
            Err(CodecError::Unsupported(_))
        ));
    }
}

#[test]
fn reconstruct_uint12_msb_first_odd_even_rows_padding_multiband_and_nodata() {
    for &w in &[1u32, 2, 3, 4, 5, 17] {
        let h = 3u32;
        for bands in [1usize, 2, 3, 4] {
            let samples_per_row = (w as usize) * bands;
            let row_bytes = (samples_per_row * 3).div_ceil(2);
            let mut raw = vec![0xFFu8; row_bytes * (h as usize)]; // non-zero trailing pad nibble
            let mut expected = vec![vec![0u16; (w * h) as usize]; bands];

            for y in 0..h as usize {
                let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
                let mut s = 0usize;
                while s < samples_per_row {
                    let v0 = (((y * 257 + s * 409) & 0x0FFF) as u16).min(4095);
                    let x0 = s / bands;
                    let b0 = s % bands;
                    expected[b0][y * (w as usize) + x0] = v0;
                    let byte_off = (s >> 1) * 3;
                    row[byte_off] = (v0 >> 4) as u8;
                    if s + 1 < samples_per_row {
                        let v1 = (((y * 257 + (s + 1) * 409) & 0x0FFF) as u16).min(4095);
                        let x1 = (s + 1) / bands;
                        let b1 = (s + 1) % bands;
                        expected[b1][y * (w as usize) + x1] = v1;
                        row[byte_off + 1] = (((v0 & 0x0F) as u8) << 4) | ((v1 >> 8) as u8);
                        row[byte_off + 2] = (v1 & 0xFF) as u8;
                    } else {
                        // Keep low nibble as 0x0F to prove row padding is ignored.
                        row[byte_off + 1] = (((v0 & 0x0F) as u8) << 4) | 0x0F;
                    }
                    s += 2;
                }
            }

            for nd in [
                None,
                Some(0.0f32),
                Some(4095.0),
                Some(4096.0),
                Some(-1.0),
                Some(1.5),
                Some(f32::NAN),
            ] {
                let decoded = reconstruct_uint12(&raw, w, h, bands, nd).unwrap();
                assert_eq!(decoded.len(), bands);
                let exp_nd = nd
                    .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 4095.0 && v.fract() == 0.0)
                    .map(|v| v as u16);
                for b in 0..bands {
                    let BandData::U16 { ref data, nodata } = decoded[b].data else {
                        panic!("expected BandData::U16");
                    };
                    assert_eq!(nodata, exp_nd);
                    assert_eq!(
                        &**data,
                        expected[b].as_slice(),
                        "uint12 w={w} bands={bands} b={b}"
                    );
                }
            }
        }
    }

    // All-nodata 12-bit tile (two samples = 4095, 4095 -> 0xFF, 0xFF, 0xFF).
    let nd_only = reconstruct_uint12(&[0xFF, 0xFF, 0xFF], 2, 1, 1, Some(4095.0)).unwrap();
    assert_stats_eq(
        nd_only[0].stats,
        BlockStats::ALL_NODATA,
        "uint12 all nodata",
    );
}

#[test]
fn reconstruct_f16_uncompressed_le_be_multiband_and_quantized_nodata() {
    let f16_nd_bits = f32_to_f16_bits(-9999.0); // quantizes to -10000.0
    assert_eq!(f16_to_f32(f16_nd_bits), -10000.0);

    for &w in &[1u32, 3, 7, 17] {
        let h = 2u32;
        let pixels = (w * h) as usize;
        for bands in [1usize, 2, 3, 4] {
            let sample_bits: Vec<u16> = (0..pixels * bands)
                .map(|i| match i % 8 {
                    0 => f16_nd_bits,
                    1 => 0x0001, // smallest subnormal
                    2 => 0x8000, // -0.0
                    3 => 0x3C00, // 1.0
                    4 => 0xBC00, // -1.0
                    5 => 0x7E00, // NaN
                    6 => 0x7C00, // +Inf
                    _ => 0x4500, // 5.0
                })
                .collect();

            for bo in [ByteOrder::Little, ByteOrder::Big] {
                let raw: Vec<u8> = sample_bits
                    .iter()
                    .flat_map(|b| match bo {
                        ByteOrder::Little => b.to_le_bytes(),
                        ByteOrder::Big => b.to_be_bytes(),
                    })
                    .collect();
                let decoded =
                    reconstruct_f16_uncompressed(&raw, w, h, bands, bo, Some(-9999.0)).unwrap();
                assert_eq!(decoded.len(), bands);
                let qnd = Some(quantize_f16_nodata(-9999.0));
                for b in 0..bands {
                    let mut av = false;
                    let mut an = false;
                    let mut mn = f32::INFINITY;
                    let mut mx = f32::NEG_INFINITY;
                    for p in 0..pixels {
                        let (exp, is_nd) = check_val(f16_to_f32(sample_bits[p * bands + b]), qnd);
                        let got = decoded[b].data.get_f32(p);
                        if is_nd {
                            an = true;
                            assert!(
                                got.is_nan(),
                                "f16 NaN mismatch w={w} bands={bands} bo={bo:?} b={b} p={p}"
                            );
                        } else {
                            av = true;
                            mn = mn.min(exp);
                            mx = mx.max(exp);
                            assert_eq!(got.to_bits(), exp.to_bits());
                        }
                    }
                    assert_stats_eq(
                        decoded[b].stats,
                        finalize_stats(av, an, mn, mx),
                        &format!("f16 w={w} bands={bands} bo={bo:?} b={b}"),
                    );
                }
            }
        }
    }

    // All-nodata f16 tile via quantized nodata.
    let raw_all_nd: Vec<u8> = [f16_nd_bits; 4]
        .iter()
        .flat_map(|b| b.to_be_bytes())
        .collect();
    let all_nd =
        reconstruct_f16_uncompressed(&raw_all_nd, 2, 2, 1, ByteOrder::Big, Some(-9999.0)).unwrap();
    assert_stats_eq(all_nd[0].stats, BlockStats::ALL_NODATA, "f16 all nodata");
}

#[test]
fn reconstruct_f64_uncompressed_le_be_multiband_precision_and_stat_clamping() {
    for &w in &[1u32, 3, 7, 17] {
        let h = 2u32;
        let pixels = (w * h) as usize;
        for bands in [1usize, 2, 3, 4] {
            let vals: Vec<f64> = (0..pixels * bands)
                .map(|i| match i % 7 {
                    0 => -9999.0,
                    1 => 1.0 + 1e-15, // exceeds f32 precision
                    2 => 1e100,       // exceeds f32::MAX -> clamps stat to f32::MAX
                    3 => -1e100,      // below f32::MIN -> clamps stat to f32::MIN
                    4 => -0.0,
                    5 => f64::NAN,
                    _ => std::f64::consts::PI * (i as f64),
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
                let decoded =
                    reconstruct_f64_uncompressed(&raw, w, h, bands, bo, Some(-9999.0)).unwrap();
                assert_eq!(decoded.len(), bands);
                for b in 0..bands {
                    let BandData::F64(ref slice) = decoded[b].data else {
                        panic!("expected BandData::F64");
                    };
                    let mut av = false;
                    let mut an = false;
                    let mut mn = f64::INFINITY;
                    let mut mx = f64::NEG_INFINITY;
                    for p in 0..pixels {
                        let (exp, is_nd) = check_val_f64(vals[p * bands + b], Some(-9999.0));
                        let got = slice[p];
                        if is_nd {
                            an = true;
                            assert!(
                                got.is_nan(),
                                "f64 NaN mismatch w={w} bands={bands} bo={bo:?} b={b} p={p}"
                            );
                        } else {
                            av = true;
                            mn = mn.min(exp);
                            mx = mx.max(exp);
                            assert_eq!(
                                got.to_bits(),
                                exp.to_bits(),
                                "f64 bit mismatch w={w} bands={bands} bo={bo:?} b={b} p={p}"
                            );
                        }
                    }
                    assert_stats_eq(
                        decoded[b].stats,
                        finalize_stats(av, an, clamp_f64_stat(mn), clamp_f64_stat(mx)),
                        &format!("f64 w={w} bands={bands} bo={bo:?} b={b}"),
                    );
                }
            }
        }
    }

    // All-nodata f64 tile.
    let raw_all_nd: Vec<u8> = [-9999.0f64, f64::NAN]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let all_nd =
        reconstruct_f64_uncompressed(&raw_all_nd, 2, 1, 1, ByteOrder::Little, Some(-9999.0))
            .unwrap();
    assert_stats_eq(all_nd[0].stats, BlockStats::ALL_NODATA, "f64 all nodata");
}
