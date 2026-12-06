use super::*;
use crate::Predictor;
use crate::predictor::ReconstructTileSpec;
use crate::predictor::pred1::f32_to_f16_bits;
use crate::slab::BlockStats;

fn assert_stats_eq(got: BlockStats, exp: BlockStats, ctx: &str) {
    assert_eq!(got.all_nodata, exp.all_nodata, "all_nodata mismatch: {ctx}");
    assert_eq!(got.no_nodata, exp.no_nodata, "no_nodata mismatch: {ctx}");
    assert_eq!(got.min.to_bits(), exp.min.to_bits(), "min mismatch: {ctx}");
    assert_eq!(got.max.to_bits(), exp.max.to_bits(), "max mismatch: {ctx}");
}

fn scalar_unshuffle_stride1(
    planes: [&[u8]; 4],
    finite_nodata: Option<f32>,
) -> (Vec<f32>, BlockStats) {
    let [p0, p1, p2, p3] = planes;
    let n = p0.len();
    let mut dst = vec![0.0f32; n];
    let mut any_valid = false;
    let mut any_nodata = false;
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;
    for i in 0..n {
        let raw = f32::from_le_bytes([p3[i], p2[i], p1[i], p0[i]]);
        let (v, is_nd) = check_val(raw, finite_nodata);
        dst[i] = v;
        if is_nd {
            any_nodata = true;
        } else {
            any_valid = true;
            if v < min_val {
                min_val = v;
            }
            if v > max_val {
                max_val = v;
            }
        }
    }
    (dst, finalize_stats(any_valid, any_nodata, min_val, max_val))
}

fn scalar_unshuffle_stride3(
    planes: [&[u8]; 4],
    w: usize,
    finite_nodata: Option<f32>,
) -> ([Vec<f32>; 3], [BlockStats; 3]) {
    let [p0, p1, p2, p3] = planes;
    let mut dst = [vec![0.0f32; w], vec![0.0f32; w], vec![0.0f32; w]];
    let mut any_valid = [false; 3];
    let mut any_nodata = [false; 3];
    let mut min_val = [f32::INFINITY; 3];
    let mut max_val = [f32::NEG_INFINITY; 3];
    for x in 0..w {
        for b in 0..3 {
            let idx = x * 3 + b;
            let raw = f32::from_le_bytes([p3[idx], p2[idx], p1[idx], p0[idx]]);
            let (v, is_nd) = check_val(raw, finite_nodata);
            dst[b][x] = v;
            if is_nd {
                any_nodata[b] = true;
            } else {
                any_valid[b] = true;
                if v < min_val[b] {
                    min_val[b] = v;
                }
                if v > max_val[b] {
                    max_val[b] = v;
                }
            }
        }
    }
    let stats = std::array::from_fn(|b| {
        finalize_stats(any_valid[b], any_nodata[b], min_val[b], max_val[b])
    });
    (dst, stats)
}

fn build_f32_planes(vals: &[f32]) -> [Vec<u8>; 4] {
    let n = vals.len();
    let mut p0 = Vec::with_capacity(n);
    let mut p1 = Vec::with_capacity(n);
    let mut p2 = Vec::with_capacity(n);
    let mut p3 = Vec::with_capacity(n);
    for &v in vals {
        let be = v.to_be_bytes();
        p0.push(be[0]);
        p1.push(be[1]);
        p2.push(be[2]);
        p3.push(be[3]);
    }
    [p0, p1, p2, p3]
}

#[test]
fn diff_bytes_from_matches_scalar_across_strides_and_lengths() {
    for stride in [1usize, 2, 3, 4] {
        for len in [0usize, 1, 2, 3, 4, 15, 16, 17, 31, 32, 33, 65] {
            let src: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(59) ^ (i >> 2) ^ 0x7E) & 0xFF) as u8)
                .collect();
            let mut got = vec![0u8; len];
            diff_bytes_from(&src, &mut got, stride);

            let mut exp = src.clone();
            for i in stride..len {
                exp[i] = src[i].wrapping_sub(src[i - stride]);
            }
            assert_eq!(got, exp, "diff_bytes_from stride={stride} len={len}");
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn shuffle_f32_row_avx2_matches_scalar() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    for samples in [0usize, 1, 15, 16, 17, 31, 32, 33, 65] {
        let src: Vec<u8> = (0..samples * 4)
            .map(|i| ((i.wrapping_mul(37) ^ (i >> 1)) & 0xFF) as u8)
            .collect();
        let mut got = vec![0u8; samples * 4];
        // SAFETY: AVX2 availability verified above; both slices have length `samples * 4`.
        unsafe { shuffle_f32_row_avx2(&src, &mut got, samples) };

        let mut exp = vec![0u8; samples * 4];
        for i in 0..samples {
            exp[i] = src[i * 4 + 3];
            exp[samples + i] = src[i * 4 + 2];
            exp[2 * samples + i] = src[i * 4 + 1];
            exp[3 * samples + i] = src[i * 4];
        }
        assert_eq!(got, exp, "shuffle_f32_row_avx2 samples={samples}");
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[test]
fn simd_unshuffle_stride1_and_stride3_match_scalar_across_widths_and_nodata() {
    #[cfg(target_arch = "x86_64")]
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }

    // 1. Stride-1 unshuffle kernel
    for &w in &[0usize, 1, 3, 15, 16, 17, 31, 32, 33, 65] {
        let vals: Vec<f32> = (0..w)
            .map(|i| match i % 11 {
                0 => -9999.0,
                2 => f32::NAN,
                4 => f32::INFINITY,
                6 => f32::NEG_INFINITY,
                8 => -0.0,
                10 => f32::from_bits(1),
                _ => (i as f32) * 1.25 - 40.5,
            })
            .collect();
        let [p0, p1, p2, p3] = build_f32_planes(&vals);

        for nd in [None, Some(-9999.0f32), Some(0.0f32)] {
            let (exp_dst, exp_stats) = scalar_unshuffle_stride1([&p0, &p1, &p2, &p3], nd);
            let mut got_dst = vec![0.0f32; w];
            let mut av = false;
            let mut an = false;
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            // SAFETY: Target SIMD verified above; planes and `got_dst` have length `w`.
            unsafe {
                unshuffle_row_stride1_simd(
                    [&p0, &p1, &p2, &p3],
                    &mut got_dst,
                    nd,
                    BandF32Stats {
                        any_valid: &mut av,
                        any_nodata: &mut an,
                        min_val: &mut mn,
                        max_val: &mut mx,
                    },
                );
            }
            for i in 0..w {
                if exp_dst[i].is_nan() {
                    assert!(got_dst[i].is_nan(), "stride1 SIMD NaN w={w} nd={nd:?} i={i}");
                } else {
                    assert_eq!(
                        got_dst[i].to_bits(),
                        exp_dst[i].to_bits(),
                        "stride1 SIMD bits w={w} nd={nd:?} i={i}"
                    );
                }
            }
            assert_stats_eq(
                finalize_stats(av, an, mn, mx),
                exp_stats,
                &format!("stride1 SIMD w={w} nd={nd:?}"),
            );
        }
    }

    // 2. Stride-3 unshuffle kernel with band 0 all-nodata, band 1 mixed, band 2 all-valid
    for &w in &[0usize, 1, 7, 15, 16, 17, 31, 32, 33, 65] {
        let mut vals = vec![0.0f32; w * 3];
        for x in 0..w {
            vals[x * 3] = -9999.0;
            vals[x * 3 + 1] = match x % 5 {
                0 => -9999.0,
                2 => f32::NAN,
                _ => (x as f32) * 0.5 - 10.0,
            };
            vals[x * 3 + 2] = (x as f32) * 2.0 + 1.0;
        }
        let [p0, p1, p2, p3] = build_f32_planes(&vals);

        for nd in [None, Some(-9999.0f32)] {
            let (exp_dst, exp_stats) = scalar_unshuffle_stride3([&p0, &p1, &p2, &p3], w, nd);
            let mut d0 = vec![0.0f32; w];
            let mut d1 = vec![0.0f32; w];
            let mut d2 = vec![0.0f32; w];
            let mut av = [false; 3];
            let mut an = [false; 3];
            let mut mn = [f32::INFINITY; 3];
            let mut mx = [f32::NEG_INFINITY; 3];
            let mut stats = Rgb3F32Stats {
                any_valid: &mut av,
                any_nodata: &mut an,
                min_val: &mut mn,
                max_val: &mut mx,
            };
            // SAFETY: Target SIMD verified above; planes have `w * 3` bytes and dsts have `w` elements.
            unsafe {
                unshuffle_row_stride3_simd(
                    [&p0, &p1, &p2, &p3],
                    [&mut d0, &mut d1, &mut d2],
                    nd,
                    &mut stats,
                );
            }
            let got_dsts = [&d0, &d1, &d2];
            for b in 0..3 {
                for x in 0..w {
                    if exp_dst[b][x].is_nan() {
                        assert!(got_dsts[b][x].is_nan(), "stride3 SIMD NaN w={w} b={b} x={x}");
                    } else {
                        assert_eq!(
                            got_dsts[b][x].to_bits(),
                            exp_dst[b][x].to_bits(),
                            "stride3 SIMD bits w={w} b={b} x={x}"
                        );
                    }
                }
                assert_stats_eq(
                    finalize_stats(av[b], an[b], mn[b], mx[b]),
                    exp_stats[b],
                    &format!("stride3 SIMD w={w} nd={nd:?} b={b}"),
                );
            }
        }
    }
}

#[test]
fn encode_and_reconstruct_predictor3_f32_heap_row_specials_and_all_nodata() {
    // Wide row (> 16384 bytes) exercises heap scratch buffer in `encode_predictor3_le_impl`.
    let w = 4100u32;
    let h = 2u32;
    let pixels = (w * h) as usize;
    let vals: Vec<f32> = (0..pixels)
        .map(|i| match i {
            0 => 0.0,
            1 => -0.0,
            2 => f32::from_bits(1),
            3 => f32::MIN_POSITIVE,
            4 => f32::MAX,
            5 => f32::MIN,
            6 => f32::INFINITY,
            7 => f32::NEG_INFINITY,
            8 => f32::NAN,
            9 => -9999.0,
            _ => ((i % 251) as f32) * 0.125 - 15.5,
        })
        .collect();
    let mut buf: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    encode_predictor3_f32(&mut buf, w, h, 1).unwrap();
    let bands = reconstruct_predictor3(&mut buf, w, h, 1, Some(-9999.0)).unwrap();
    assert_eq!(bands.len(), 1);
    for (i, &exp) in vals.iter().enumerate() {
        let got = bands[0].data.get_f32(i);
        if exp.is_nan() || exp == -9999.0 {
            assert!(got.is_nan(), "wide row NaN/nodata at {i}");
        } else {
            assert_eq!(got.to_bits(), exp.to_bits(), "wide row bits at {i}");
        }
    }
    assert!(!bands[0].stats.all_nodata);
    assert!(!bands[0].stats.no_nodata);
    assert_eq!(bands[0].stats.min, f32::NEG_INFINITY);
    assert_eq!(bands[0].stats.max, f32::INFINITY);

    // All-nodata tile -> BlockStats::ALL_NODATA
    let mut all_nd: Vec<u8> = vec![-9999.0f32; 34]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    encode_predictor3_f32(&mut all_nd, 17, 2, 1).unwrap();
    let b_nd = reconstruct_predictor3(&mut all_nd, 17, 2, 1, Some(-9999.0)).unwrap();
    assert_stats_eq(b_nd[0].stats, BlockStats::ALL_NODATA, "pred3 f32 all_nodata");
}

#[test]
fn reconstruct_f64_all_predictors_le_be_clamped_stats_and_all_nodata() {
    let w = 3u32;
    let h = 2u32;
    let pixels = (w * h) as usize;
    // Band 0: extreme f64 values (> f32::MAX) + -0.0 + nodata; Band 1: all nodata
    let b0 = [1e300f64, -1e300, -0.0, -9999.0, f64::NAN, 42.125];
    let b1 = [-9999.0f64; 6];
    let mut interleaved = Vec::with_capacity(pixels * 2);
    for p in 0..pixels {
        interleaved.push(b0[p]);
        interleaved.push(b1[p]);
    }

    // 1. Predictor::FloatingPoint roundtrip
    let mut raw_p3: Vec<u8> = interleaved.iter().flat_map(|v| v.to_le_bytes()).collect();
    encode_predictor3_f64(&mut raw_p3, w, h, 2).unwrap();
    let dec_p3 = reconstruct_f64(
        &mut raw_p3,
        w,
        h,
        2,
        ByteOrder::Little,
        Predictor::FloatingPoint,
        Some(-9999.0),
    )
    .unwrap();
    assert_eq!(dec_p3[0].data.get_f64(0), 1e300);
    assert_eq!(dec_p3[0].data.get_f64(1), -1e300);
    assert_eq!(dec_p3[0].data.get_f64(2).to_bits(), (-0.0f64).to_bits());
    assert!(dec_p3[0].data.get_f64(3).is_nan());
    assert!(dec_p3[0].data.get_f64(4).is_nan());
    assert_eq!(dec_p3[0].data.get_f64(5), 42.125);
    assert_eq!(dec_p3[0].stats.min, f32::MIN);
    assert_eq!(dec_p3[0].stats.max, f32::MAX);
    assert!(!dec_p3[0].stats.no_nodata);
    assert_stats_eq(dec_p3[1].stats, BlockStats::ALL_NODATA, "f64 p3 band 1 all_nodata");

    // 2. Predictor::None and Predictor::HorizontalInt across LE & BE
    for bo in [ByteOrder::Little, ByteOrder::Big] {
        let mut raw_p1: Vec<u8> = interleaved
            .iter()
            .flat_map(|v| match bo {
                ByteOrder::Little => v.to_le_bytes(),
                ByteOrder::Big => v.to_be_bytes(),
            })
            .collect();
        let dec_p1 = reconstruct_f64(&mut raw_p1, w, h, 2, bo, Predictor::None, Some(-9999.0)).unwrap();
        assert_eq!(dec_p1[0].data.get_f64(0), 1e300);
        assert_eq!(dec_p1[0].data.get_f64(5), 42.125);
        assert_stats_eq(dec_p1[1].stats, BlockStats::ALL_NODATA, "f64 p1 band 1 all_nodata");

        let mut raw_p2 = Vec::with_capacity(interleaved.len() * 8);
        for y in 0..h as usize {
            let mut prev = [0u64; 2];
            for x in 0..w as usize {
                for b in 0..2 {
                    let bits = interleaved[(y * w as usize + x) * 2 + b].to_bits();
                    let delta = bits.wrapping_sub(prev[b]);
                    prev[b] = bits;
                    match bo {
                        ByteOrder::Little => raw_p2.extend_from_slice(&delta.to_le_bytes()),
                        ByteOrder::Big => raw_p2.extend_from_slice(&delta.to_be_bytes()),
                    }
                }
            }
        }
        let dec_p2 = reconstruct_f64(
            &mut raw_p2,
            w,
            h,
            2,
            bo,
            Predictor::HorizontalInt,
            Some(-9999.0),
        )
        .unwrap();
        assert_eq!(dec_p2[0].data.get_f64(0), 1e300);
        assert_eq!(dec_p2[0].data.get_f64(2).to_bits(), (-0.0f64).to_bits());
        assert!(dec_p2[0].data.get_f64(3).is_nan());
        assert_stats_eq(dec_p2[1].stats, BlockStats::ALL_NODATA, "f64 p2 band 1 all_nodata");
    }
}

#[test]
fn reconstruct_f16_all_predictors_quantized_nodata_and_specials() {
    // -9999.0 quantizes to -10000.0 in f16 (0xE4E2)
    let nd_bits = f32_to_f16_bits(-9999.0);
    assert_eq!(f16_to_f32(nd_bits), -10000.0);

    let bits: [u16; 6] = [
        0x3C00,  // 1.0
        0x0001,  // smallest subnormal (2^-24)
        0x8000,  // -0.0
        nd_bits, // -10000.0 (matches nodata = -9999.0)
        0x7C00,  // +Inf
        0x7E00,  // NaN
    ];

    // Predictor::FloatingPoint roundtrip
    let mut raw_p3: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    encode_predictor3_f16(&mut raw_p3, 3, 2, 1).unwrap();
    let dec_p3 = reconstruct_f16(
        &mut raw_p3,
        3,
        2,
        1,
        ByteOrder::Little,
        Predictor::FloatingPoint,
        Some(-9999.0),
    )
    .unwrap();
    assert_eq!(dec_p3[0].data.get_f32(0), 1.0);
    assert_eq!(dec_p3[0].data.get_f32(1), 2.0f32.powi(-24));
    assert_eq!(dec_p3[0].data.get_f32(2).to_bits(), (-0.0f32).to_bits());
    assert!(dec_p3[0].data.get_f32(3).is_nan());
    assert_eq!(dec_p3[0].data.get_f32(4), f32::INFINITY);
    assert!(dec_p3[0].data.get_f32(5).is_nan());
    assert!(!dec_p3[0].stats.all_nodata);
    assert!(!dec_p3[0].stats.no_nodata);
    assert_eq!(dec_p3[0].stats.min, -0.0);
    assert_eq!(dec_p3[0].stats.max, f32::INFINITY);

    // Predictor::HorizontalInt (LE & BE) and Predictor::None (BE)
    for bo in [ByteOrder::Little, ByteOrder::Big] {
        let mut raw_p2 = Vec::with_capacity(bits.len() * 2);
        for y in 0..2 {
            let mut prev = 0u16;
            for x in 0..3 {
                let v = bits[y * 3 + x];
                let d = v.wrapping_sub(prev);
                prev = v;
                match bo {
                    ByteOrder::Little => raw_p2.extend_from_slice(&d.to_le_bytes()),
                    ByteOrder::Big => raw_p2.extend_from_slice(&d.to_be_bytes()),
                }
            }
        }
        let dec_p2 = reconstruct_f16(
            &mut raw_p2,
            3,
            2,
            1,
            bo,
            Predictor::HorizontalInt,
            Some(-9999.0),
        )
        .unwrap();
        assert_eq!(dec_p2[0].data.get_f32(0), 1.0);
        assert!(dec_p2[0].data.get_f32(3).is_nan());
        assert_eq!(dec_p2[0].data.get_f32(4), f32::INFINITY);
    }
}

#[test]
fn reconstruct_complex_float_cfloat32_and_cfloat64_all_predictors_nodata_and_stats() {
    // 2x2 tile, 1 band:
    // p0: (3.0, 4.0) -> amp 5.0
    // p1: (-999.0, 0.0) -> nodata
    // p2: (-999.0, 2.0) -> valid (im != 0 && im != nd)
    // p3: (f32::INFINITY, 1.0) -> nodata (non-finite)
    let cf32_pairs: [(f32, f32); 4] = [
        (3.0, 4.0),
        (-999.0, 0.0),
        (-999.0, 2.0),
        (f32::INFINITY, 1.0),
    ];

    for bo in [ByteOrder::Little, ByteOrder::Big] {
        // Predictor::None
        let raw_none: Vec<u8> = cf32_pairs
            .iter()
            .flat_map(|&(r, i)| match bo {
                ByteOrder::Little => [r.to_le_bytes(), i.to_le_bytes()].concat(),
                ByteOrder::Big => [r.to_be_bytes(), i.to_be_bytes()].concat(),
            })
            .collect();
        let spec = ReconstructTileSpec {
            tile_w: 2,
            tile_h: 2,
            bands_in_tile: 1,
            byte_order: bo,
        };
        let b_none = reconstruct_complex_float(
            &raw_none,
            None,
            spec,
            false,
            Predictor::None,
            Some(-999.0),
        )
        .unwrap();
        assert_eq!(b_none[0].data.get_complex_f32(0), (3.0, 4.0));
        assert!(b_none[0].data.get_complex_f32(1).0.is_nan());
        assert_eq!(b_none[0].data.get_complex_f32(2), (-999.0, 2.0));
        assert!(b_none[0].data.get_complex_f32(3).0.is_nan());
        assert!(!b_none[0].stats.all_nodata);
        assert!(!b_none[0].stats.no_nodata);
        assert_eq!(b_none[0].stats.min, 5.0);
        assert!((b_none[0].stats.max - (-999.0f32).hypot(2.0)).abs() < 1e-4);

        // Predictor::HorizontalInt
        let mut raw_p2 = Vec::new();
        for row in cf32_pairs.chunks_exact(2) {
            let mut prev = 0;
            for &(r, i) in row {
                let word = (u64::from(i.to_bits()) << 32) | u64::from(r.to_bits());
                let diff = word.wrapping_sub(prev);
                prev = word;
                raw_p2.extend(match bo {
                    ByteOrder::Little => diff.to_le_bytes(),
                    ByteOrder::Big => diff.to_be_bytes(),
                });
            }
        }
        let b_p2 = reconstruct_complex_float(
            &raw_p2,
            None,
            spec,
            false,
            Predictor::HorizontalInt,
            Some(-999.0),
        )
        .unwrap();
        assert_eq!(b_p2[0].data.get_complex_f32(0), (3.0, 4.0));
        assert!(b_p2[0].data.get_complex_f32(1).0.is_nan());
        assert_eq!(b_p2[0].data.get_complex_f32(2), (-999.0, 2.0));
        assert!(b_p2[0].data.get_complex_f32(3).0.is_nan());
    }

    // CFloat64: Predictor::None, Predictor::HorizontalInt (LE & BE), and Predictor::FloatingPoint
    let cf64_pairs: [(f64, f64); 4] = [
        (6.0, 8.0),           // amp 10.0
        (-999.0, -999.0),     // nodata
        (0.0, f64::NAN),      // nodata
        (-12.0, 5.0),         // amp 13.0
    ];
    for bo in [ByteOrder::Little, ByteOrder::Big] {
        let spec = ReconstructTileSpec {
            tile_w: 2,
            tile_h: 2,
            bands_in_tile: 1,
            byte_order: bo,
        };
        let raw_none: Vec<u8> = cf64_pairs
            .iter()
            .flat_map(|&(r, i)| match bo {
                ByteOrder::Little => [r.to_le_bytes(), i.to_le_bytes()].concat(),
                ByteOrder::Big => [r.to_be_bytes(), i.to_be_bytes()].concat(),
            })
            .collect();
        let b_none = reconstruct_complex_float(
            &raw_none,
            None,
            spec,
            true,
            Predictor::None,
            Some(-999.0),
        )
        .unwrap();
        assert_eq!(b_none[0].data.get_complex_f64(0), (6.0, 8.0));
        assert!(b_none[0].data.get_complex_f64(1).0.is_nan());
        assert!(b_none[0].data.get_complex_f64(2).0.is_nan());
        assert_eq!(b_none[0].data.get_complex_f64(3), (-12.0, 5.0));
        assert_eq!(b_none[0].stats.min, 10.0);
        assert_eq!(b_none[0].stats.max, 13.0);

        let mut raw_p2 = Vec::new();
        for row in cf64_pairs.chunks_exact(2) {
            let mut prev = 0;
            for &(r, i) in row {
                let word = (u128::from(i.to_bits()) << 64) | u128::from(r.to_bits());
                let diff = word.wrapping_sub(prev);
                prev = word;
                raw_p2.extend(match bo {
                    ByteOrder::Little => diff.to_le_bytes(),
                    ByteOrder::Big => diff.to_be_bytes(),
                });
            }
        }
        let b_p2 = reconstruct_complex_float(
            &raw_p2,
            None,
            spec,
            true,
            Predictor::HorizontalInt,
            Some(-999.0),
        )
        .unwrap();
        assert_eq!(b_p2[0].data.get_complex_f64(0), (6.0, 8.0));
        assert_eq!(b_p2[0].data.get_complex_f64(3), (-12.0, 5.0));
    }

    // CFloat32 Predictor::FloatingPoint roundtrip via encode_predictor3_f32 (stride = 2 * bands)
    let mut cf32_p3: Vec<u8> = cf32_pairs
        .iter()
        .flat_map(|&(r, i)| [r.to_le_bytes(), i.to_le_bytes()].concat())
        .collect();
    encode_predictor3_f32(&mut cf32_p3, 2, 2, 2).unwrap();
    let b_cf32_p3 = reconstruct_complex_float(
        &[],
        Some(&mut cf32_p3),
        ReconstructTileSpec {
            tile_w: 2,
            tile_h: 2,
            bands_in_tile: 1,
            byte_order: ByteOrder::Little,
        },
        false,
        Predictor::FloatingPoint,
        Some(-999.0),
    )
    .unwrap();
    assert_eq!(b_cf32_p3[0].data.get_complex_f32(0), (3.0, 4.0));
    assert!(b_cf32_p3[0].data.get_complex_f32(1).0.is_nan());
    assert_eq!(b_cf32_p3[0].data.get_complex_f32(2), (-999.0, 2.0));
    assert!(b_cf32_p3[0].data.get_complex_f32(3).0.is_nan());
}

#[test]
fn encode_and_reconstruct_predictor3_zero_dims_and_error_paths() {
    let mut empty: [u8; 0] = [];
    encode_predictor3_f32(&mut empty, 0, 4, 1).unwrap();
    encode_predictor3_f32(&mut empty, 4, 0, 3).unwrap();
    encode_predictor3_f64(&mut empty, 0, 2, 1).unwrap();
    encode_predictor3_f16(&mut empty, 2, 0, 1).unwrap();

    let mut short = [0u8; 7];
    assert!(matches!(
        encode_predictor3_f32(&mut short, 2, 2, 0),
        Err(CodecError::Unsupported(_))
    ));
    assert!(matches!(
        encode_predictor3_f64(&mut short, 2, 2, 0),
        Err(CodecError::Unsupported(_))
    ));
    assert!(matches!(
        encode_predictor3_f16(&mut short, 2, 2, 0),
        Err(CodecError::Unsupported(_))
    ));
    assert!(matches!(
        encode_predictor3_f32(&mut short, 2, 2, 1),
        Err(CodecError::SizeMismatch { expected: 16, got: 7 })
    ));
    assert!(matches!(
        encode_predictor3_f64(&mut short, 2, 2, 1),
        Err(CodecError::SizeMismatch { expected: 32, got: 7 })
    ));
    assert!(matches!(
        encode_predictor3_f16(&mut short, 2, 2, 1),
        Err(CodecError::SizeMismatch { expected: 8, got: 7 })
    ));

    assert!(matches!(
        reconstruct_predictor3(&mut short, 2, 2, 1, None),
        Err(CodecError::SizeMismatch { expected: 16, got: 7 })
    ));
    assert!(matches!(
        reconstruct_f16(&mut short, 2, 2, 1, ByteOrder::Little, Predictor::FloatingPoint, None),
        Err(CodecError::SizeMismatch { expected: 8, got: 7 })
    ));
    assert!(matches!(
        reconstruct_f64(&mut short, 2, 2, 1, ByteOrder::Little, Predictor::FloatingPoint, None),
        Err(CodecError::SizeMismatch { expected: 32, got: 7 })
    ));

    let spec = ReconstructTileSpec {
        tile_w: 2,
        tile_h: 2,
        bands_in_tile: 1,
        byte_order: ByteOrder::Little,
    };
    for is_f64 in [false, true] {
        assert!(matches!(
            reconstruct_complex_float(&short, None, spec, is_f64, Predictor::FloatingPoint, None),
            Err(CodecError::Unsupported(_))
        ));
        let exp = if is_f64 { 64 } else { 32 };
        assert!(matches!(
            reconstruct_complex_float(&[], Some(&mut short), spec, is_f64, Predictor::FloatingPoint, None),
            Err(CodecError::SizeMismatch { expected, got: 7 }) if expected == exp
        ));
        assert!(matches!(
            reconstruct_complex_float(&short, None, spec, is_f64, Predictor::HorizontalInt, None),
            Err(CodecError::SizeMismatch { expected, got: 7 }) if expected == exp
        ));
    }
}
