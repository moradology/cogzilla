use super::*;
use crate::predictor::ReconstructTileSpec;
use crate::slab::BlockStats;

fn assert_stats_eq(got: BlockStats, exp: BlockStats, ctx: &str) {
    assert_eq!(got.all_nodata, exp.all_nodata, "all_nodata mismatch: {ctx}");
    assert_eq!(got.no_nodata, exp.no_nodata, "no_nodata mismatch: {ctx}");
    assert_eq!(got.min.to_bits(), exp.min.to_bits(), "min mismatch: {ctx}");
    assert_eq!(got.max.to_bits(), exp.max.to_bits(), "max mismatch: {ctx}");
}

fn scalar_pred2_f32_le(
    raw: &[u8],
    w: usize,
    h: usize,
    finite_nodata: Option<f32>,
) -> (Vec<f32>, BlockStats) {
    let mut dst = vec![0.0f32; w * h];
    let mut any_valid = false;
    let mut any_nodata = false;
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;
    for y in 0..h {
        let mut acc = 0u32;
        for x in 0..w {
            let off = (y * w + x) * 4;
            let delta = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            acc = acc.wrapping_add(delta);
            let (v, is_nd) = check_val(f32::from_bits(acc), finite_nodata);
            dst[y * w + x] = v;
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
    }
    (dst, finalize_stats(any_valid, any_nodata, min_val, max_val))
}

fn scalar_u16_pred2_row(src_u16: &[u8], w: usize, nd_u16: Option<u16>) -> (Vec<u16>, BlockStats) {
    let mut dst = vec![0u16; w];
    let mut acc = 0u16;
    let mut any_valid = false;
    let mut any_nodata = false;
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;
    for i in 0..w {
        let off = i * 2;
        acc = acc.wrapping_add(u16::from_le_bytes([src_u16[off], src_u16[off + 1]]));
        dst[i] = acc;
        if nd_u16 == Some(acc) {
            any_nodata = true;
        } else {
            any_valid = true;
            let vf = acc as f32;
            if vf < min_val {
                min_val = vf;
            }
            if vf > max_val {
                max_val = vf;
            }
        }
    }
    (dst, finalize_stats(any_valid, any_nodata, min_val, max_val))
}

fn scalar_u8_rgb3(
    src: &[u8],
    w: usize,
    h: usize,
    horizontal_diff: bool,
    nd_u8: Option<u8>,
) -> (Vec<u8>, [BlockStats; 3]) {
    let mut buf = src.to_vec();
    if horizontal_diff {
        for y in 0..h {
            let row = &mut buf[y * w * 3..(y + 1) * w * 3];
            let mut acc = [0u8; 3];
            for px in row.chunks_exact_mut(3) {
                for b in 0..3 {
                    acc[b] = acc[b].wrapping_add(px[b]);
                    px[b] = acc[b];
                }
            }
        }
    }
    let mut any_valid = [false; 3];
    let mut any_nodata = [false; 3];
    let mut min_u8 = [255u8; 3];
    let mut max_u8 = [0u8; 3];
    for px in buf.chunks_exact(3) {
        for b in 0..3 {
            if nd_u8 == Some(px[b]) {
                any_nodata[b] = true;
            } else {
                any_valid[b] = true;
                min_u8[b] = min_u8[b].min(px[b]);
                max_u8[b] = max_u8[b].max(px[b]);
            }
        }
    }
    let stats = std::array::from_fn(|b| {
        finalize_stats(
            any_valid[b],
            any_nodata[b],
            if any_valid[b] { min_u8[b] as f32 } else { f32::INFINITY },
            if any_valid[b] { max_u8[b] as f32 } else { f32::NEG_INFINITY },
        )
    });
    (buf, stats)
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_forward_diff_kernels_match_scalar_across_lengths_and_tails() {
    for len in [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 65] {
        let input: Vec<u8> = (0..len)
            .map(|i| ((i.wrapping_mul(67) ^ (i >> 2) ^ 0xA5) & 0xFF) as u8)
            .collect();
        let mut scalar = input.clone();
        let mut simd = input;
        diff_backward_scalar::<u8, 1>(&mut scalar, 1);
        // SAFETY: NEON is mandatory on `aarch64`.
        unsafe { diff_stride1_simd::<1>(&mut simd) };
        assert_eq!(simd, scalar, "diff_stride1_simd::<1> neon len={len}");
    }

    for w in [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 65] {
        let input: Vec<u8> = (0..w * 3)
            .map(|i| ((i.wrapping_mul(41) ^ (i >> 1) ^ 0x3C) & 0xFF) as u8)
            .collect();
        let mut scalar = input.clone();
        let mut simd = input;
        diff_backward_scalar::<u8, 1>(&mut scalar, 3);
        // SAFETY: NEON is mandatory on `aarch64`.
        unsafe { diff_u8_stride3_neon(&mut simd) };
        assert_eq!(simd, scalar, "diff_u8_stride3_neon w={w}");
    }

    for samples in [0usize, 1, 7, 8, 9, 15, 16, 17, 33] {
        let input: Vec<u8> = (0..samples)
            .flat_map(|i| ((i.wrapping_mul(997) ^ (i << 5)) as u16).to_le_bytes())
            .collect();
        let mut scalar = input.clone();
        let mut simd = input;
        diff_backward_scalar::<u16, 2>(&mut scalar, 1);
        // SAFETY: NEON is mandatory on `aarch64`.
        unsafe { diff_stride1_simd::<2>(&mut simd) };
        assert_eq!(simd, scalar, "diff_stride1_simd::<2> neon samples={samples}");
    }

    for samples in [0usize, 1, 3, 4, 5, 8, 9, 17] {
        let input: Vec<u8> = (0..samples)
            .flat_map(|i| ((i as u32).wrapping_mul(2654435761)).to_le_bytes())
            .collect();
        let mut scalar = input.clone();
        let mut simd = input;
        diff_backward_scalar::<u32, 4>(&mut scalar, 1);
        // SAFETY: NEON is mandatory on `aarch64`.
        unsafe { diff_stride1_simd::<4>(&mut simd) };
        assert_eq!(simd, scalar, "diff_stride1_simd::<4> neon samples={samples}");
    }

    for samples in [0usize, 1, 2, 3, 4, 5, 9] {
        let input: Vec<u8> = (0..samples)
            .flat_map(|i| ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).to_le_bytes())
            .collect();
        let mut scalar = input.clone();
        let mut simd = input;
        diff_backward_scalar::<u64, 8>(&mut scalar, 1);
        // SAFETY: NEON is mandatory on `aarch64`.
        unsafe { diff_stride1_simd::<8>(&mut simd) };
        assert_eq!(simd, scalar, "diff_stride1_simd::<8> neon samples={samples}");
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_forward_diff_kernels_match_scalar_across_lengths_and_tails() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    for len in [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 65] {
        let input: Vec<u8> = (0..len)
            .map(|i| ((i.wrapping_mul(67) ^ (i >> 2) ^ 0xA5) & 0xFF) as u8)
            .collect();
        let mut scalar = input.clone();
        let mut simd = input;
        diff_backward_scalar::<u8, 1>(&mut scalar, 1);
        // SAFETY: AVX2 availability verified above.
        unsafe { diff_stride1_simd::<1>(&mut simd) };
        assert_eq!(simd, scalar, "diff_stride1_simd::<1> avx2 len={len}");
    }

    for w in [0usize, 1, 2, 5, 6, 15, 16, 17, 33] {
        let input: Vec<u8> = (0..w * 3)
            .map(|i| ((i.wrapping_mul(41) ^ (i >> 1) ^ 0x3C) & 0xFF) as u8)
            .collect();
        let mut scalar = input.clone();
        let mut simd = input;
        diff_backward_scalar::<u8, 1>(&mut scalar, 3);
        // SAFETY: AVX2 availability verified above.
        unsafe { diff_u8_stride3_avx2(&mut simd) };
        assert_eq!(simd, scalar, "diff_u8_stride3_avx2 w={w}");
    }

    for samples in [0usize, 1, 7, 8, 9, 15, 16, 17, 33] {
        let input: Vec<u8> = (0..samples)
            .flat_map(|i| ((i.wrapping_mul(997) ^ (i << 5)) as u16).to_le_bytes())
            .collect();
        let mut scalar = input.clone();
        let mut simd = input;
        diff_backward_scalar::<u16, 2>(&mut scalar, 1);
        // SAFETY: AVX2 availability verified above.
        unsafe { diff_stride1_simd::<2>(&mut simd) };
        assert_eq!(simd, scalar, "diff_stride1_simd::<2> avx2 samples={samples}");
    }

    for samples in [0usize, 1, 3, 4, 5, 8, 9, 17] {
        let input: Vec<u8> = (0..samples)
            .flat_map(|i| ((i as u32).wrapping_mul(2654435761)).to_le_bytes())
            .collect();
        let mut scalar = input.clone();
        let mut simd = input;
        diff_backward_scalar::<u32, 4>(&mut scalar, 1);
        // SAFETY: AVX2 availability verified above.
        unsafe { diff_stride1_simd::<4>(&mut simd) };
        assert_eq!(simd, scalar, "diff_stride1_simd::<4> avx2 samples={samples}");
    }

    for samples in [0usize, 1, 2, 3, 4, 5, 9] {
        let input: Vec<u8> = (0..samples)
            .flat_map(|i| ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).to_le_bytes())
            .collect();
        let mut scalar = input.clone();
        let mut simd = input;
        diff_backward_scalar::<u64, 8>(&mut scalar, 1);
        // SAFETY: AVX2 availability verified above.
        unsafe { diff_stride1_simd::<8>(&mut simd) };
        assert_eq!(simd, scalar, "diff_stride1_simd::<8> avx2 samples={samples}");
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[test]
fn simd_reconstruct_kernels_match_scalar_across_widths_and_nodata() {
    #[cfg(target_arch = "x86_64")]
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }

    // 1. f32 Predictor 2 LE SIMD kernel vs scalar
    for &w in &[1u32, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33] {
        let h = 3u32;
        let pixels = (w * h) as usize;
        let vals: Vec<f32> = (0..pixels)
            .map(|i| match i % 11 {
                0 => -9999.0,
                3 => f32::NAN,
                5 => f32::INFINITY,
                7 => f32::NEG_INFINITY,
                9 => -0.0,
                _ => (i as f32) * 0.75 - 20.5,
            })
            .collect();
        let mut raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        encode_predictor2_le(&mut raw, w, h, 1, 4).unwrap();

        for nd in [None, Some(-9999.0f32), Some(0.0f32)] {
            let (exp_dst, exp_stats) = scalar_pred2_f32_le(&raw, w as usize, h as usize, nd);
            let mut got_dst = vec![0.0f32; pixels];
            // SAFETY: Target SIMD verified above; buffer sizes match `w * h`.
            let got_stats = unsafe {
                reconstruct_predictor2_le_simd(&raw, w, h, &mut got_dst, nd)
            };
            for p in 0..pixels {
                if exp_dst[p].is_nan() {
                    assert!(got_dst[p].is_nan(), "f32 SIMD NaN w={w} nd={nd:?} p={p}");
                } else {
                    assert_eq!(
                        got_dst[p].to_bits(),
                        exp_dst[p].to_bits(),
                        "f32 SIMD bits w={w} nd={nd:?} p={p}"
                    );
                }
            }
            assert_stats_eq(got_stats, exp_stats, &format!("f32 SIMD w={w} nd={nd:?}"));
        }
    }

    // 2. u16 Predictor 2 LE row SIMD kernel vs scalar (including wrapping & all-nodata)
    for &w in &[1usize, 7, 8, 9, 15, 16, 17, 33] {
        let vals: Vec<u16> = (0..w)
            .map(|i| match i % 7 {
                0 => 0,
                3 => u16::MAX,
                _ => (i.wrapping_mul(4093) & 0xFFFF) as u16,
            })
            .collect();
        let mut raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        encode_predictor2_le(&mut raw, w as u32, 1, 1, 2).unwrap();

        for nd in [None, Some(0u16), Some(u16::MAX)] {
            let (exp_dst, exp_stats) = scalar_u16_pred2_row(&raw, w, nd);
            let mut got_dst = vec![0u16; w];
            let mut av = false;
            let mut an = false;
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            // SAFETY: Target SIMD verified above; `raw.len() == w * 2`.
            unsafe {
                u16_pred2_row_simd(&raw, &mut got_dst, nd, &mut av, &mut an, &mut mn, &mut mx);
            }
            assert_eq!(got_dst, exp_dst, "u16 SIMD w={w} nd={nd:?}");
            assert_stats_eq(
                finalize_stats(av, an, mn, mx),
                exp_stats,
                &format!("u16 SIMD w={w} nd={nd:?}"),
            );
        }
    }

    // 3. RGB3 u8 SIMD kernel vs scalar with mixed per-band nodata states
    for &w in &[1usize, 3, 4, 5, 15, 16, 17, 33] {
        let h = 2usize;
        // Band 0: all nodata (255), Band 1: mixed (some 255, some valid), Band 2: all valid
        let mut orig = vec![0u8; w * h * 3];
        for p in 0..w * h {
            orig[p * 3] = 255;
            orig[p * 3 + 1] = if p % 3 == 0 { 255 } else { ((p * 17) % 250) as u8 };
            orig[p * 3 + 2] = ((p * 29 + 5) % 250) as u8;
        }
        for horiz in [false, true] {
            let mut raw = orig.clone();
            if horiz {
                encode_predictor2_le(&mut raw, w as u32, h as u32, 3, 1).unwrap();
            }
            for nd in [None, Some(255u8)] {
                let (exp_buf, exp_stats) = scalar_u8_rgb3(&raw, w, h, horiz, nd);
                let mut got_buf = raw.clone();
                let mut av = [false; 3];
                let mut an = [false; 3];
                let mut mn = [255u8; 3];
                let mut mx = [0u8; 3];
                let mut stats = Rgb3U8Stats {
                    any_valid: &mut av,
                    any_nodata: &mut an,
                    min_u8: &mut mn,
                    max_u8: &mut mx,
                };
                // SAFETY: Target SIMD verified above; `got_buf.len() == w * h * 3`.
                unsafe {
                    reconstruct_u8_rgb3_simd(&mut got_buf, w, h, horiz, nd, &mut stats);
                }
                assert_eq!(got_buf, exp_buf, "rgb3 SIMD w={w} horiz={horiz} nd={nd:?}");
                for b in 0..3 {
                    let got_st = finalize_stats(
                        av[b],
                        an[b],
                        if av[b] { mn[b] as f32 } else { f32::INFINITY },
                        if av[b] { mx[b] as f32 } else { f32::NEG_INFINITY },
                    );
                    assert_stats_eq(
                        got_st,
                        exp_stats[b],
                        &format!("rgb3 SIMD stats w={w} horiz={horiz} nd={nd:?} b={b}"),
                    );
                }
            }
        }
    }
}

#[test]
fn reconstruct_predictor2_handles_le_be_special_floats_nodata_and_all_nodata() {
    let w = 9u32;
    let h = 2u32;
    let pixels = (w * h) as usize;
    // Band 0: all nodata (-9999.0); Band 1: special floats + valid; Band 2: NaN + valid
    let mut target = vec![0.0f32; pixels * 3];
    for p in 0..pixels {
        target[p * 3] = -9999.0;
        target[p * 3 + 1] = match p {
            0 => -0.0,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => f32::from_bits(1),
            4 => -9999.0,
            _ => (p as f32) * 1.5 - 5.0,
        };
        target[p * 3 + 2] = if p % 2 == 0 { f32::NAN } else { (p as f32) * 2.0 };
    }

    let mut delta_u32: Vec<u32> = target.iter().map(|v| v.to_bits()).collect();
    for row in delta_u32.chunks_exact_mut((w as usize) * 3) {
        for i in (3..row.len()).rev() {
            row[i] = row[i].wrapping_sub(row[i - 3]);
        }
    }

    for bo in [ByteOrder::Little, ByteOrder::Big] {
        let raw: Vec<u8> = delta_u32
            .iter()
            .flat_map(|v| match bo {
                ByteOrder::Little => v.to_le_bytes(),
                ByteOrder::Big => v.to_be_bytes(),
            })
            .collect();

        let bands = reconstruct_predictor2(&raw, w, h, 3, bo, Some(-9999.0)).unwrap();
        assert_eq!(bands.len(), 3);
        assert_stats_eq(bands[0].stats, BlockStats::ALL_NODATA, "pred2 band 0 all_nodata");
        assert!(bands[0].data.get_f32(0).is_nan());

        assert!(!bands[1].stats.all_nodata);
        assert!(!bands[1].stats.no_nodata);
        assert_eq!(bands[1].stats.min, f32::NEG_INFINITY);
        assert_eq!(bands[1].stats.max, f32::INFINITY);
        assert_eq!(bands[1].data.get_f32(0).to_bits(), (-0.0f32).to_bits());
        assert_eq!(bands[1].data.get_f32(3).to_bits(), 1u32);
        assert!(bands[1].data.get_f32(4).is_nan());

        assert!(!bands[2].stats.all_nodata);
        assert!(!bands[2].stats.no_nodata);
        assert_eq!(bands[2].stats.min, 2.0);
        assert_eq!(bands[2].stats.max, 34.0);
    }

    // Single-band all-nodata tile (exercises SIMD path on LE)
    let mut all_nd: Vec<u8> = vec![-9999.0f32; pixels]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    encode_predictor2_le(&mut all_nd, w, h, 1, 4).unwrap();
    let b_nd = reconstruct_predictor2(&all_nd, w, h, 1, ByteOrder::Little, Some(-9999.0)).unwrap();
    assert_stats_eq(b_nd[0].stats, BlockStats::ALL_NODATA, "pred2 1-band all_nodata");

    // NaN nodata parameter is treated as "no finite nodata" (only NaN samples are nodata)
    let b_nan_nd = reconstruct_predictor2(&all_nd, w, h, 1, ByteOrder::Little, Some(f32::NAN)).unwrap();
    assert!(!b_nan_nd[0].stats.all_nodata);
    assert!(b_nan_nd[0].stats.no_nodata);
    assert_eq!(b_nan_nd[0].stats.min, -9999.0);
    assert_eq!(b_nan_nd[0].stats.max, -9999.0);
}

#[test]
fn reconstruct_u8_and_u16_ignore_non_integer_or_out_of_range_nodata_and_compute_stats() {
    // u8: 1-band and 4-band with out-of-range / fractional nodata
    let raw_u8 = vec![0u8, 10, 200, 255, 1, 2, 3, 4];
    for bad_nd in [Some(-1.0f32), Some(256.0), Some(1.5), Some(f32::NAN)] {
        let b1 = reconstruct_u8(&raw_u8, 4, 2, 1, false, bad_nd).unwrap();
        assert!(matches!(b1[0].data, BandData::U8 { nodata: None, .. }));
        assert!(b1[0].stats.no_nodata);
        assert_eq!(b1[0].stats.min, 0.0);
        assert_eq!(b1[0].stats.max, 255.0);
    }

    // u8 1-band all-nodata
    let all_zero = vec![0u8; 20];
    let b_all_nd = reconstruct_u8(&all_zero, 10, 2, 1, true, Some(0.0)).unwrap();
    assert_stats_eq(b_all_nd[0].stats, BlockStats::ALL_NODATA, "u8 1-band all_nodata");

    // u16: 1-band LE Predictor 1 fast path with nodata & all-nodata
    let vals_u16: [u16; 6] = [0, 500, 65535, 0, 1234, 42];
    let raw_u16: Vec<u8> = vals_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b16 = reconstruct_u16(&raw_u16, 3, 2, 1, ByteOrder::Little, false, Some(0.0)).unwrap();
    assert!(!b16[0].stats.all_nodata);
    assert!(!b16[0].stats.no_nodata);
    assert_eq!(b16[0].stats.min, 42.0);
    assert_eq!(b16[0].stats.max, 65535.0);

    for bad_nd in [Some(-1.0f32), Some(65536.0), Some(12.25), Some(f32::NAN)] {
        let b16_bad = reconstruct_u16(&raw_u16, 3, 2, 1, ByteOrder::Little, false, bad_nd).unwrap();
        assert!(matches!(b16_bad[0].data, BandData::U16 { nodata: None, .. }));
        assert!(b16_bad[0].stats.no_nodata);
        assert_eq!(b16_bad[0].stats.min, 0.0);
        assert_eq!(b16_bad[0].stats.max, 65535.0);
    }

    // u16 2-band Big-Endian with wrapping horizontal diff and independent band stats
    let b0_vals: [u16; 4] = [65530, 5, 10, 65535];
    let b1_vals: [u16; 4] = [0, 0, 0, 0];
    let mut raw_be = Vec::new();
    for y in 0..2 {
        let mut prev = [0u16; 2];
        for x in 0..2 {
            let p = y * 2 + x;
            for (b, val) in [b0_vals[p], b1_vals[p]].into_iter().enumerate() {
                let d = val.wrapping_sub(prev[b]);
                raw_be.extend_from_slice(&d.to_be_bytes());
                prev[b] = val;
            }
        }
    }
    let b16_be = reconstruct_u16(&raw_be, 2, 2, 2, ByteOrder::Big, true, Some(0.0)).unwrap();
    assert!(b16_be[0].stats.no_nodata);
    assert_eq!(b16_be[0].stats.min, 5.0);
    assert_eq!(b16_be[0].stats.max, 65535.0);
    assert_stats_eq(b16_be[1].stats, BlockStats::ALL_NODATA, "u16 BE band 1 all_nodata");
}

#[test]
fn reconstruct_i8_i16_int32_int64_wrapping_le_be_and_nodata() {
    // i8 wrapping across i8::MAX -> i8::MIN with nodata = -128
    let i8_vals: [i8; 6] = [120, -128, 127, -128, -50, 50];
    let mut enc_i8: Vec<u8> = i8_vals.iter().map(|&v| v as u8).collect();
    encode_predictor2_le(&mut enc_i8, 3, 2, 1, 1).unwrap();
    let b_i8 = reconstruct_i8(&enc_i8, 3, 2, 1, true, Some(-128.0)).unwrap();
    assert_eq!(b_i8[0].data.get_f32(0), 120.0);
    assert!(b_i8[0].data.get_f32(1).is_nan());
    assert_eq!(b_i8[0].data.get_f32(2), 127.0);
    assert!(b_i8[0].data.get_f32(3).is_nan());
    assert_eq!(b_i8[0].data.get_f32(4), -50.0);
    assert_eq!(b_i8[0].data.get_f32(5), 50.0);
    assert_eq!(b_i8[0].stats.min, -50.0);
    assert_eq!(b_i8[0].stats.max, 127.0);
    assert!(!b_i8[0].stats.no_nodata);

    // i16 wrapping across i16::MIN/MAX with nodata = -32768
    let i16_vals: [i16; 4] = [32760, -32768, -100, 32767];
    let mut enc_i16: Vec<u8> = i16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    encode_predictor2_le(&mut enc_i16, 2, 2, 1, 2).unwrap();
    let b_i16 = reconstruct_i16(&enc_i16, 2, 2, 1, ByteOrder::Little, true, Some(-32768.0)).unwrap();
    assert_eq!(b_i16[0].data.get_f32(0), 32760.0);
    assert!(b_i16[0].data.get_f32(1).is_nan());
    assert_eq!(b_i16[0].data.get_f32(2), -100.0);
    assert_eq!(b_i16[0].data.get_f32(3), 32767.0);
    assert_eq!(b_i16[0].stats.min, -100.0);
    assert_eq!(b_i16[0].stats.max, 32767.0);

    // int32 signed & unsigned with nodata
    let i32_vals: [i32; 4] = [i32::MAX, i32::MIN, -9999, 42];
    let mut enc_i32: Vec<u8> = i32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    encode_predictor2_le(&mut enc_i32, 2, 2, 1, 4).unwrap();
    let spec = ReconstructTileSpec {
        tile_w: 2,
        tile_h: 2,
        bands_in_tile: 1,
        byte_order: ByteOrder::Little,
    };
    let b_i32 = reconstruct_int32(&enc_i32, spec, true, true, Some(-9999.0)).unwrap();
    assert_eq!(b_i32[0].data.get_f64(0), f64::from(i32::MAX));
    assert_eq!(b_i32[0].data.get_f64(1), f64::from(i32::MIN));
    assert!(b_i32[0].data.get_f64(2).is_nan());
    assert_eq!(b_i32[0].data.get_f64(3), 42.0);
    assert!(!b_i32[0].stats.no_nodata);

    // int64 Big-Endian horizontal diff & all-nodata stats
    let u64_vals: [u64; 4] = [u64::MAX - 5, 10, 0, u64::MAX];
    let mut raw_u64_be = Vec::new();
    for y in 0..2 {
        let v0 = u64_vals[y * 2];
        let v1 = u64_vals[y * 2 + 1];
        raw_u64_be.extend_from_slice(&v0.to_be_bytes());
        raw_u64_be.extend_from_slice(&v1.wrapping_sub(v0).to_be_bytes());
    }
    let spec_be = ReconstructTileSpec {
        tile_w: 2,
        tile_h: 2,
        bands_in_tile: 1,
        byte_order: ByteOrder::Big,
    };
    let b_u64 = reconstruct_int64_exact(&raw_u64_be, spec_be, false, true, None, Some(0)).unwrap();
    assert_eq!(b_u64[0].data.get_u64(0), Some(u64::MAX - 5));
    assert_eq!(b_u64[0].data.get_u64(1), Some(10));
    assert_eq!(b_u64[0].data.get_u64(2), None);
    assert_eq!(b_u64[0].data.get_u64(3), Some(u64::MAX));
    assert!(!b_u64[0].stats.all_nodata);
    assert!(!b_u64[0].stats.no_nodata);

    // All-nodata i64 tile
    let nd_i64 = -42i64;
    let raw_all_nd: Vec<u8> = [nd_i64; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
    let b_i64_nd = reconstruct_int64(&raw_all_nd, spec, true, false, Some(nd_i64 as f64)).unwrap();
    assert_stats_eq(b_i64_nd[0].stats, BlockStats::ALL_NODATA, "i64 all_nodata");
}

#[test]
fn reconstruct_complex_int_cint16_and_cint32_nodata_and_amplitude_stats() {
    // CInt16: (3, 4) -> amp 5.0; (-99, 0) -> nodata; (-99, -99) -> nodata; (-99, 1) -> valid (amp hypot(-99, 1))
    let pairs_16: [(i16, i16); 4] = [(3, 4), (-99, 0), (-99, -99), (-99, 1)];
    for bo in [ByteOrder::Little, ByteOrder::Big] {
        for horiz in [false, true] {
            let mut raw = Vec::new();
            for row in pairs_16.chunks_exact(2) {
                let mut prev = 0;
                for &(r, i) in row {
                    let word = (u32::from(i as u16) << 16) | u32::from(r as u16);
                    let diff = word.wrapping_sub(prev);
                    prev = word;
                    raw.extend(match (bo, horiz) {
                        (ByteOrder::Little, true) => diff.to_le_bytes(),
                        (ByteOrder::Big, true) => diff.to_be_bytes(),
                        (ByteOrder::Little, false) => word.to_le_bytes(),
                        (ByteOrder::Big, false) => word.rotate_left(16).to_be_bytes(),
                    });
                }
            }
            let spec = ReconstructTileSpec {
                tile_w: 2,
                tile_h: 2,
                bands_in_tile: 1,
                byte_order: bo,
            };
            let bands = reconstruct_complex_int(&raw, spec, false, horiz, Some(-99.0)).unwrap();
            assert_eq!(bands[0].data.get_complex_f32(0), (3.0, 4.0));
            assert!(bands[0].data.get_complex_f32(1).0.is_nan());
            assert!(bands[0].data.get_complex_f32(2).0.is_nan());
            assert_eq!(bands[0].data.get_complex_f32(3), (-99.0, 1.0));
            assert!(!bands[0].stats.all_nodata);
            assert!(!bands[0].stats.no_nodata);
            assert_eq!(bands[0].stats.min, 5.0);
            assert!((bands[0].stats.max - (-99.0f32).hypot(1.0)).abs() < 1e-4);
        }
    }

    // CInt32: 2-band LE/BE horizontal diff with large 32-bit values
    let pairs_32: [(i32, i32); 4] = [
        (300_000, 400_000),   // p0 b0 -> amp 500_000
        (-999, 0),            // p0 b1 -> nodata
        (-600_000, 800_000),  // p1 b0 -> amp 1_000_000
        (-999, -999),         // p1 b1 -> nodata (b1 all nodata)
    ];
    for bo in [ByteOrder::Little, ByteOrder::Big] {
        let mut raw = Vec::new();
        let mut prev = [0; 2];
        for (idx, &(r, i)) in pairs_32.iter().enumerate() {
            let word = (u64::from(i as u32) << 32) | u64::from(r as u32);
            let band = idx % 2;
            let diff = word.wrapping_sub(prev[band]);
            prev[band] = word;
            raw.extend(match bo {
                ByteOrder::Little => diff.to_le_bytes(),
                ByteOrder::Big => diff.to_be_bytes(),
            });
        }
        let spec = ReconstructTileSpec {
            tile_w: 2,
            tile_h: 1,
            bands_in_tile: 2,
            byte_order: bo,
        };
        let bands = reconstruct_complex_int(&raw, spec, true, true, Some(-999.0)).unwrap();
        assert_eq!(bands.len(), 2);
        assert_eq!(bands[0].data.get_complex_f64(0), (300_000.0, 400_000.0));
        assert_eq!(bands[0].data.get_complex_f64(1), (-600_000.0, 800_000.0));
        assert!(bands[0].stats.no_nodata);
        assert_eq!(bands[0].stats.min, 500_000.0);
        assert_eq!(bands[0].stats.max, 1_000_000.0);
        assert_stats_eq(bands[1].stats, BlockStats::ALL_NODATA, "cint32 band 1 all_nodata");
    }
}

#[test]
fn encode_predictor2_le_zero_dims_and_error_paths() {
    let mut empty: [u8; 0] = [];
    encode_predictor2_le(&mut empty, 0, 4, 1, 1).unwrap();
    encode_predictor2_le(&mut empty, 4, 0, 3, 2).unwrap();

    let mut buf = [0u8; 7];
    assert!(matches!(
        encode_predictor2_le(&mut buf, 2, 2, 1, 3),
        Err(CodecError::Unsupported(_))
    ));
    assert!(matches!(
        encode_predictor2_le(&mut buf, 2, 2, 1, 16),
        Err(CodecError::Unsupported(_))
    ));
    assert!(matches!(
        encode_predictor2_le(&mut buf, 2, 2, 0, 2),
        Err(CodecError::Unsupported(_))
    ));
    assert!(matches!(
        encode_predictor2_le(&mut buf, 2, 2, 1, 2),
        Err(CodecError::SizeMismatch { expected: 8, got: 7 })
    ));

    let spec = ReconstructTileSpec {
        tile_w: 2,
        tile_h: 2,
        bands_in_tile: 1,
        byte_order: ByteOrder::Little,
    };
    assert!(matches!(
        reconstruct_predictor2(&buf, 2, 2, 1, ByteOrder::Little, None),
        Err(CodecError::SizeMismatch { expected: 16, got: 7 })
    ));
    assert!(matches!(
        reconstruct_u16(&buf, 2, 2, 1, ByteOrder::Little, true, None),
        Err(CodecError::SizeMismatch { expected: 8, got: 7 })
    ));
    assert!(matches!(
        reconstruct_int64_exact(&buf, spec, true, true, None, None),
        Err(CodecError::SizeMismatch { expected: 32, got: 7 })
    ));
    assert!(matches!(
        reconstruct_complex_int(&buf, spec, false, true, None),
        Err(CodecError::SizeMismatch { expected: 16, got: 7 })
    ));
}

#[test]
fn predictor2_and_predictor3_preserve_extrema_across_signaling_nan() {
    let snan = f32::from_bits(0x7f80_0001);
    let p2_vals = [-9.0f32, 1.0, 2.0, 3.0, snan, 4.0, 5.0, 6.0];
    let mut p2_raw: Vec<u8> = p2_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    encode_predictor2_le(&mut p2_raw, 8, 1, 1, 4).unwrap();
    let bands = reconstruct_predictor2(&p2_raw, 8, 1, 1, ByteOrder::Little, None).unwrap();
    assert_eq!(bands[0].stats.min, -9.0);
    assert_eq!(bands[0].stats.max, 6.0);
    assert!(!bands[0].stats.no_nodata);
    assert!(!bands[0].stats.all_nodata);

    let mut p3_vals = [1.0f32; 16];
    p3_vals[0] = -9.0;
    p3_vals[4] = snan;
    p3_vals[15] = 12.0;
    let mut p3_raw: Vec<u8> = p3_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    super::super::pred3::encode_predictor3_f32(&mut p3_raw, 16, 1, 1).unwrap();
    let bands3 = super::super::pred3::reconstruct_predictor3(&mut p3_raw, 16, 1, 1, None).unwrap();
    assert_eq!(bands3[0].stats.min, -9.0);
    assert_eq!(bands3[0].stats.max, 12.0);
    assert!(!bands3[0].stats.no_nodata);
    assert!(!bands3[0].stats.all_nodata);
}
