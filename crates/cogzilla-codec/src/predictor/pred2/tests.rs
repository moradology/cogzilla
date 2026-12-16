use super::*;
use crate::predictor::ReconstructTileSpec;
use crate::slab::BlockStats;

fn assert_stats_eq(got: BlockStats, exp: BlockStats, ctx: &str) {
    assert_eq!(got.all_nodata, exp.all_nodata, "all_nodata mismatch: {ctx}");
    assert_eq!(got.no_nodata, exp.no_nodata, "no_nodata mismatch: {ctx}");
    assert_eq!(got.min.to_bits(), exp.min.to_bits(), "min mismatch: {ctx}");
    assert_eq!(got.max.to_bits(), exp.max.to_bits(), "max mismatch: {ctx}");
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
        target[p * 3 + 2] = if p % 2 == 0 {
            f32::NAN
        } else {
            (p as f32) * 2.0
        };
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
        assert_stats_eq(
            bands[0].stats,
            BlockStats::ALL_NODATA,
            "pred2 band 0 all_nodata",
        );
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
    assert_stats_eq(
        b_nd[0].stats,
        BlockStats::ALL_NODATA,
        "pred2 1-band all_nodata",
    );

    // NaN nodata parameter is treated as "no finite nodata" (only NaN samples are nodata)
    let b_nan_nd =
        reconstruct_predictor2(&all_nd, w, h, 1, ByteOrder::Little, Some(f32::NAN)).unwrap();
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
    assert_stats_eq(
        b_all_nd[0].stats,
        BlockStats::ALL_NODATA,
        "u8 1-band all_nodata",
    );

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
        assert!(matches!(
            b16_bad[0].data,
            BandData::U16 { nodata: None, .. }
        ));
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
    assert_stats_eq(
        b16_be[1].stats,
        BlockStats::ALL_NODATA,
        "u16 BE band 1 all_nodata",
    );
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
    let b_i16 =
        reconstruct_i16(&enc_i16, 2, 2, 1, ByteOrder::Little, true, Some(-32768.0)).unwrap();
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
        (300_000, 400_000),  // p0 b0 -> amp 500_000
        (-999, 0),           // p0 b1 -> nodata
        (-600_000, 800_000), // p1 b0 -> amp 1_000_000
        (-999, -999),        // p1 b1 -> nodata (b1 all nodata)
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
        assert_stats_eq(
            bands[1].stats,
            BlockStats::ALL_NODATA,
            "cint32 band 1 all_nodata",
        );
    }
}

#[test]
fn encode_predictor2_le_wraps_across_the_full_128_bit_sample() {
    let mut buf = [u128::MAX.to_le_bytes(), 0u128.to_le_bytes()].concat();
    encode_predictor2_le(&mut buf, 2, 1, 1, 16).unwrap();
    assert_eq!(&buf[..16], &u128::MAX.to_le_bytes());
    assert_eq!(&buf[16..], &1u128.to_le_bytes());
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
        Err(CodecError::SizeMismatch {
            expected: 64,
            got: 7
        })
    ));
    assert!(matches!(
        encode_predictor2_le(&mut buf, 2, 2, 0, 2),
        Err(CodecError::Unsupported(_))
    ));
    assert!(matches!(
        encode_predictor2_le(&mut buf, 2, 2, 1, 2),
        Err(CodecError::SizeMismatch {
            expected: 8,
            got: 7
        })
    ));

    let spec = ReconstructTileSpec {
        tile_w: 2,
        tile_h: 2,
        bands_in_tile: 1,
        byte_order: ByteOrder::Little,
    };
    assert!(matches!(
        reconstruct_predictor2(&buf, 2, 2, 1, ByteOrder::Little, None),
        Err(CodecError::SizeMismatch {
            expected: 16,
            got: 7
        })
    ));
    assert!(matches!(
        reconstruct_u16(&buf, 2, 2, 1, ByteOrder::Little, true, None),
        Err(CodecError::SizeMismatch {
            expected: 8,
            got: 7
        })
    ));
    assert!(matches!(
        reconstruct_int64_exact(&buf, spec, true, true, None, None),
        Err(CodecError::SizeMismatch {
            expected: 32,
            got: 7
        })
    ));
    assert!(matches!(
        reconstruct_complex_int(&buf, spec, false, true, None),
        Err(CodecError::SizeMismatch {
            expected: 16,
            got: 7
        })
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
