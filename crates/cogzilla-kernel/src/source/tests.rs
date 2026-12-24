use super::*;
use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};

#[cfg(feature = "expr-vm")]
#[test]
fn band_math_blocks_read_as_one_band() {
    let block = |vals: &[f32]| {
        let mut slab = AlignedF32Slab::new_uninit(vals.len());
        slab.as_mut_slice().copy_from_slice(vals);
        DecodedBand {
            width: 2,
            height: 2,
            data: BandData::F32(slab),
            stats: BlockStats {
                all_nodata: false,
                no_nodata: false,
                min: 0.0,
                max: 0.0,
            },
        }
    };
    let (a, b) = (
        block(&[1.0, 2.0, f32::NAN, 4.0]),
        block(&[10.0, 20.0, 30.0, 40.0]),
    );
    let prog = crate::expr_vm::Program::compile("b1*2+b2").unwrap();
    let (ar, br) = ([Some(&a), None], [Some(&b), None]);
    let out = band_math_blocks(
        &prog,
        &[(&ar[..], None, None), (&br[..], None, Some((0.5, 1.0)))],
    );
    // b2 is unscaled first; a pixel missing in b1 is missing; a block missing in both stays so.
    let first = out[0].as_ref().unwrap();
    let BandData::F32(slab) = &first.data else {
        panic!("f32")
    };
    let v = slab.as_slice();
    assert_eq!((v[0], v[1], v[3]), (8.0, 15.0, 29.0));
    assert!(v[2].is_nan());
    assert!(!first.stats.all_nodata && !first.stats.no_nodata);
    assert!(out[1].is_none());
    // A request nodata masks the input's matching pixels.
    let out = band_math_blocks(&prog, &[(&ar[..], Some(2.0), None), (&br[..], None, None)]);
    let BandData::F32(slab) = &out[0].as_ref().unwrap().data else {
        panic!("f32")
    };
    assert!(slab.as_slice()[1].is_nan());
    // Arithmetic with no value to give over bands that have one is a number, as numpy's
    // `nan_to_num` makes it (0/0 and the root of a negative are 0); a missing band is not.
    for expr in ["(b1-1)/(b1-1)", "sqrt(1-b1)+1"] {
        let prog = crate::expr_vm::Program::compile(expr).unwrap();
        let out = band_math_blocks(&prog, &[(&ar[..], None, None)]);
        let BandData::F32(slab) = &out[0].as_ref().unwrap().data else {
            panic!("f32")
        };
        let v = slab.as_slice();
        assert_eq!(
            (v[0], v[1]),
            if expr.starts_with("sqrt") {
                (1.0, 0.0)
            } else {
                (0.0, 1.0)
            },
            "{expr}"
        );
        assert!(v[2].is_nan(), "{expr}");
    }
}

#[test]
fn band_source_scale_offset_applies_consistently_and_disables_raw_fastpaths() {
    let mut slab = AlignedF32Slab::new_uninit(4);
    slab.as_mut_slice()
        .copy_from_slice(&[100.0, 200.0, f32::NAN, 400.0]);
    let band = DecodedBand {
        width: 2,
        height: 2,
        data: BandData::F32(slab),
        stats: BlockStats {
            all_nodata: false,
            no_nodata: false,
            min: 100.0,
            max: 400.0,
        },
    };
    let blocks = [Some(&band)];
    let src = BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &blocks).with_scale_offset(0.01, -0.5);
    assert!(!src.no_nodata());
    assert!(src.single_block_flat().is_none());
    assert!((src.sample_checked(0, 0) - 0.5).abs() < 1e-6);
    assert!((src.sample_inbounds(1, 0) - 1.5).abs() < 1e-6);
    assert!(src.sample_checked(0, 1).is_nan());
    let (a, b, c, d) = src.sample_quad_inbounds(0, 0);
    assert!((a - 0.5).abs() < 1e-6);
    assert!((b - 1.5).abs() < 1e-6);
    assert!(c.is_nan());
    assert!((d - 3.5).abs() < 1e-6);

    // Identity scale/offset (1.0, 0.0) must remain a no-op so fast paths stay active.
    let src_id = BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &blocks).with_scale_offset(1.0, 0.0);
    assert!(src_id.scale_offset.is_none());
    assert!(src_id.single_block_flat().is_some());

    // Clean (`no_nodata == true`) U8/U16/RgbU8 blocks with GDAL_NODATA metadata (e.g. Some(0))
    // must still unlock single_block_* SIMD fast paths!
    let u16_band = DecodedBand {
        width: 2,
        height: 2,
        data: BandData::U16 {
            data: vec![10u16, 20, 30, 40].into_boxed_slice(),
            nodata: Some(0),
        },
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 10.0,
            max: 40.0,
        },
    };
    let u16_blocks = [Some(&u16_band)];
    let src_u16 = BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &u16_blocks);
    assert!(src_u16.single_block_u16().is_some());

    // nodata_override must disable single_block_flat and apply in sample_quad_inbounds.
    let src_nd = BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &blocks).with_nodata_override(Some(200.0));
    assert!(src_nd.single_block_flat().is_none());
    let (a, b, c, d) = src_nd.sample_quad_inbounds(0, 0);
    assert_eq!(a, 100.0);
    assert!(b.is_nan());
    assert!(c.is_nan());
    assert_eq!(d, 400.0);
}

#[test]
fn single_block_fast_paths_require_small_local_bases() {
    // Allocate enough strided storage for a 2x2 edge block with tile_w up to 256.
    let mut slab = AlignedF32Slab::new_uninit(256 * 2);
    slab.as_mut_slice().fill(1.0);
    let band = DecodedBand {
        width: 2,
        height: 2,
        data: BandData::F32(slab),
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 1.0,
            max: 1.0,
        },
    };
    let blocks = [Some(&band)];
    // base_col = 263_173 * 255 = 67_109_115 > 2^24, not exactly representable in f32.
    let src_inexact = BandSource::new(70_000_000, 255, 255, 255, 263_173, 0, 1, 1, &blocks);
    assert!(src_inexact.single_block_flat().is_none());

    let local = src_inexact.with_origin(cogzilla_proj::PlanOrigin {
        col: 263_173 * 255 + 1,
        row: 1,
    });
    let (_, x, y, _) = local.single_block_flat().unwrap();
    assert_eq!((x, y), (-1, -1));
    // Even a representable base can have unrepresentable neighbours.
    let src_exact = BandSource::new(70_000_000, 256, 256, 256, 262_144, 0, 1, 1, &blocks);
    assert!(src_exact.single_block_flat().is_none());
}

#[test]
fn sample_extent_helpers_pin_inclusive_half_pixel_bounds() {
    let blocks: [Option<&DecodedBand>; 0] = [];
    let src = BandSource::new(10, 20, 16, 16, 0, 0, 0, 0, &blocks);

    // Inclusive edges: [-0.5, dim - 0.5]
    assert!(src.contains_sample(-0.5, -0.5));
    assert!(src.contains_sample(9.5, 19.5));
    assert!(src.contains_sample(0.0, 0.0));
    assert!(src.contains_sample_f64(-0.5, -0.5));
    assert!(src.contains_sample_f64(9.5, 19.5));

    // Strictly outside by 1 ulp / small epsilon
    assert!(!src.contains_sample(-0.5001, 0.0));
    assert!(!src.contains_sample(0.0, -0.5001));
    assert!(!src.contains_sample(9.5001, 0.0));
    assert!(!src.contains_sample(0.0, 19.5001));
    assert!(!src.contains_sample(10.0, 0.0));
    assert!(!src.contains_sample_f64(-0.5000001, 0.0));
    assert!(!src.contains_sample_f64(9.5000001, 0.0));
    assert!(!src.contains_sample_f64(0.0, 19.5000001));

    // Non-finite coordinates are always outside
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(!src.contains_sample(bad, 0.0));
        assert!(!src.contains_sample(0.0, bad));
        assert!(!BandSource::axis_contains_sample(bad, 10));
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(!src.contains_sample_f64(bad, 0.0));
        assert!(!src.contains_sample_f64(0.0, bad));
        assert!(!BandSource::axis_contains_sample_f64(bad, 10));
    }

    // Static dim helpers match BandSource methods
    assert!(BandSource::dims_contain_sample(10, 20, 9.5, 19.5));
    assert!(!BandSource::dims_contain_sample(10, 20, 9.6, 19.5));
    assert!(!BandSource::axis_contains_sample(0.0, 0));
}

#[test]
#[should_panic(expected = "BandSource::new: blocks.len()")]
fn band_source_new_rejects_short_blocks_slice() {
    let blocks: [Option<&DecodedBand>; 1] = [None];
    let _ = BandSource::new(512, 512, 256, 256, 0, 0, 2, 2, &blocks);
}

#[test]
#[should_panic(expected = "BandSource::new: blocks.len()")]
fn band_source_new_rejects_long_blocks_slice() {
    let blocks: [Option<&DecodedBand>; 3] = [None, None, None];
    let _ = BandSource::new(512, 256, 256, 256, 0, 0, 2, 1, &blocks);
}

#[test]
#[should_panic(expected = "BandSource::new: grid_w * grid_h overflows")]
fn band_source_new_rejects_grid_overflow() {
    let blocks: [Option<&DecodedBand>; 0] = [];
    let _ = BandSource::new(512, 512, 256, 256, 0, 0, u32::MAX, 2, &blocks);
}

#[test]
fn copy_band_data_rect_to_f32_guards_short_slices_and_overflow() {
    use cogzilla_codec::BandData;
    use std::sync::Arc;

    let u8_band = BandData::U8 {
        data: vec![1u8, 2, 3, 4].into_boxed_slice(),
        nodata: None,
    };
    let mut dst = vec![-1.0f32; 4];

    // Source too short for 4x4 copy
    copy_band_data_rect_to_f32_with_f64_scale(
        &u8_band, 4, 0, 0, 4, 4, &mut dst, 4, 0, 0, None, None, false,
    );
    assert_eq!(dst, vec![-1.0; 4]);

    // Destination too short
    let mut small_dst = vec![-1.0f32; 2];
    copy_band_data_rect_to_f32_with_f64_scale(
        &u8_band,
        2,
        0,
        0,
        2,
        2,
        &mut small_dst,
        2,
        0,
        0,
        None,
        None,
        false,
    );
    assert_eq!(small_dst, vec![-1.0; 2]);

    // Overflowing stride/offset
    copy_band_data_rect_to_f32_with_f64_scale(
        &u8_band,
        usize::MAX,
        0,
        1,
        2,
        2,
        &mut dst,
        2,
        0,
        0,
        None,
        None,
        false,
    );
    assert_eq!(dst, vec![-1.0; 4]);

    // Invalid RGB channel >= 3
    let rgb_band = BandData::RgbU8Channel {
        rgb: Arc::from([10u8; 12]),
        channel: 3,
        nodata: None,
    };
    copy_band_data_rect_to_f32_with_f64_scale(
        &rgb_band, 2, 0, 0, 2, 2, &mut dst, 2, 0, 0, None, None, false,
    );
    assert_eq!(dst, vec![-1.0; 4]);
}

#[test]
fn copy_band_data_rect_to_f64_preserves_wide_values_and_exact_nodata() {
    use cogzilla_codec::BandData;

    // #1157: 16_777_217 rounds to 16_777_216.0 in f32; f64 copy must keep 16_777_217 valid
    // while masking only exact 16_777_216 nodata and preserving int32/uint32/float64 precision.
    let wide = BandData::F64(
        vec![
            16_777_217.0,
            16_777_216.0,
            2_147_483_627.0,
            1_000_000.000_1,
            1_000_000.000_2,
            2_147_483_651.0,
        ]
        .into_boxed_slice(),
    );
    let mut dst64 = vec![f64::NAN; 6];
    copy_band_data_rect_to_f64(
        &wide,
        3,
        0,
        0,
        3,
        2,
        &mut dst64,
        3,
        0,
        0,
        Some(16_777_216.0),
        None,
        true,
    );
    assert_eq!(dst64[0], 16_777_217.0);
    assert!(dst64[1].is_nan(), "exact nodata 16777216 must be masked");
    assert_eq!(dst64[2], 2_147_483_627.0);
    assert_eq!(dst64[3], 1_000_000.000_1);
    assert_eq!(dst64[4], 1_000_000.000_2);
    assert_eq!(dst64[5], 2_147_483_651.0);

    // Even the f32 copy must compare f64 source against nodata before narrowing.
    let mut dst32 = vec![f32::NAN; 6];
    copy_band_data_rect_to_f32_with_f64_scale(
        &wide,
        3,
        0,
        0,
        3,
        2,
        &mut dst32,
        3,
        0,
        0,
        Some(16_777_216.0_f64),
        None,
        true,
    );
    assert!(
        dst32[0].is_finite(),
        "16777217 must not be masked as nodata 16777216"
    );
    assert!(dst32[1].is_nan(), "exact nodata 16777216 must be masked");
}

#[test]
fn band_source_try_new_rejects_hostile_short_slab_issue_958() {
    // Hostile shape 1 (#958): DecodedBand claims 256x256 backed by a 16-element AlignedF32Slab.
    let mut slab = AlignedF32Slab::new_uninit(16);
    slab.as_mut_slice().fill(1.0);
    let band = DecodedBand {
        width: 256,
        height: 256,
        data: BandData::F32(slab),
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 1.0,
            max: 1.0,
        },
    };
    let blocks = [Some(&band)];
    let err = BandSource::try_new(256, 256, 256, 256, 0, 0, 1, 1, &blocks).unwrap_err();
    assert_eq!(
        err,
        BandSourceError::BlockBufferTooShort {
            index: 0,
            actual: 16,
            required: 256 * 256,
            width: 256,
            height: 256,
            tile_w: 256,
        }
    );
}

#[test]
fn band_source_try_new_rejects_hostile_strided_mismatch_issue_958() {
    // Hostile shape 2 (#958): tile_w=512, tile_h=512 given a 256x256 block with
    // data.len() == 65_536 < 255 * 512 + 256 = 130_816.
    let mut slab = AlignedF32Slab::new_uninit(256 * 256);
    slab.as_mut_slice().fill(2.0);
    let band = DecodedBand {
        width: 256,
        height: 256,
        data: BandData::F32(slab),
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 2.0,
            max: 2.0,
        },
    };
    let blocks = [Some(&band)];
    let err = BandSource::try_new(512, 512, 512, 512, 0, 0, 1, 1, &blocks).unwrap_err();
    assert_eq!(
        err,
        BandSourceError::BlockBufferTooShort {
            index: 0,
            actual: 65_536,
            required: 255 * 512 + 256,
            width: 256,
            height: 256,
            tile_w: 512,
        }
    );
}

#[test]
#[should_panic(expected = "BandSource::new: block 0 backing buffer too short")]
fn band_source_new_panics_on_hostile_short_slab() {
    let mut slab = AlignedF32Slab::new_uninit(16);
    slab.as_mut_slice().fill(1.0);
    let band = DecodedBand {
        width: 256,
        height: 256,
        data: BandData::F32(slab),
        stats: BlockStats::ALL_NODATA,
    };
    let blocks = [Some(&band)];
    let _ = BandSource::new(256, 256, 256, 256, 0, 0, 1, 1, &blocks);
}

#[test]
fn band_source_try_new_accepts_valid_edge_blocks_with_tile_stride() {
    // Right/bottom edge block produced by cogzilla-codec: width=100 < tile_w=256,
    // height=80 < tile_h=256, laid out with row stride tile_w=256.
    let tile_w = 256u32;
    let tile_h = 256u32;
    let blk_w = 100u32;
    let blk_h = 80u32;

    // 1) Full tile_w * tile_h backing buffer (standard codec allocation).
    let mut full_slab = AlignedF32Slab::new_uninit((tile_w * tile_h) as usize);
    full_slab.as_mut_slice().fill(0.0);
    full_slab.as_mut_slice()[0] = 11.0;
    full_slab.as_mut_slice()[(blk_h as usize - 1) * tile_w as usize + (blk_w as usize - 1)] = 99.0;
    let full_band = DecodedBand {
        width: blk_w,
        height: blk_h,
        data: BandData::F32(full_slab),
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 0.0,
            max: 99.0,
        },
    };
    let blocks = [Some(&full_band)];
    let src = BandSource::try_new(blk_w, blk_h, tile_w, tile_h, 0, 0, 1, 1, &blocks).unwrap();
    assert_eq!(src.sample_inbounds(0, 0), 11.0);
    assert_eq!(src.sample_inbounds(blk_w - 1, blk_h - 1), 99.0);

    // 2) Exact minimum strided length: (blk_h - 1) * tile_w + blk_w.
    let min_len = (blk_h as usize - 1) * tile_w as usize + blk_w as usize;
    let mut exact_slab = AlignedF32Slab::new_uninit(min_len);
    exact_slab.as_mut_slice().fill(0.0);
    exact_slab.as_mut_slice()[min_len - 1] = 42.0;
    let exact_band = DecodedBand {
        width: blk_w,
        height: blk_h,
        data: BandData::F32(exact_slab),
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 0.0,
            max: 42.0,
        },
    };
    let exact_blocks = [Some(&exact_band)];
    let exact_src =
        BandSource::try_new(blk_w, blk_h, tile_w, tile_h, 0, 0, 1, 1, &exact_blocks).unwrap();
    assert_eq!(exact_src.sample_inbounds(blk_w - 1, blk_h - 1), 42.0);
}

#[test]
fn band_source_try_new_validates_zero_tile_dims_block_dims_rgb_and_complex() {
    use std::sync::Arc;

    // Zero tile dimensions
    let empty: [Option<&DecodedBand>; 0] = [];
    assert_eq!(
        BandSource::try_new(256, 256, 0, 256, 0, 0, 0, 0, &empty).unwrap_err(),
        BandSourceError::ZeroTileDimensions {
            tile_w: 0,
            tile_h: 256,
        }
    );
    assert_eq!(
        BandSource::try_new(256, 256, 256, 0, 0, 0, 0, 0, &empty).unwrap_err(),
        BandSourceError::ZeroTileDimensions {
            tile_w: 256,
            tile_h: 0,
        }
    );

    // Block dimensions exceeding tile dimensions
    let oversized = DecodedBand {
        width: 300,
        height: 256,
        data: BandData::U8 {
            data: vec![0u8; 300 * 256].into_boxed_slice(),
            nodata: None,
        },
        stats: BlockStats::ALL_NODATA,
    };
    assert_eq!(
        BandSource::try_new(256, 256, 256, 256, 0, 0, 1, 1, &[Some(&oversized)]).unwrap_err(),
        BandSourceError::BlockDimensionsExceedTile {
            index: 0,
            width: 300,
            height: 256,
            tile_w: 256,
            tile_h: 256,
        }
    );

    // RgbU8Channel with out-of-range channel >= 3
    let bad_rgb_ch = DecodedBand {
        width: 2,
        height: 2,
        data: BandData::RgbU8Channel {
            rgb: Arc::from([0u8; 12]),
            channel: 3,
            nodata: None,
        },
        stats: BlockStats::ALL_NODATA,
    };
    assert_eq!(
        BandSource::try_new(2, 2, 2, 2, 0, 0, 1, 1, &[Some(&bad_rgb_ch)]).unwrap_err(),
        BandSourceError::InvalidRgbChannel {
            index: 0,
            channel: 3,
        }
    );

    // ComplexF32 with mismatched `im` shorter than `re`
    let mut re = AlignedF32Slab::new_uninit(4);
    re.as_mut_slice().fill(1.0);
    let mut im = AlignedF32Slab::new_uninit(1);
    im.as_mut_slice().fill(0.0);
    let bad_complex = DecodedBand {
        width: 2,
        height: 2,
        data: BandData::ComplexF32 { re, im },
        stats: BlockStats::ALL_NODATA,
    };
    assert_eq!(
        BandSource::try_new(2, 2, 2, 2, 0, 0, 1, 1, &[Some(&bad_complex)]).unwrap_err(),
        BandSourceError::BlockBufferTooShort {
            index: 0,
            actual: 1,
            required: 4,
            width: 2,
            height: 2,
            tile_w: 2,
        }
    );
}

#[test]
fn scale_offset_preserves_f64_complex_precision_and_restores_no_nodata_1629() {
    let mut re = AlignedF32Slab::new_uninit(4);
    re.as_mut_slice().fill(10.0);
    let mut im = AlignedF32Slab::new_uninit(4);
    im.as_mut_slice().fill(-4.0);
    let complex_block = DecodedBand {
        width: 2,
        height: 2,
        data: BandData::ComplexF32 { re, im },
        stats: BlockStats {
            min: 10.0,
            max: 10.0,
            all_nodata: false,
            no_nodata: true,
        },
    };
    let scale = 1.0_f64 + 2.0_f64.powi(-30);
    let offset = 0.25_f64;
    let blocks = [Some(&complex_block)];
    let src = BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &blocks).with_scale_offset_f64(scale, offset);
    assert!(src.no_nodata());
    assert!(!src.is_unscaled_no_nodata());
    let (got_re, got_im) = src.sample_complex_f64_checked(0, 0);
    assert_eq!(got_re, 10.0 * scale + offset);
    assert_eq!(got_im, -4.0 * scale);
    // Removing scale restores eligibility for consumers of unscaled taps.
    let unscaled = src.without_scale_offset();
    assert!(unscaled.no_nodata());

    // With an explicit nodata_override, removing scale_offset must NOT restore no_nodata.
    let with_nd = BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &blocks)
        .with_nodata_override(Some(0.0))
        .with_scale_offset_f64(scale, offset)
        .without_scale_offset();
    assert!(!with_nd.no_nodata());
}

#[test]
fn read_row_segment_minimally_backed_partial_block_beyond_width_returns_nan() {
    // tile_w = 4, tile_h = 4, partial block 2x2 backed by exact minimum (2-1)*4 + 2 = 6 f32s.
    let mut slab = AlignedF32Slab::new_uninit(6);
    slab.as_mut_slice()
        .copy_from_slice(&[1.0, 2.0, 0.0, 0.0, 5.0, 6.0]);
    let blk = DecodedBand {
        width: 2,
        height: 2,
        data: BandData::F32(slab),
        stats: BlockStats {
            min: 1.0,
            max: 6.0,
            all_nodata: false,
            no_nodata: true,
        },
    };
    let blocks = [Some(&blk)];
    let src = BandSource::try_new(4, 4, 4, 4, 0, 0, 1, 1, &blocks).unwrap();

    // Reading starting at lx = 3 (> blk.width, so base = 7 > slab len 6) on the last row
    // (ly = 1) must not panic and must match sample_checked (NaN).
    let mut out_past = [0.0f32; 1];
    src.read_row_segment(1, 3, &mut out_past);
    assert_eq!(out_past[0].to_bits(), src.sample_checked(3, 1).to_bits());
    assert!(out_past[0].is_nan());

    // Reading starting at lx = 2 (== blk.width) on the last row also returns NaN.
    let mut out = [0.0f32; 2];
    src.read_row_segment(1, 2, &mut out);
    for (k, &v) in out.iter().enumerate() {
        assert_eq!(v.to_bits(), src.sample_checked(2 + k as i32, 1).to_bits());
        assert!(v.is_nan());
    }

    // Reading across the valid width boundary on row 1 also matches sample_checked.
    let mut row1 = [0.0f32; 4];
    src.read_row_segment(1, 0, &mut row1);
    for (k, &v) in row1.iter().enumerate() {
        assert_eq!(v.to_bits(), src.sample_checked(k as i32, 1).to_bits());
    }
    assert_eq!(row1[0], 5.0);
    assert_eq!(row1[1], 6.0);
    assert!(row1[2].is_nan() && row1[3].is_nan());
}

#[cfg(feature = "expr-vm")]
#[test]
fn band_math_blocks_chunk_boundaries_atan2_and_over_16_bands_fallback() {
    use crate::expr_vm::{PointwiseProgram, Program};

    let pointwise = PointwiseProgram::compile("arctan2(b2, b1)").unwrap();
    let prog = Program::Pointwise(pointwise.clone());
    for len in [63u32, 64, 65, 130] {
        let mut s1 = AlignedF32Slab::new_uninit(len as usize);
        let mut s2 = AlignedF32Slab::new_uninit(len as usize);
        for i in 0..len as usize {
            s1.as_mut_slice()[i] = if i % 17 == 0 {
                f32::NAN
            } else {
                (i as f32) * 0.5 - 10.0
            };
            s2.as_mut_slice()[i] = if i % 29 == 0 {
                f32::NAN
            } else {
                15.0 - (i as f32) * 0.25
            };
        }
        let b1 = DecodedBand {
            width: len,
            height: 1,
            data: BandData::F32(s1),
            stats: BlockStats {
                min: -10.0,
                max: 60.0,
                all_nodata: false,
                no_nodata: false,
            },
        };
        let b2 = DecodedBand {
            width: len,
            height: 1,
            data: BandData::F32(s2),
            stats: BlockStats {
                min: -20.0,
                max: 15.0,
                all_nodata: false,
                no_nodata: false,
            },
        };
        let arr1 = [Some(&b1)];
        let arr2 = [Some(&b2)];
        let inputs = [(arr1.as_slice(), None, None), (arr2.as_slice(), None, None)];
        let res = band_math_blocks(&prog, &inputs);
        let out_band = res[0].as_ref().unwrap();
        let BandData::F32(ref out_slab) = out_band.data else {
            panic!("expected F32")
        };
        let BandData::F32(ref in1) = b1.data else {
            unreachable!()
        };
        let BandData::F32(ref in2) = b2.data else {
            unreachable!()
        };
        for i in 0..len as usize {
            let (x, y) = (in1[i], in2[i]);
            let got = out_slab[i];
            if x.is_nan() || y.is_nan() {
                assert!(got.is_nan(), "len={len} i={i}: expected NaN, got {got}");
            } else {
                let want = band_math_nan_to_num(pointwise.eval(&[x, y]));
                assert!(
                    (got - want).abs() <= 1e-6,
                    "len={len} i={i}: got {got}, want {want}"
                );
            }
        }
    }

    // More inputs than band slots fall back to scalar evaluation over the leading slots.
    let prog_sum = Program::compile("b1 + b2").unwrap();
    let bands: Vec<DecodedBand> = (0..17)
        .map(|k| {
            let mut s = AlignedF32Slab::new_uninit(4);
            s.as_mut_slice().fill((k + 1) as f32);
            DecodedBand {
                width: 2,
                height: 2,
                data: BandData::F32(s),
                stats: BlockStats {
                    min: (k + 1) as f32,
                    max: (k + 1) as f32,
                    all_nodata: false,
                    no_nodata: true,
                },
            }
        })
        .collect();
    let slots: Vec<[Option<&DecodedBand>; 1]> = bands.iter().map(|b| [Some(b)]).collect();
    let many_inputs: Vec<BandMathBlockInput<'_>> =
        slots.iter().map(|s| (s.as_slice(), None, None)).collect();
    let many_out = band_math_blocks(&prog_sum, &many_inputs);
    let BandData::F32(ref s) = many_out[0].as_ref().unwrap().data else {
        panic!("expected F32")
    };
    assert_eq!(s.as_slice(), &[3.0, 3.0, 3.0, 3.0]);
}

#[test]
fn single_block_views_reject_two_row_partial_edge_blocks_shorter_than_two_strides() {
    // Valid 2-row partial edge block accepted by `BandSource::try_new`:
    // required = (height - 1) * tile_w + width = 8 + 4 = 12 < 2 * tile_w (16).
    let tile_w = 8u32;
    let tile_h = 8u32;
    let width = 4u32;
    let height = 2u32;
    let elems = ((height - 1) * tile_w + width) as usize;
    let clean_stats = BlockStats {
        min: 1.0,
        max: 1.0,
        all_nodata: false,
        no_nodata: true,
    };

    let f32_blk = DecodedBand {
        width,
        height,
        data: BandData::F32(AlignedF32Slab::filled(elems, 1.0)),
        stats: clean_stats,
    };
    let u16_blk = DecodedBand {
        width,
        height,
        data: BandData::U16 {
            data: vec![1u16; elems].into_boxed_slice(),
            nodata: None,
        },
        stats: clean_stats,
    };
    let u8_blk = DecodedBand {
        width,
        height,
        data: BandData::U8 {
            data: vec![1u8; elems].into_boxed_slice(),
            nodata: None,
        },
        stats: clean_stats,
    };
    let rgb_blk = DecodedBand {
        width,
        height,
        data: BandData::RgbU8Channel {
            rgb: std::sync::Arc::from(vec![1u8; elems * 3]),
            channel: 0,
            nodata: None,
        },
        stats: clean_stats,
    };

    let f32_blks = [Some(&f32_blk)];
    let u16_blks = [Some(&u16_blk)];
    let u8_blks = [Some(&u8_blk)];
    let rgb_blks = [Some(&rgb_blk)];

    let f32_src = BandSource::try_new(width, height, tile_w, tile_h, 0, 0, 1, 1, &f32_blks)
        .expect("partial edge block is valid");
    let u16_src = BandSource::try_new(width, height, tile_w, tile_h, 0, 0, 1, 1, &u16_blks)
        .expect("partial edge block is valid");
    let u8_src = BandSource::try_new(width, height, tile_w, tile_h, 0, 0, 1, 1, &u8_blks)
        .expect("partial edge block is valid");
    let rgb_src = BandSource::try_new(width, height, tile_w, tile_h, 0, 0, 1, 1, &rgb_blks)
        .expect("partial edge block is valid");

    assert!(f32_src.single_block_flat().is_none());
    assert!(u16_src.single_block_u16().is_none());
    assert!(u8_src.single_block_u8().is_none());
    assert!(rgb_src.single_block_rgb_u8().is_none());
}

#[test]
fn wide_override_precedes_f32_rounding_for_points_and_rows() {
    let values = [16_777_216.0_f64, 16_777_217.0];
    let block = DecodedBand {
        width: 2,
        height: 1,
        data: BandData::F64(Box::new(values)),
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: values[0] as f32,
            max: values[1] as f32,
        },
    };
    let blocks = [Some(&block)];
    for nd in values {
        let src = BandSource::new(2, 1, 2, 1, 0, 0, 1, 1, &blocks).with_nodata_override(Some(nd));
        let mut row = [0.; 2];
        src.read_row_segment(0, 0, &mut row);
        for (i, value) in values.into_iter().enumerate() {
            for sample in [src.sample_inbounds(i as u32, 0), row[i]] {
                if value == nd {
                    assert!(sample.is_nan());
                } else {
                    assert_eq!(sample, value as f32);
                }
            }
        }
    }
}

#[test]
fn wide_raw_reads_and_transformed_quads_across_blocks() {
    let base = 16_777_216.;
    let block = DecodedBand {
        width: 1,
        height: 2,
        data: BandData::F64(Box::new([base, base + 1.])),
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: base as f32,
            max: (base + 1.) as f32,
        },
    };
    let blocks = [Some(&block), Some(&block)];
    let src = BandSource::new(2, 2, 1, 2, 0, 0, 2, 1, &blocks);
    assert_eq!(src.raw_inbounds(0, 1), base as f32);
    assert_eq!(
        src.sample_quad_inbounds(0, 0),
        (base as f32, base as f32, base as f32, base as f32)
    );
    let src = src
        .with_nodata_override(Some(base))
        .with_scale_offset_f64(1., -base);
    let (a, b, c, d) = src.sample_quad_inbounds(0, 0);
    assert!(a.is_nan() && b.is_nan());
    assert_eq!((c, d), (1., 1.));
    assert_eq!(src.nodata_fill(), 0.);
}

#[test]
fn wide_complex_native_pair_override() {
    let nd = 16_777_217.;
    let block = DecodedBand {
        width: 4,
        height: 1,
        data: BandData::ComplexF64 {
            re: Box::new([nd, nd, nd, nd - 1.]),
            im: Box::new([-0., nd, nd - 1., 0.]),
        },
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 0.,
            max: 3e7,
        },
    };
    let blocks = [Some(&block)];
    let src = BandSource::new(4, 1, 4, 1, 0, 0, 1, 1, &blocks)
        .with_nodata_override(Some(nd))
        .with_scale_offset_f64(2., -2. * nd);
    for x in [0, 1] {
        let (re, im) = src.sample_complex_inbounds(x, 0);
        assert!(re.is_nan() && im.is_nan());
    }
    assert_eq!(src.sample_complex_inbounds(2, 0), (0., 33_554_432.));
    assert_eq!(src.sample_complex_inbounds(3, 0), (-2., 0.));
    assert!(src.sample_inbounds(0, 0).is_nan());

    // Overflow beyond f32::MAX on either component must normalize to (NaN, NaN).
    let overflow_c64 = DecodedBand {
        width: 2,
        height: 1,
        data: BandData::ComplexF64 {
            re: Box::new([1e300, 2.0]),
            im: Box::new([1.0, 1e300]),
        },
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 0.,
            max: f32::INFINITY,
        },
    };
    let blocks = [Some(&overflow_c64)];
    let src = BandSource::new(2, 1, 2, 1, 0, 0, 1, 1, &blocks);
    for x in [0, 1] {
        let (re, im) = src.sample_complex_inbounds(x, 0);
        assert!(re.is_nan() && im.is_nan(), "x={x}: ({re}, {im})");
    }

    let overflow_f64 = DecodedBand {
        width: 2,
        height: 1,
        data: BandData::F64(Box::new([1e300, -1e300])),
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: f32::NEG_INFINITY,
            max: f32::INFINITY,
        },
    };
    let blocks = [Some(&overflow_f64)];
    let src = BandSource::new(2, 1, 2, 1, 0, 0, 1, 1, &blocks);
    for x in [0, 1] {
        let (re, im) = src.sample_complex_inbounds(x, 0);
        assert!(re.is_nan() && im.is_nan(), "x={x}: ({re}, {im})");
    }
}

#[test]
fn scalar_nodata_override_preserves_odd_64bit_integers_and_u64_max_3321() {
    let base = 1_i64 << 53;
    let i64_block = DecodedBand {
        width: 2,
        height: 1,
        data: BandData::I64 {
            data: Box::new([base, base + 1]),
            nodata: None,
            valid: None,
        },
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: base as f32,
            max: base as f32,
        },
    };
    let blocks = [Some(&i64_block)];
    let src = BandSource::new(2, 1, 2, 1, 0, 0, 1, 1, &blocks)
        .with_nodata_scalar(Some(cogzilla_raster::ScalarValue::I64(base + 1)));
    assert_eq!(src.sample_i64_checked(0, 0), Some(base));
    assert_eq!(src.sample_i64_checked(1, 0), None);
    assert!(!src.sample_f64_checked(0, 0).is_nan());
    assert!(src.sample_f64_checked(1, 0).is_nan());

    let u64_block = DecodedBand {
        width: 2,
        height: 1,
        data: BandData::U64 {
            data: Box::new([u64::MAX - 1, u64::MAX]),
            nodata: None,
            valid: None,
        },
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: (u64::MAX - 1) as f32,
            max: u64::MAX as f32,
        },
    };
    let blocks = [Some(&u64_block)];
    let src = BandSource::new(2, 1, 2, 1, 0, 0, 1, 1, &blocks)
        .with_nodata_scalar(Some(cogzilla_raster::ScalarValue::U64(u64::MAX)));
    assert_eq!(src.sample_u64_checked(0, 0), Some(u64::MAX - 1));
    assert_eq!(src.sample_u64_checked(1, 0), None);
    assert!(!src.sample_f64_checked(0, 0).is_nan());
    assert!(src.sample_f64_checked(1, 0).is_nan());
}

#[test]
fn integer_nodata_is_compared_before_f64_rounding() {
    let base = 1_u64 << 53;
    let values = [base, base + 1];
    for data in [
        BandData::I64 {
            data: Box::new(values.map(|v| v as i64)),
            nodata: None,
            valid: None,
        },
        BandData::U64 {
            data: Box::new(values),
            nodata: None,
            valid: None,
        },
    ] {
        let block = DecodedBand {
            width: 2,
            height: 1,
            data,
            stats: BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: base as f32,
                max: base as f32,
            },
        };
        let blocks = [Some(&block)];
        let src = BandSource::new(2, 1, 2, 1, 0, 0, 1, 1, &blocks)
            .with_nodata_override(Some(base as f64));
        if matches!(block.data, BandData::I64 { .. }) {
            assert_eq!(src.sample_i64_checked(0, 0), None);
            assert_eq!(src.sample_i64_checked(1, 0), Some((base + 1) as i64));
        } else {
            assert_eq!(src.sample_u64_checked(0, 0), None);
            assert_eq!(src.sample_u64_checked(1, 0), Some(base + 1));
        }
        let mut row = [0.; 2];
        src.read_row_segment(0, 0, &mut row);
        assert!(row[0].is_nan() && src.sample_inbounds(0, 0).is_nan());
        assert_eq!(row[1], base as f32);
        assert_eq!(src.sample_inbounds(1, 0), base as f32);
        assert!(src.sample_f64_checked(0, 0).is_nan());
        assert_eq!(src.sample_f64_checked(1, 0), base as f64);
        assert!(src.sample_complex_inbounds(0, 0).0.is_nan());
        assert_eq!(src.sample_complex_inbounds(1, 0), (base as f32, 0.));
    }
}

#[test]
fn local_half_pixel_bounds_round_inward_at_large_offsets() {
    let blocks = [];
    let src = BandSource::new(1 << 26, 256, 256, 256, 0, 0, 0, 0, &blocks);
    for col in [0, 1, 50_331_651, (1 << 26) - 1] {
        let src = src.with_origin(cogzilla_proj::PlanOrigin { col, row: 128 });
        for edge in [-0.5, 67_108_863.5] {
            let c = (edge - f64::from(col)) as f32;
            for local in [c.next_down(), c, c.next_up()] {
                assert_eq!(
                    src.contains_sample(local, -128.5),
                    src.contains_sample_f64(f64::from(local) + f64::from(col), -0.5)
                );
            }
        }
        assert!(!src.contains_sample(f32::NAN, 0.0));
        assert_eq!(src.floor_x(f32::INFINITY).0, i32::MAX);
    }
}

#[test]
fn straight_alpha_nodata_is_per_channel() {
    use crate::{ResampleMode, sample_general_scaled};
    let block = |first: f32, second: f32| {
        let mut data = AlignedF32Slab::new_uninit(2);
        data.as_mut_slice().copy_from_slice(&[first, second]);
        DecodedBand {
            width: 2,
            height: 1,
            data: BandData::F32(data),
            stats: BlockStats {
                min: first.min(second),
                max: first.max(second),
                all_nodata: false,
                no_nodata: true,
            },
        }
    };
    for (a, b, first, nodata) in [
        (51., 255., 0., Some(0.)),
        (127., 255., 0., Some(0.)),
        (255., 255., 0., Some(0.)),
        (51., 255., 100., Some(0.)),
        (0., 255., 240., None),
    ] {
        let colors = block(first, 100.);
        let opacity = block(a, b);
        let (c, o) = ([Some(&colors)], [Some(&opacity)]);
        let color = BandSource::new(2, 1, 2, 1, 0, 0, 1, 1, &c).with_nodata_override(nodata);
        let alpha = BandSource::new(2, 1, 2, 1, 0, 0, 1, 1, &o);
        for mode in [
            ResampleMode::Average,
            ResampleMode::Bilinear,
            ResampleMode::Cubic,
            ResampleMode::Lanczos,
        ] {
            let sample =
                |src: &BandSource<'_>| vec![sample_general_scaled(src, 0.5, 0., 2., 1., mode)];
            let result = sample_alpha_weighted(&color, &alpha, &sample(&alpha), sample);
            assert!(
                (result[0] - 100.).abs() < 1e-4,
                "{mode} alpha={a} first={first}: {result:?}"
            );
        }
    }
}

#[test]
fn unscale_cancellation_preserves_valid_pixels_and_masks_raw_nodata() {
    // Int16 is decoded to an f32 slab.
    let mut slab = AlignedF32Slab::new_uninit(4);
    slab.as_mut_slice().copy_from_slice(&[1., 7., 1., 1.]);
    let band = DecodedBand {
        width: 2,
        height: 2,
        data: BandData::F32(slab),
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 1.,
            max: 7.,
        },
    };
    let blocks = [Some(&band)];
    let affine = (-16_777_216., 16_777_217.);
    let src = BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &blocks)
        .with_nodata_override(Some(7.))
        .with_scale_offset_f64(affine.0, affine.1);
    assert_eq!(src.sample_checked(0, 0), 1.);
    assert_eq!(src.sample_f64_checked(0, 0), 1.);
    let (a, b, c, d) = src.sample_quad_inbounds(0, 0);
    assert_eq!([a, c, d], [1.; 3]);
    assert!(b.is_nan());
    let mut out = [0.; 4];
    copy_band_data_rect_to_f32_with_f64_scale(
        &band.data,
        2,
        0,
        0,
        2,
        2,
        &mut out,
        2,
        0,
        0,
        Some(7.),
        Some(affine),
        true,
    );
    assert_eq!([out[0], out[2], out[3]], [1.; 3]);
    assert!(out[1].is_nan());
}

/// A 16x16 `f32` block filled by `value(col, row)`.
fn ramp_block(value: impl Fn(usize, usize) -> f32) -> DecodedBand {
    let mut data = AlignedF32Slab::new_uninit(256);
    for (i, out) in data.as_mut_slice().iter_mut().enumerate() {
        *out = value(i % 16, i / 16);
    }
    DecodedBand {
        width: 16,
        height: 16,
        data: BandData::F32(data),
        stats: BlockStats {
            min: 0.0,
            max: 255.0,
            all_nodata: false,
            no_nodata: true,
        },
    }
}

#[test]
fn alpha_weighted_product_keeps_the_plan_origin_3310() {
    use crate::{ResampleMode, sample_general_scaled};
    let colors = ramp_block(|col, row| (col * 13 + row * 3) as f32);
    let opacity = ramp_block(|col, _| (col * 17) as f32);
    let (c, o) = ([Some(&colors)], [Some(&opacity)]);
    let color = BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &c);
    let alpha = BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &o);
    let origin = cogzilla_proj::PlanOrigin { col: 7, row: 5 };
    let (u, v) = (1.3_f32, 2.6_f32);
    for mode in [
        ResampleMode::Average,
        ResampleMode::Bilinear,
        ResampleMode::Cubic,
        ResampleMode::Lanczos,
    ] {
        let weighted = |color: &BandSource<'_>, alpha: &BandSource<'_>, u: f32, v: f32| {
            let sample =
                |src: &BandSource<'_>| vec![sample_general_scaled(src, u, v, 2., 2., mode)];
            sample_alpha_weighted(color, alpha, &sample(alpha), sample)[0]
        };
        let expected = weighted(&color, &alpha, u + origin.col as f32, v + origin.row as f32);
        let actual = weighted(&color.with_origin(origin), &alpha.with_origin(origin), u, v);
        assert!(
            (actual - expected).abs() < 1e-3,
            "{mode}: {actual} != {expected}"
        );
    }
}

#[test]
fn alpha_weighted_product_keeps_the_x_topology() {
    use crate::{ResampleMode, sample_general_scaled};
    let colors = ramp_block(|col, _| (col * 16) as f32);
    let opacity = ramp_block(|_, _| 128.0);
    let (c, o) = ([Some(&colors)], [Some(&opacity)]);
    let wrap = cogzilla_raster::AxisTopology::Periodic {
        period: 360.0,
        unique_samples: 16,
    };
    let color = BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &c).with_x_topology(wrap);
    let alpha = BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &o).with_x_topology(wrap);
    // Halfway across the seam, between column 15 (240) and column 0 (0).
    let sample = |src: &BandSource<'_>| {
        vec![sample_general_scaled(
            src,
            15.5,
            4.,
            1.,
            1.,
            ResampleMode::Bilinear,
        )]
    };
    let result = sample_alpha_weighted(&color, &alpha, &sample(&alpha), sample);
    assert!((result[0] - 120.0).abs() < 1e-3, "{result:?}");
}

#[test]
fn same_grid_as_requires_the_same_origin_3310() {
    let blocks = [None];
    let src = BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &blocks);
    let origin = cogzilla_proj::PlanOrigin { col: 7, row: 0 };
    assert!(!src.same_grid_as(&src.with_origin(origin)));
    let origin = cogzilla_proj::PlanOrigin { col: 0, row: 5 };
    assert!(!src.same_grid_as(&src.with_origin(origin)));
    assert!(
        src.with_origin(origin)
            .same_grid_as(&src.with_origin(origin))
    );
}

#[test]
fn float_alpha_is_fully_opaque_at_one_3331() {
    use cogzilla_raster::SampleType;
    for (sample_type, full) in [
        (SampleType::Float16, 1.0),
        (SampleType::Float32, 1.0),
        (SampleType::Float64, 1.0),
        (SampleType::Uint8, 255.0),
        (SampleType::Uint16, 65_535.0),
    ] {
        assert_eq!(alpha_full_opaque(sample_type), full, "{sample_type:?}");
    }
}
