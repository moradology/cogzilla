use super::*;
use crate::{ByteOrder, Compression, Predictor};

fn make_layout(
    width: u32,
    height: u32,
    sample_type: SampleType,
    samples_per_pixel: u16,
) -> BlockLayout {
    BlockLayout {
        tile_width: width,
        tile_height: height,
        sample_type,
        samples_per_pixel,
        planar_config: PlanarConfig::Chunky,
        compression: Compression::None,
        predictor: Predictor::None,
        byte_order: ByteOrder::Little,
        photometric: 1,
        extra_samples: vec![],
        jpeg_tables: None,
        is_stripped: true,
        ycbcr: None,
    }
}

/// Decode `bytes` as one single-band row and check the value and validity of every sample.
fn assert_samples(
    sample_type: SampleType,
    byte_order: ByteOrder,
    bytes: &[u8],
    nodata: SampleValue,
    want: &[(SampleValue, bool)],
) {
    let mut layout = make_layout(want.len() as u32, 1, sample_type, 1);
    layout.byte_order = byte_order;
    let opts = BlockDecodeOptions::new(1).with_nodata(nodata);
    let block = decode_block(bytes, &layout, &opts).unwrap();
    let band = block.band(BandIndex::new(1).unwrap()).unwrap();
    for (i, &(value, valid)) in want.iter().enumerate() {
        assert_eq!(
            band.sample(i),
            Some(Sample { value, valid }),
            "{sample_type:?} sample {i}"
        );
    }
    assert_eq!(band.sample(want.len()), None, "{sample_type:?} past end");
}

#[test]
fn tiny_positive_f64_alpha_is_opaque() {
    let mut layout = make_layout(2, 1, SampleType::Float64, 2);
    layout.extra_samples = vec![2];
    let bytes: Vec<_> = [42.0, 2.0f64.powi(-150), 42.0, 0.0]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    let block = decode_block(&bytes, &layout, &BlockDecodeOptions::new(1)).unwrap();
    let gray = block.band(BandIndex::new(1).unwrap()).unwrap();
    assert_eq!(
        gray.sample(0),
        Some(Sample {
            value: SampleValue::F64(42.0),
            valid: true
        })
    );
    assert_eq!(gray.is_valid(1), Some(false));
    let tile = crate::decode_tile(&bytes, &layout, None).unwrap();
    assert_eq!(tile.bands[0].data.get_f64(0), 42.0);
    assert!(tile.bands[0].data.get_f64(1).is_nan());
}

#[test]
fn typed_complex_sample_retains_invalid_components() {
    let layout = make_layout(1, 1, SampleType::CFloat32, 1);
    let nan = f32::from_bits(0x7fc1_2345);
    let bytes: Vec<_> = [7.0, nan].into_iter().flat_map(f32::to_le_bytes).collect();
    let block = decode_block(&bytes, &layout, &BlockDecodeOptions::new(1)).unwrap();
    let sample = block
        .band(BandIndex::new(1).unwrap())
        .unwrap()
        .sample(0)
        .unwrap();
    assert!(!sample.valid);
    assert!(
        matches!(sample.value, SampleValue::ComplexF32(7.0, im) if im.to_bits() == nan.to_bits())
    );
    let tile = crate::decode_tile(&bytes, &layout, None).unwrap();
    let (re, im) = tile.bands[0].data.get_complex_f32(0);
    assert!(re.is_nan() && im.is_nan());
}

#[test]
fn full_lzw_block_rejects_excess_but_tolerates_missing_framing() {
    let mut layout = make_layout(1, 1, SampleType::Uint8, 1);
    layout.compression = Compression::Lzw;
    let opts = BlockDecodeOptions::new(1);
    let first = BandIndex::new(1).unwrap();
    for src in [[0x80, 0x10, 0x40], [0x20, 0xc0, 0x40]] {
        let mut dst = [0; 2];
        assert_eq!(
            crate::lzw::LzwDecoder::new()
                .decode(&src, &mut dst)
                .unwrap(),
            1
        );
        assert_eq!(dst[0], b'A');
        let block = decode_block(&src, &layout, &opts).unwrap();
        assert_eq!(
            block.band(first).unwrap().sample(0).unwrap().value,
            SampleValue::U8(b'A')
        );
    }
    let ab = [0x80, 0x10, 0x48, 0x50, 0x10];
    assert!(matches!(
        decode_block(&ab, &layout, &opts),
        Err(CodecError::SizeMismatch {
            expected: 1,
            got: 2
        })
    ));
    layout.tile_height = 2;
    let prefix = decode_block(&ab, &layout, &opts).unwrap();
    assert_eq!(
        prefix.band(first).unwrap().sample(0).unwrap().value,
        SampleValue::U8(b'A')
    );
}

#[test]
fn decode_block_rejects_invalid_actual_rows_and_out_of_range_band() {
    let layout = make_layout(2, 2, SampleType::Uint16, 1);
    let bytes: Vec<u8> = [10u16, 20].into_iter().flat_map(u16::to_le_bytes).collect();

    assert!(matches!(
        decode_block(&bytes, &layout, &BlockDecodeOptions::new(0)),
        Err(CodecError::SizeMismatch {
            expected: 2,
            got: 0
        })
    ));
    assert!(matches!(
        decode_block(&bytes, &layout, &BlockDecodeOptions::new(3)),
        Err(CodecError::SizeMismatch {
            expected: 2,
            got: 3
        })
    ));

    let block = decode_block(&bytes, &layout, &BlockDecodeOptions::new(1)).unwrap();
    assert_eq!(block.band_count(), 1);
    assert_eq!(block.sample_type(), SampleType::Uint16);
    assert!(block.band(BandIndex::new(1).unwrap()).is_some());
    assert!(block.band(BandIndex::new(2).unwrap()).is_none());
}

#[test]
fn decode_block_preserves_typed_nodata_across_integer_and_float_dtypes() {
    // Int8
    assert_samples(
        SampleType::Int8,
        ByteOrder::Little,
        &[-128, 42].map(i8::to_le_bytes).concat(),
        SampleValue::I8(-128),
        &[(SampleValue::I8(-128), false), (SampleValue::I8(42), true)],
    );

    // Int16
    assert_samples(
        SampleType::Int16,
        ByteOrder::Little,
        &[-9999, 0].map(i16::to_le_bytes).concat(),
        SampleValue::I16(-9999),
        &[
            (SampleValue::I16(-9999), false),
            (SampleValue::I16(0), true),
        ],
    );

    // Int32 beyond f32 precision boundary
    assert_samples(
        SampleType::Int32,
        ByteOrder::Little,
        &[-16_777_216, -16_777_217].map(i32::to_le_bytes).concat(),
        SampleValue::I32(-16_777_217),
        &[
            (SampleValue::I32(-16_777_216), true),
            (SampleValue::I32(-16_777_217), false),
        ],
    );

    // Uint64 beyond f64 precision boundary
    assert_samples(
        SampleType::Uint64,
        ByteOrder::Little,
        &[9_007_199_254_740_992, 9_007_199_254_740_993]
            .map(u64::to_le_bytes)
            .concat(),
        SampleValue::U64(9_007_199_254_740_993),
        &[
            (SampleValue::U64(9_007_199_254_740_992), true),
            (SampleValue::U64(9_007_199_254_740_993), false),
        ],
    );

    // Float32 sentinel + NaN
    let layout_f32 = make_layout(3, 1, SampleType::Float32, 1);
    let bytes_f32: Vec<u8> = [-9999.0f32, 0.0, f32::NAN]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let opts_f32 = BlockDecodeOptions::new(1).with_nodata(SampleValue::F32(-9999.0));
    let block_f32 = decode_block(&bytes_f32, &layout_f32, &opts_f32).unwrap();
    let b_f32 = block_f32.band(BandIndex::new(1).unwrap()).unwrap();
    assert_eq!(
        b_f32.sample(0),
        Some(Sample {
            value: SampleValue::F32(-9999.0),
            valid: false
        })
    );
    assert_eq!(
        b_f32.sample(1),
        Some(Sample {
            value: SampleValue::F32(0.0),
            valid: true
        })
    );
    let nan_sample = b_f32.sample(2).unwrap();
    assert!(!nan_sample.valid);
    assert!(matches!(nan_sample.value, SampleValue::F32(v) if v.is_nan()));
}

#[test]
fn decode_block_multiband_partial_strip_and_validity() {
    let layout = make_layout(2, 4, SampleType::Uint8, 3);
    // 2x2 partial strip, 3 chunky bands (RGB): 4 pixels * 3 = 12 bytes
    let bytes = vec![10, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255];
    let opts = BlockDecodeOptions::new(2).with_nodata(SampleValue::U8(255));
    let block = decode_block(&bytes, &layout, &opts).unwrap();
    assert_eq!(block.band_count(), 3);

    let b1 = block.band(BandIndex::new(1).unwrap()).unwrap();
    let b2 = block.band(BandIndex::new(2).unwrap()).unwrap();
    let b3 = block.band(BandIndex::new(3).unwrap()).unwrap();
    assert_eq!(b1.size(), Size::new(2, 2));
    assert_eq!(b2.size(), Size::new(2, 2));
    assert_eq!(b3.size(), Size::new(2, 2));
    assert_eq!(b1.len(), 4);
    assert!(!b1.is_empty());

    assert_eq!(
        b1.sample(1),
        Some(Sample {
            value: SampleValue::U8(255),
            valid: false
        })
    );
    assert_eq!(b1.is_valid(1), Some(false));
    assert_eq!(b2.is_valid(2), Some(false));
    assert_eq!(b3.is_valid(3), Some(false));
    assert_eq!(b3.is_valid(0), Some(true));
    assert_eq!(b3.is_valid(4), None);
    assert!(block.band(BandIndex::new(4).unwrap()).is_none());
}

#[test]
fn decode_block_rejects_bool_sample_type() {
    let layout = make_layout(2, 2, SampleType::Bool, 1);
    let err = decode_block(&[0, 1, 1, 0], &layout, &BlockDecodeOptions::new(2)).unwrap_err();
    assert!(matches!(err, CodecError::Unsupported(_)), "got {err:?}");
}

#[test]
fn decode_block_planar_vs_chunky_and_alpha_channel_nodata() {
    // Planar configuration: a 3-band image stores 1 band per tile/strip.
    let mut planar = make_layout(2, 2, SampleType::Uint16, 3);
    planar.planar_config = PlanarConfig::Planar;
    let planar_bytes: Vec<u8> = [100u16, 0, 200, 300]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let opts = BlockDecodeOptions::new(2).with_nodata(SampleValue::U16(0));
    let pblock = decode_block(&planar_bytes, &planar, &opts).unwrap();
    assert_eq!(pblock.band_count(), 1);
    assert!(pblock.band(BandIndex::new(2).unwrap()).is_none());
    let pb = pblock.band(BandIndex::new(1).unwrap()).unwrap();
    assert_eq!(pb.sample_type(), SampleType::Uint16);
    assert_eq!(
        pb.sample(0),
        Some(Sample {
            value: SampleValue::U16(100),
            valid: true
        })
    );
    assert_eq!(
        pb.sample(1),
        Some(Sample {
            value: SampleValue::U16(0),
            valid: false
        })
    );

    // Chunky RGBA with ExtraSamples=[2] (unassociated alpha) and nodata=255:
    // pixel 0 has opaque alpha=255 and color (10, 255, 30) -> R/B valid, G invalid (nodata), A valid (alpha ignores nodata).
    // pixel 1 has transparent alpha=0 and color (40, 50, 60) -> all valid, as nodata replaces alpha (#3330).
    let mut rgba = make_layout(2, 1, SampleType::Uint8, 4);
    rgba.photometric = 2;
    rgba.extra_samples = vec![2];
    let rgba_bytes = [10u8, 255, 30, 255, 40, 50, 60, 0];
    let rgba_opts = BlockDecodeOptions::new(1).with_nodata(SampleValue::U8(255));
    let rblock = decode_block(&rgba_bytes, &rgba, &rgba_opts).unwrap();
    assert_eq!(rblock.band_count(), 4);
    let r = rblock.band(BandIndex::new(1).unwrap()).unwrap();
    let g = rblock.band(BandIndex::new(2).unwrap()).unwrap();
    let b = rblock.band(BandIndex::new(3).unwrap()).unwrap();
    let a = rblock.band(BandIndex::new(4).unwrap()).unwrap();

    assert_eq!(r.is_valid(0), Some(true));
    assert_eq!(g.is_valid(0), Some(false));
    assert_eq!(b.is_valid(0), Some(true));
    assert_eq!(
        a.sample(0),
        Some(Sample {
            value: SampleValue::U8(255),
            valid: true
        })
    );
    for band in [r, g, b, a] {
        assert_eq!(band.is_valid(1), Some(true));
    }

    // Without nodata, zero alpha masks pixel 1.
    let rblock = decode_block(&rgba_bytes, &rgba, &BlockDecodeOptions::new(1)).unwrap();
    for (band, valid) in [(1, false), (2, false), (3, false), (4, true)] {
        let band = rblock.band(BandIndex::new(band).unwrap()).unwrap();
        assert_eq!(band.is_valid(0), Some(true));
        assert_eq!(band.is_valid(1), Some(valid));
    }

    // An incompatible typed nodata (e.g. U16 on a Uint8 layout) cannot govern validity, so
    // zero alpha still masks pixel 1 (#3330).
    let incompatible = BlockDecodeOptions::new(1).with_nodata(SampleValue::U16(999));
    let iblock = decode_block(&rgba_bytes, &rgba, &incompatible).unwrap();
    for (band, valid) in [(1, false), (2, false), (3, false), (4, true)] {
        let band = iblock.band(BandIndex::new(band).unwrap()).unwrap();
        assert_eq!(band.is_valid(0), Some(true));
        assert_eq!(band.is_valid(1), Some(valid));
    }

    // CInt32 decodes to ComplexF64: ComplexF64 nodata replaces alpha while ComplexF32 is
    // incompatible and leaves alpha active (#3330).
    let mut cint32 = make_layout(1, 1, SampleType::CInt32, 2);
    cint32.photometric = 1;
    cint32.extra_samples = vec![2];
    let mut cbytes = Vec::new();
    for v in [10i32, 20, 0, 0] {
        cbytes.extend_from_slice(&v.to_le_bytes());
    }
    let compat = BlockDecodeOptions::new(1).with_nodata(SampleValue::ComplexF64(193.0, 0.0));
    let cblock = decode_block(&cbytes, &cint32, &compat).unwrap();
    assert_eq!(
        cblock.band(BandIndex::new(1).unwrap()).unwrap().is_valid(0),
        Some(true)
    );
    let incompat_c = BlockDecodeOptions::new(1).with_nodata(SampleValue::ComplexF32(193.0, 0.0));
    let cblock_incompat = decode_block(&cbytes, &cint32, &incompat_c).unwrap();
    assert_eq!(
        cblock_incompat
            .band(BandIndex::new(1).unwrap())
            .unwrap()
            .is_valid(0),
        Some(false)
    );
    // Fractional or out-of-range complex integer sentinels leave alpha active, matching TileNodata::replaces_alpha.
    for bad in [
        SampleValue::ComplexF64(0.5, 0.0),
        SampleValue::ComplexF64(f64::from(i32::MAX) + 1.0, 0.0),
    ] {
        let b = decode_block(
            &cbytes,
            &cint32,
            &BlockDecodeOptions::new(1).with_nodata(bad),
        )
        .unwrap();
        assert_eq!(
            b.band(BandIndex::new(1).unwrap()).unwrap().is_valid(0),
            Some(false),
            "CInt32 bad nodata {bad:?} must leave alpha active"
        );
    }
    let mut cint16 = make_layout(1, 1, SampleType::CInt16, 2);
    cint16.photometric = 1;
    cint16.extra_samples = vec![2];
    let mut c16_bytes = Vec::new();
    for v in [10i16, 20, 0, 0] {
        c16_bytes.extend_from_slice(&v.to_le_bytes());
    }
    for (nd, expected_valid) in [
        (SampleValue::ComplexF32(193.0, 0.0), true),
        (SampleValue::ComplexF32(0.5, 0.0), false),
        (SampleValue::ComplexF32(40_000.0, 0.0), false),
    ] {
        let b = decode_block(
            &c16_bytes,
            &cint16,
            &BlockDecodeOptions::new(1).with_nodata(nd),
        )
        .unwrap();
        assert_eq!(
            b.band(BandIndex::new(1).unwrap()).unwrap().is_valid(0),
            Some(expected_valid),
            "CInt16 nodata {nd:?}"
        );
    }
}

#[test]
fn decode_block_covers_u32_i64_f16_f64_big_endian_and_nodata_semantics() {
    // Uint32 beyond f32 precision boundary (2^24 + 1)
    assert_samples(
        SampleType::Uint32,
        ByteOrder::Little,
        &[16_777_216, 16_777_217].map(u32::to_le_bytes).concat(),
        SampleValue::U32(16_777_217),
        &[
            (SampleValue::U32(16_777_216), true),
            (SampleValue::U32(16_777_217), false),
        ],
    );

    // Int64 beyond f64 precision boundary (-2^53 - 1)
    assert_samples(
        SampleType::Int64,
        ByteOrder::Little,
        &[-9_007_199_254_740_992, -9_007_199_254_740_993]
            .map(i64::to_le_bytes)
            .concat(),
        SampleValue::I64(-9_007_199_254_740_993),
        &[
            (SampleValue::I64(-9_007_199_254_740_992), true),
            (SampleValue::I64(-9_007_199_254_740_993), false),
        ],
    );

    // Float16 with Big-Endian byte order: 1.0, -4.0
    assert_samples(
        SampleType::Float16,
        ByteOrder::Big,
        &[0x3C00, 0xC400].map(u16::to_be_bytes).concat(),
        SampleValue::F32(-4.0),
        &[
            (SampleValue::F32(1.0), true),
            (SampleValue::F32(-4.0), false),
        ],
    );

    // Float64 Big-Endian with NaN nodata sentinel & mismatched sentinel type check
    let mut layout_f64 = make_layout(3, 1, SampleType::Float64, 1);
    layout_f64.byte_order = ByteOrder::Big;
    let bytes_f64: Vec<u8> = [-123.5f64, f64::NAN, 42.25]
        .into_iter()
        .flat_map(f64::to_be_bytes)
        .collect();
    let opts_f64 = BlockDecodeOptions::new(1).with_nodata(SampleValue::F64(-123.5));
    let b_f64 = decode_block(&bytes_f64, &layout_f64, &opts_f64).unwrap();
    let band_f64 = b_f64.band(BandIndex::new(1).unwrap()).unwrap();
    assert_eq!(band_f64.is_valid(0), Some(false));
    assert_eq!(band_f64.is_valid(1), Some(false));
    assert_eq!(
        band_f64.sample(2),
        Some(Sample {
            value: SampleValue::F64(42.25),
            valid: true
        })
    );

    // Mismatched SampleValue variant (U8 on Float64) must not falsely invalidate valid samples.
    let mismatched = BlockDecodeOptions::new(1).with_nodata(SampleValue::U8(42));
    let b_mismatch = decode_block(&bytes_f64, &layout_f64, &mismatched).unwrap();
    assert_eq!(
        b_mismatch
            .band(BandIndex::new(1).unwrap())
            .unwrap()
            .is_valid(2),
        Some(true)
    );
    assert_eq!(mismatched.actual_rows(), 1);
    assert_eq!(mismatched.nodata(), Some(SampleValue::U8(42)));
}

#[test]
fn decode_block_compressed_predictors_and_corrupt_payload_errors() {
    // PackBits + Predictor::HorizontalInt on Uint8 4x2
    let mut pb_layout = make_layout(4, 2, SampleType::Uint8, 1);
    pb_layout.compression = Compression::PackBits;
    pb_layout.predictor = Predictor::HorizontalInt;
    pb_layout.is_stripped = false;
    let raw_u8 = vec![10u8, 20, 30, 40, 100, 105, 110, 115];
    let mut diff_u8 = raw_u8.clone();
    crate::predictor::encode_predictor2_le(&mut diff_u8, 4, 2, 1, 1).unwrap();
    let mut pb_encoded = vec![(diff_u8.len() - 1) as u8];
    pb_encoded.extend_from_slice(&diff_u8);

    let decoded = decode_block(&pb_encoded, &pb_layout, &BlockDecodeOptions::new(2)).unwrap();
    let band = decoded.band(BandIndex::new(1).unwrap()).unwrap();
    for (i, &expected) in raw_u8.iter().enumerate() {
        assert_eq!(
            band.sample(i),
            Some(Sample {
                value: SampleValue::U8(expected),
                valid: true
            })
        );
    }

    // Truncated PackBits literal run returns Err without panicking.
    let truncated_pb = [7u8, 1, 2]; // claims 8 literal bytes, only 2 follow
    assert!(decode_block(&truncated_pb, &pb_layout, &BlockDecodeOptions::new(2)).is_err());

    // Truncated / corrupt uncompressed payload returns SizeMismatch.
    let raw_layout = make_layout(4, 2, SampleType::Uint16, 1);
    assert!(matches!(
        decode_block(&[0u8; 6], &raw_layout, &BlockDecodeOptions::new(2)),
        Err(CodecError::SizeMismatch {
            expected: 16,
            got: 6
        })
    ));

    // Corrupt LZW payload returns Err.
    let mut lzw_layout = make_layout(4, 2, SampleType::Uint8, 1);
    lzw_layout.compression = Compression::Lzw;
    lzw_layout.is_stripped = false;
    assert!(
        decode_block(
            &[0xFF, 0xFF, 0xFF],
            &lzw_layout,
            &BlockDecodeOptions::new(2)
        )
        .is_err()
    );

    #[cfg(feature = "deflate")]
    {
        // Deflate + Predictor::FloatingPoint on Float32 3x2
        let mut f32_layout = make_layout(3, 2, SampleType::Float32, 1);
        f32_layout.compression = Compression::Deflate;
        f32_layout.predictor = Predictor::FloatingPoint;
        f32_layout.is_stripped = false;
        let vals = [1.5f32, -2.25, 0.0, 100.5, -9999.0, 42.125];
        let mut pred_buf: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        crate::predictor::encode_predictor3_f32(&mut pred_buf, 3, 2, 1).unwrap();
        let compressed = crate::CompressionCodec::Deflate
            .compress(&pred_buf, 6)
            .unwrap();
        let opts = BlockDecodeOptions::new(2).with_nodata(SampleValue::F32(-9999.0));
        let dec = decode_block(&compressed, &f32_layout, &opts).unwrap();
        let b = dec.band(BandIndex::new(1).unwrap()).unwrap();
        assert_eq!(
            b.sample(0),
            Some(Sample {
                value: SampleValue::F32(1.5),
                valid: true
            })
        );
        assert_eq!(
            b.sample(4),
            Some(Sample {
                value: SampleValue::F32(-9999.0),
                valid: false
            })
        );
        assert_eq!(
            b.sample(5),
            Some(Sample {
                value: SampleValue::F32(42.125),
                valid: true
            })
        );

        // Truncated Deflate stream fails cleanly.
        let truncated = &compressed[..compressed.len() / 2];
        assert!(decode_block(truncated, &f32_layout, &opts).is_err());
        // Corrupt Deflate header fails cleanly.
        assert!(decode_block(&[0x00, 0x01, 0x02, 0x03], &f32_layout, &opts).is_err());
    }
}
