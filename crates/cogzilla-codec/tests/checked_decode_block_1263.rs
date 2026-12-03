#[cfg(feature = "deflate")]
#[test]
fn decode_the_actual_strip_rows_with_typed_nodata() {
    use cogzilla_codec::{BlockDecodeOptions, CodecError, CompressionCodec, decode_block};
    use cogzilla_raster::{BandIndex, Sample, SampleValue, Size};

    let stream = CompressionCodec::Deflate.compress(b"abcd", 6).unwrap();
    assert_eq!(
        CompressionCodec::Deflate.decompress(&stream, 4).unwrap(),
        b"abcd"
    );
    assert!(CompressionCodec::Deflate.decompress(&stream, 3).is_err());

    let (layout, bytes) = strip_fixture();
    let opts = BlockDecodeOptions::new(1).with_nodata(SampleValue::U32(16_777_217));
    let block = decode_block(&bytes, &layout, &opts).unwrap();
    let band = block.band(BandIndex::new(1).unwrap()).unwrap();
    assert_eq!(band.size(), Size::new(2, 1));
    assert_eq!(
        band.sample(0),
        Some(Sample {
            value: SampleValue::U32(16_777_216),
            valid: true
        })
    );
    assert_eq!(
        band.sample(1),
        Some(Sample {
            value: SampleValue::U32(16_777_217),
            valid: false
        })
    );
    assert!(matches!(
        decode_block(&bytes[..4], &layout, &opts),
        Err(CodecError::SizeMismatch { .. })
    ));
}

#[test]
fn decode_partial_strip_without_optional_codec_features() {
    use cogzilla_codec::{BlockDecodeOptions, CodecError, decode_block};
    use cogzilla_raster::{BandIndex, Sample, SampleValue, Size};

    let (layout, bytes) = strip_fixture();
    let opts = BlockDecodeOptions::new(1).with_nodata(SampleValue::U32(16_777_217));
    let block = decode_block(&bytes, &layout, &opts).unwrap();
    let band = block.band(BandIndex::new(1).unwrap()).unwrap();
    assert_eq!(band.size(), Size::new(2, 1));
    assert_eq!(
        band.sample(0),
        Some(Sample {
            value: SampleValue::U32(16_777_216),
            valid: true
        })
    );
    assert_eq!(
        band.sample(1),
        Some(Sample {
            value: SampleValue::U32(16_777_217),
            valid: false
        })
    );
    assert_eq!(band.sample(2), None);
    assert!(block.band(BandIndex::new(2).unwrap()).is_none());
    assert!(matches!(
        decode_block(&bytes[..4], &layout, &opts),
        Err(CodecError::SizeMismatch { .. })
    ));
}

fn strip_fixture() -> (cogzilla_codec::BlockLayout, Vec<u8>) {
    use cogzilla_codec::{BlockLayout, ByteOrder, Compression, PlanarConfig, Predictor};
    use cogzilla_raster::SampleType;

    let layout = BlockLayout {
        tile_width: 2,
        tile_height: 2,
        sample_type: SampleType::Uint32,
        samples_per_pixel: 1,
        planar_config: PlanarConfig::Chunky,
        compression: Compression::None,
        predictor: Predictor::None,
        byte_order: ByteOrder::Little,
        photometric: 1,
        extra_samples: vec![],
        jpeg_tables: None,
        is_stripped: true,
        ycbcr: None,
    };
    let bytes = [16_777_216_u32, 16_777_217]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    (layout, bytes)
}
