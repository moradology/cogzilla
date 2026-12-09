use super::*;
use cogzilla_raster::{BandIndex, SampleValue};

const CODECS: &[(Compression, StreamingCompression)] = &[
    (Compression::None, StreamingCompression::Raw),
    (Compression::Lzw, StreamingCompression::Lzw),
    #[cfg(feature = "deflate")]
    (Compression::Deflate, StreamingCompression::Deflate),
    #[cfg(feature = "zstd")]
    (Compression::Zstd, StreamingCompression::Zstd),
];

fn compress(codec: StreamingCompression, raw: &[u8]) -> Vec<u8> {
    match codec {
        StreamingCompression::Raw => raw.to_vec(),
        StreamingCompression::Lzw => crate::lzw::encode_tiff_lzw(raw),
        #[cfg(feature = "deflate")]
        StreamingCompression::Deflate => crate::CompressionCodec::Deflate.compress(raw, 1).unwrap(),
        #[cfg(feature = "zstd")]
        StreamingCompression::Zstd => {
            ruzstd::encoding::compress_to_vec(raw, ruzstd::encoding::CompressionLevel::Fastest)
        }
        #[cfg(not(all(feature = "deflate", feature = "zstd")))]
        _ => unreachable!(),
    }
}

fn spec(compression: StreamingCompression) -> StreamingBlockSpec {
    StreamingBlockSpec {
        width: 31,
        height: 9,
        samples_per_pixel: 1,
        sample_type: SampleType::Uint8,
        compression,
        predictor: Predictor::None,
        byte_order: ByteOrder::Little,
    }
}

fn whole_layout(spec: StreamingBlockSpec, compression: Compression) -> BlockLayout {
    BlockLayout {
        tile_width: spec.width,
        tile_height: spec.height,
        sample_type: spec.sample_type,
        samples_per_pixel: spec.samples_per_pixel,
        planar_config: PlanarConfig::Chunky,
        compression,
        predictor: spec.predictor,
        byte_order: spec.byte_order,
        photometric: 1,
        extra_samples: vec![],
        jpeg_tables: None,
        is_stripped: false,
        ycbcr: None,
    }
}

// Generate predictor-encoded bytes directly. Every bit pattern is valid, including
// wrapping deltas, negative zero, subnormals and NaNs in floating-point samples.
fn encoded_bytes(n: usize) -> Vec<u8> {
    let mut state = 0x94d049bb133111ebu64;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 56) as u8
        })
        .collect()
}

fn assert_parity(
    spec: StreamingBlockSpec,
    input: &[u8],
    bypass: bool,
    expected: &DecodedBlock,
    chunk_size: usize,
) {
    let mut decoder = StreamingBlockDecoder::new(spec).unwrap();
    let mut rows = 0;
    let stride = spec
        .sample_type
        .row_bytes(spec.width as usize, spec.samples_per_pixel as usize)
        .unwrap();
    for (idx, chunk) in input.chunks(chunk_size).enumerate() {
        let batch = if bypass {
            decoder.push_raw_decompressed(chunk)
        } else {
            decoder.push_compressed(chunk)
        }
        .unwrap();
        if let Some(batch) = batch {
            assert_eq!(batch.first_row, rows);
            assert!(batch.row_count > 0);
            assert_eq!(batch.block.band_count(), expected.band_count());
            for band in 1..=spec.samples_per_pixel {
                let index = BandIndex::new(band).unwrap();
                let got = batch.block.band(index).unwrap();
                let want = expected.band(index).unwrap();
                assert_eq!(got.len(), (batch.row_count * spec.width) as usize);
                for i in 0..got.len() {
                    let a = got.sample(i).unwrap();
                    let b = want.sample((rows * spec.width) as usize + i).unwrap();
                    assert_eq!(a.valid, b.valid);
                    match (a.value, b.value) {
                        (SampleValue::F32(a), SampleValue::F32(b)) => {
                            assert_eq!(a.to_bits(), b.to_bits())
                        }
                        (SampleValue::F64(a), SampleValue::F64(b)) => {
                            assert_eq!(a.to_bits(), b.to_bits())
                        }
                        (SampleValue::ComplexF32(ar, ai), SampleValue::ComplexF32(br, bi)) => {
                            assert_eq!((ar.to_bits(), ai.to_bits()), (br.to_bits(), bi.to_bits()));
                        }
                        (SampleValue::ComplexF64(ar, ai), SampleValue::ComplexF64(br, bi)) => {
                            assert_eq!((ar.to_bits(), ai.to_bits()), (br.to_bits(), bi.to_bits()));
                        }
                        (a, b) => assert_eq!(a, b),
                    }
                }
            }
            rows += batch.row_count;
        }
        if bypass || spec.compression == StreamingCompression::Raw {
            assert_eq!(
                rows as usize,
                ((idx * chunk_size + chunk.len()) / stride).min(spec.height as usize)
            );
        }
    }
    decoder.finish().unwrap();
    assert_eq!(rows, spec.height);
}

#[test]
fn chunked_rows_match_whole_block_bit_for_bit() {
    use SampleType::*;
    for &(sample_type, bands) in &[
        (Uint1, 1),
        (Uint4, 3),
        (Uint12, 1),
        (Int8, 1),
        (Uint8, 1),
        (Uint8, 3),
        (Uint16, 1),
        (Uint16, 3),
        (Int16, 2),
        (Uint32, 1),
        (Int32, 4),
        (Uint64, 1),
        (Int64, 3),
        (Float16, 1),
        (CInt16, 1),
        (CInt32, 3),
        (CFloat32, 1),
        (CFloat64, 1),
        (Float32, 1),
        (Float64, 3),
    ] {
        for byte_order in [ByteOrder::Little, ByteOrder::Big] {
            for predictor in [
                Predictor::None,
                Predictor::HorizontalInt,
                Predictor::FloatingPoint,
            ] {
                if !predictor.is_supported_for(sample_type) {
                    continue;
                }
                for &(codec, compression) in CODECS {
                    let spec = StreamingBlockSpec {
                        sample_type,
                        samples_per_pixel: bands,
                        byte_order,
                        predictor,
                        ..spec(compression)
                    };
                    let layout = whole_layout(spec, codec);
                    let n = sample_type
                        .row_bytes(spec.width as usize, bands as usize)
                        .unwrap()
                        * spec.height as usize;
                    let raw = encoded_bytes(n);
                    let compressed = compress(compression, &raw);
                    let expected =
                        decode_block(&compressed, &layout, &BlockDecodeOptions::new(spec.height))
                            .unwrap();
                    for (input, bypass) in [(&compressed, false), (&raw, true)] {
                        for chunk in [1, 37, 4096, 65536, input.len()] {
                            assert_parity(spec, input, bypass, &expected, chunk);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn short_output_and_decompressed_overrun_fail() {
    for &(_, codec) in CODECS {
        let spec = spec(codec);
        let bytes = encoded_bytes((spec.width * spec.height) as usize);
        let mut short = StreamingBlockDecoder::new(spec).unwrap();
        short.push_compressed(&compress(codec, &bytes[1..])).ok();
        assert!(short.finish().is_err());
        let extra = [bytes.as_slice(), &[0]].concat();
        let mut bypass = StreamingBlockDecoder::new(spec).unwrap();
        assert!(bypass.push_raw_decompressed(&extra).is_err());
        assert!(bypass.finish().is_err());
        if codec != StreamingCompression::Raw {
            let mut dec = StreamingBlockDecoder::new(spec).unwrap();
            assert!(dec.push_compressed(&compress(codec, &extra)).is_err());
            assert!(dec.finish().is_err());
        }
    }
}

#[test]
fn trailing_padding_matches_whole_block_in_same_or_later_push() {
    for &(codec, compression) in CODECS {
        let spec = spec(compression);
        let raw = encoded_bytes((spec.width * spec.height) as usize);
        let mut encoded = compress(compression, &raw);
        let split = encoded.len();
        encoded.extend([0xff; 40]);
        if compression == StreamingCompression::Zstd {
            for chunk_size in [encoded.len(), split] {
                let mut dec = StreamingBlockDecoder::new(spec).unwrap();
                assert!(
                    encoded
                        .chunks(chunk_size)
                        .try_for_each(|chunk| dec.push_compressed(chunk).map(drop))
                        .is_err()
                );
            }
        } else {
            let expected = decode_block(
                &encoded,
                &whole_layout(spec, codec),
                &BlockDecodeOptions::new(spec.height),
            )
            .unwrap();
            for chunk_size in [encoded.len(), split, 1] {
                assert_parity(spec, &encoded, false, &expected, chunk_size);
            }
        }
    }
}

#[test]
fn lzw_requires_initial_clear_and_accepts_exact_output_without_eoi() {
    let spec = StreamingBlockSpec {
        width: 1,
        height: 1,
        ..spec(StreamingCompression::Lzw)
    };
    // MSB-first 9-bit codes: literal 65 without CLEAR, then separately CLEAR + literal 65.
    let mut dec = StreamingBlockDecoder::new(spec).unwrap();
    dec.push_compressed(&[0x20]).unwrap();
    assert!(matches!(
        dec.push_compressed(&[0x80]),
        Err(CodecError::Lzw(_))
    ));
    let encoded = [0x80, 0x10, 0x40];
    let expected = decode_block(
        &encoded,
        &whole_layout(spec, Compression::Lzw),
        &BlockDecodeOptions::new(1),
    )
    .unwrap();
    assert_parity(spec, &encoded, false, &expected, 1);
}

#[cfg(feature = "deflate")]
#[test]
fn raw_deflate_accepts_split_header_and_trailing_bytes() {
    use std::io::Write;
    let spec = spec(StreamingCompression::Deflate);
    let raw = encoded_bytes((spec.width * spec.height) as usize);
    let mut encoder = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::fast());
    encoder.write_all(&raw).unwrap();
    let mut encoded = encoder.finish().unwrap();
    let split = encoded.len();
    encoded.extend_from_slice(&[0xfe, 0xff]);
    let expected = decode_block(
        &encoded,
        &whole_layout(spec, Compression::Deflate),
        &BlockDecodeOptions::new(spec.height),
    )
    .unwrap();
    for chunk_size in [1, split, encoded.len()] {
        assert_parity(spec, &encoded, false, &expected, chunk_size);
    }
    let wrapped = compress(spec.compression, &raw);
    let mut dec = StreamingBlockDecoder::new(spec).unwrap();
    dec.push_compressed(&wrapped[..wrapped.len() - 1]).unwrap();
    assert!(dec.finish().is_err());
}

#[cfg(feature = "zstd")]
#[test]
fn zstd_bounds_large_windows_before_initializing_tiny_tiles() {
    let spec = StreamingBlockSpec {
        width: 3,
        height: 1,
        ..spec(StreamingCompression::Zstd)
    };
    let expected = decode_block(
        &[42; 3],
        &whole_layout(spec, Compression::None),
        &BlockDecodeOptions::new(1),
    )
    .unwrap();
    // Unknown content size, 2 MiB, 8 MiB and 128 MiB advertised windows, final RLE block.
    for descriptor in [11 << 3, 13 << 3, 17 << 3] {
        let frame = [0x28, 0xb5, 0x2f, 0xfd, 0, descriptor, 27, 0, 0, 42];
        assert_parity(spec, &frame, false, &expected, 1);
    }
    // Single-segment frames use their declared content size as their window.
    for size in [1024u32, 1025, 128 << 20] {
        let header = [&[0x28, 0xb5, 0x2f, 0xfd, 0xa0][..], &size.to_le_bytes()].concat();
        let mut dec = StreamingBlockDecoder::new(spec).unwrap();
        if size == 1024 {
            assert!(matches!(
                dec.push_compressed(&header),
                Err(CodecError::SizeMismatch {
                    expected: 3,
                    got: 1024
                })
            ));
        } else {
            assert!(matches!(
                dec.push_compressed(&header),
                Err(CodecError::ZstdHeader(_))
            ));
        }
    }
}

#[cfg(not(all(feature = "deflate", feature = "zstd")))]
#[test]
fn disabled_compression_fails_at_construction() {
    for codec in [
        #[cfg(not(feature = "deflate"))]
        StreamingCompression::Deflate,
        #[cfg(not(feature = "zstd"))]
        StreamingCompression::Zstd,
    ] {
        assert!(matches!(
            StreamingBlockDecoder::new(spec(codec)),
            Err(CodecError::Unsupported(_))
        ));
    }
}

#[test]
fn large_chunks_cross_boundaries_and_emit_before_finish() {
    for &(codec, compression) in CODECS {
        let spec = StreamingBlockSpec {
            width: 251,
            height: 1111,
            ..spec(compression)
        };
        let raw = encoded_bytes((spec.width * spec.height) as usize);
        let encoded = compress(compression, &raw);
        let layout = whole_layout(spec, codec);
        let expected =
            decode_block(&encoded, &layout, &BlockDecodeOptions::new(spec.height)).unwrap();
        for chunk in [4096, 65536] {
            assert_parity(spec, &encoded, false, &expected, chunk);
        }
        // Last compressed byte closes the stream. Raw, DEFLATE and LZW must already emit rows.
        if compression != StreamingCompression::Zstd {
            let mut dec = StreamingBlockDecoder::new(spec).unwrap();
            assert!(
                dec.push_compressed(&encoded[..encoded.len() - 1])
                    .unwrap()
                    .is_some()
            );
        }
    }
}

#[cfg(feature = "zstd")]
#[test]
fn zstd_releases_rows_across_blocks_and_checks_the_trailer() {
    // 1 KiB match window, three 1 KiB raw blocks, unknown frame content size.
    let spec = StreamingBlockSpec {
        width: 1024,
        height: 3,
        ..spec(StreamingCompression::Zstd)
    };
    let mut dec = StreamingBlockDecoder::new(spec).unwrap();
    dec.push_compressed(&[0x28, 0xb5, 0x2f, 0xfd, 0, 0])
        .unwrap();
    for i in 0..3 {
        let block = [&[u8::from(i == 2), 0x20, 0][..], &[42; 1024]].concat();
        let batch = dec.push_compressed(&block).unwrap();
        if i == 1 {
            assert_eq!(batch.unwrap().row_count, 1);
        }
    }
    dec.finish().unwrap();

    // Same header, checksum flag, last RLE block of length 3.
    let spec = StreamingBlockSpec {
        width: 3,
        height: 1,
        ..spec
    };
    let mut dec = StreamingBlockDecoder::new(spec).unwrap();
    dec.push_compressed(&[0x28, 0xb5, 0x2f, 0xfd, 4, 0, 27, 0, 0, 42])
        .unwrap();
    assert!(dec.push_compressed(&[0; 4]).is_err());
}

#[test]
fn bypass_requires_no_compressor_and_rejects_mixed_input() {
    let spec = StreamingBlockSpec {
        width: 1,
        height: 2,
        ..spec(StreamingCompression::Lzw)
    };
    let mut dec = StreamingBlockDecoder::new(spec).unwrap();
    assert!(dec.push_compressed(&[]).unwrap().is_none());
    assert_eq!(
        dec.push_raw_decompressed(&[7]).unwrap().unwrap().row_count,
        1
    );
    assert!(dec.push_compressed(&[8]).is_err());
    assert!(dec.finish().is_err());
}

#[test]
fn highly_compressible_rows_span_inflate_buffers_and_lzw_phrases() {
    for &(codec, compression) in CODECS {
        let spec = StreamingBlockSpec {
            width: 97,
            height: 511,
            ..spec(compression)
        };
        let raw = vec![0x5a; (spec.width * spec.height) as usize];
        let encoded = compress(compression, &raw);
        let expected = decode_block(
            &encoded,
            &whole_layout(spec, codec),
            &BlockDecodeOptions::new(spec.height),
        )
        .unwrap();
        assert_parity(spec, &encoded, false, &expected, 1);
        assert_parity(spec, &encoded, false, &expected, encoded.len());
    }
}
