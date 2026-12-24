use super::*;

mod tiff_lzw;
use tiff_lzw::encode_tiff_lzw;

#[test]
fn hostile_tile_dimension_overflow_is_rejected_without_allocation() {
    // 2_147_418_113 * 2_147_549_185 * 1 * 4 wraps mod 2^64 to 4 bytes in release mode!
    let layout = BlockLayout {
        tile_width: 2_147_418_113,
        tile_height: 2_147_549_185,
        samples_per_pixel: 1,
        sample_type: SampleType::Float32,
        compression: Compression::None,
        predictor: Predictor::None,
        planar_config: PlanarConfig::Chunky,
        byte_order: ByteOrder::Little,
        photometric: 1,
        extra_samples: Vec::new(),
        is_stripped: false,
        ycbcr: None,
        jpeg_tables: None,
    };
    assert!(matches!(
        decode_tile(&[0u8; 4], &layout, None),
        Err(CodecError::SizeMismatch { .. })
    ));
}

#[test]
fn apply_alpha_band_to_tile_masks_zero_alpha_and_updates_stats() {
    let mut tile = DecodedTile {
        bands: vec![DecodedBand {
            width: 2,
            height: 2,
            data: BandData::U8 {
                data: vec![10u8, 20, 30, 40].into_boxed_slice(),
                nodata: None,
            },
            stats: BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: 10.0,
                max: 40.0,
            },
        }],
    };
    let alpha = DecodedBand {
        width: 2,
        height: 2,
        data: BandData::U8 {
            data: vec![255u8, 0, 255, 0].into_boxed_slice(),
            nodata: None,
        },
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 0.0,
            max: 255.0,
        },
    };
    apply_alpha_band_to_tile(&mut tile, &alpha);
    let b = &tile.bands[0];
    assert!(!b.stats.all_nodata);
    assert!(!b.stats.no_nodata);
    assert_eq!(b.data.get_f32(0), 10.0);
    assert!(b.data.get_f32(1).is_nan());
    assert_eq!(b.data.get_f32(2), 30.0);
    assert!(b.data.get_f32(3).is_nan());
}

#[test]
fn decode_mask_tile_undoes_horizontal_predictor_on_8bit_mask_and_gray_alpha_index() {
    // Horizontal-differenced opaque 4x2 8-bit mask: [255, 0, 0, 0] per row -> [255, 255, 255, 255]
    let mask_meta = MaskBlockLayout {
        tile_width: 4,
        tile_height: 2,
        bits_per_sample: 8,
        compression: Compression::None,
        predictor: Predictor::HorizontalInt,
    };
    let raw_diff = [255u8, 0, 0, 0, 0, 255, 0, 1];
    let decoded = decode_mask_tile(&raw_diff, &mask_meta).unwrap();
    assert_eq!(decoded, vec![255, 255, 255, 255, 0, 255, 255, 0]);

    // 2-band Gray+Alpha and 4-band RGBA ExtraSamples index detection
    assert_eq!(alpha_channel_index(2, &[2]), Some(1));
    assert_eq!(alpha_channel_index(4, &[1]), Some(3));
    assert_eq!(alpha_channel_index(4, &[0]), None);
    assert_eq!(
        alpha_channel(5, &[0, 2]),
        Some((4, AlphaKind::Unassociated))
    );
    assert_eq!(alpha_channel(5, &[1, 2]), Some((3, AlphaKind::Associated)));
}

#[test]
fn decode_tile_rows_clamps_partial_final_strip_stats_and_rgba_alpha() {
    // 2x5 stripped RGBA image with tile_height=4: final strip has actual_rows=1 (2 pixels = 8 bytes).
    // All alpha values in that 1 row are 255 (opaque), so stats must stay no_nodata=true
    // and min=100.0 (not polluted by zero-padded rows 1..4!).
    let layout = BlockLayout {
        tile_width: 2,
        tile_height: 4,
        samples_per_pixel: 4,
        sample_type: SampleType::Uint8,
        planar_config: PlanarConfig::Chunky,
        compression: Compression::None,
        predictor: Predictor::None,
        byte_order: ByteOrder::Little,
        photometric: 2,
        extra_samples: vec![2],
        jpeg_tables: None,
        is_stripped: true,
        ycbcr: None,
    };

    let raw_last_strip = [100u8, 120, 140, 255, 200, 210, 220, 255];
    let tile = decode_tile_rows(&raw_last_strip, &layout, None, 1).unwrap();
    assert_eq!(tile.bands[0].height, 1);
    assert_eq!(tile.bands[0].data.len(), 2);
    assert!(tile.bands[0].stats.no_nodata);
    assert_eq!(tile.bands[0].stats.min, 100.0);
    assert_eq!(tile.bands[0].stats.max, 200.0);
    assert_eq!(tile.bands[3].stats.min, 255.0);
}

#[test]
fn one_bit_mask_enforces_unpacked_byte_limit_and_recomputes_stats() {
    let huge_mask = MaskBlockLayout {
        tile_width: 32768,
        tile_height: 32768,
        bits_per_sample: 1,
        compression: Compression::None,
        predictor: Predictor::None,
    };
    assert!(
        matches!(
            decode_mask_tile(&[0u8], &huge_mask),
            Err(CodecError::SizeMismatch { .. })
        ),
        "32768x32768 1-bit mask unpacks to 1 GiB and must be rejected"
    );

    let mut slab = AlignedF32Slab::new_uninit(4);
    slab.as_mut_slice()
        .copy_from_slice(&[1.0, 10.0, 20.0, 999.0]);
    let mut tile = DecodedTile {
        bands: vec![DecodedBand {
            width: 2,
            height: 2,
            data: BandData::F32(slab),
            stats: BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: 1.0,
                max: 999.0,
            },
        }],
    };
    apply_mask_to_tile(&mut tile, &[0, 255, 255, 0]);
    assert!(!tile.bands[0].stats.all_nodata);
    assert!(!tile.bands[0].stats.no_nodata);
    assert_eq!(tile.bands[0].stats.min, 10.0);
    assert_eq!(tile.bands[0].stats.max, 20.0);

    apply_mask_to_tile(&mut tile, &[0, 0, 0, 0]);
    assert!(tile.bands[0].stats.all_nodata);
    assert!(tile.bands[0].stats.min.is_nan());
    assert!(tile.bands[0].stats.max.is_nan());
}

#[test]
fn masked_64bit_stats_round_once_from_the_integer() {
    // Rounding through f64 first would give 2^62 / 2^63 (bits 0x5e800000 / 0x5f000000).
    let i = (1i64 << 62) + (1 << 38) + 1;
    let u = (1u64 << 63) + (1 << 39) + 1;
    let band = |data: BandData| DecodedBand {
        width: 2,
        height: 1,
        data,
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 0.0,
            max: 0.0,
        },
    };
    let i64_band = || BandData::I64 {
        data: vec![i, 7].into(),
        nodata: None,
        valid: None,
    };
    let u64_band = || BandData::U64 {
        data: vec![u, 7].into(),
        nodata: None,
        valid: None,
    };
    let cases: [(&dyn Fn() -> BandData, u32); 2] =
        [(&i64_band, 0x5e80_0001), (&u64_band, 0x5f00_0001)];
    let alpha = band(BandData::U8 {
        data: vec![255, 0].into(),
        nodata: None,
    });
    for (data, bits) in cases {
        let mut masked = DecodedTile {
            bands: vec![band(data())],
        };
        apply_mask_to_tile(&mut masked, &[255, 0]);
        let mut alpha_masked = DecodedTile {
            bands: vec![band(data())],
        };
        apply_alpha_band_to_tile(&mut alpha_masked, &alpha);
        for tile in [masked, alpha_masked] {
            let stats = &tile.bands[0].stats;
            assert_eq!((stats.min.to_bits(), stats.max.to_bits()), (bits, bits));
        }
    }
}

#[test]
fn chunky_rgba_and_gray_alpha_ignore_gdal_nodata_on_alpha_channel() {
    let mut layout = BlockLayout {
        tile_width: 2,
        tile_height: 1,
        samples_per_pixel: 4,
        sample_type: SampleType::Uint8,
        planar_config: PlanarConfig::Chunky,
        compression: Compression::None,
        predictor: Predictor::None,
        byte_order: ByteOrder::Little,
        photometric: 2,
        extra_samples: vec![2],
        jpeg_tables: None,
        is_stripped: false,
        ycbcr: None,
    };
    // Pixel 0: opaque (R=10, G=20, B=30, A=255), Pixel 1: transparent (R=40, G=50, B=60, A=0)
    // With GDAL_NODATA = 255, opaque alpha=255 MUST NOT become NaN and blank pixel 0!
    // Nodata also replaces alpha as the validity of the colors, so pixel 1 stays (#3330).
    let raw_u8 = [10u8, 20, 30, 255, 40, 50, 60, 0];
    let tile_u8 = decode_tile(&raw_u8, &layout, Some(255.0)).unwrap();
    assert_eq!(tile_u8.bands[0].data.get_f32(0), 10.0);
    assert_eq!(tile_u8.bands[1].data.get_f32(0), 20.0);
    assert_eq!(tile_u8.bands[2].data.get_f32(0), 30.0);
    assert_eq!(tile_u8.bands[0].data.get_f32(1), 40.0);
    assert_eq!(tile_u8.bands[3].data.get_f32(1), 0.0);

    // Float32 Gray+Alpha with GDAL_NODATA = 1.0: opaque alpha=1.0 must stay opaque,
    // while color value 1.0 is masked to NaN.
    layout.samples_per_pixel = 2;
    layout.sample_type = SampleType::Float32;
    layout.photometric = 1;
    let mut raw_f32 = Vec::new();
    for v in [42.0f32, 1.0f32, 1.0f32, 1.0f32] {
        raw_f32.extend_from_slice(&v.to_le_bytes());
    }
    let tile_f32 = decode_tile(&raw_f32, &layout, Some(1.0)).unwrap();
    assert_eq!(tile_f32.bands[0].data.get_f32(0), 42.0);
    assert!(tile_f32.bands[0].data.get_f32(1).is_nan());

    // Float16 Gray+Alpha with GDAL_NODATA = -9999.0 (binary16 rounds to -10000.0).
    layout.sample_type = SampleType::Float16;
    let raw_f16: Vec<u8> = [42.0f32, 1.0, -9999.0, 1.0]
        .into_iter()
        .flat_map(|v| f32_to_f16_bits(v).to_le_bytes())
        .collect();
    let tile_f16 = decode_tile(&raw_f16, &layout, Some(-9999.0)).unwrap();
    assert_eq!(tile_f16.bands[0].data.get_f32(0), 42.0);
    assert!(tile_f16.bands[0].data.get_f32(1).is_nan());

    // CFloat32 Gray+Alpha with GDAL_NODATA = 5.0: (3,4) has amplitude 5.0 but must NOT be
    // masked; (5,0) matches the complex nodata rule and must become NaN.
    layout.sample_type = SampleType::CFloat32;
    let raw_cf32: Vec<u8> = [3.0f32, 4.0, 1.0, 0.0, 5.0, 0.0, 1.0, 0.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let tile_cf32 = decode_tile(&raw_cf32, &layout, Some(5.0)).unwrap();
    assert_eq!(tile_cf32.bands[0].data.get_f32(0), 5.0);
    assert!(tile_cf32.bands[0].data.get_f32(1).is_nan());
}

#[cfg(feature = "lerc")]
#[test]
fn parse_lerc_header_dims_respects_lerc1_and_lerc2_versions() {
    // LERC2 v2: 0..6 magic, 6..10 version=2, 10..14 height, 14..18 width (depth=1)
    let mut v2 = Vec::new();
    v2.extend_from_slice(b"Lerc2 ");
    v2.extend_from_slice(&2i32.to_le_bytes());
    v2.extend_from_slice(&256u32.to_le_bytes()); // height
    v2.extend_from_slice(&128u32.to_le_bytes()); // width
    v2.extend_from_slice(&32768u32.to_le_bytes()); // valid_pixel_count (must not be read as w/h)
    assert_eq!(parse_lerc_header_dims(&v2), Some((128, 256, 1)));

    // LERC2 v3: 10..14 checksum, 14..18 height, 18..22 width (depth=1)
    let mut v3 = Vec::new();
    v3.extend_from_slice(b"Lerc2 ");
    v3.extend_from_slice(&3i32.to_le_bytes());
    v3.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    v3.extend_from_slice(&64u32.to_le_bytes()); // height
    v3.extend_from_slice(&512u32.to_le_bytes()); // width
    v3.extend_from_slice(&32768u32.to_le_bytes());
    assert_eq!(parse_lerc_header_dims(&v3), Some((512, 64, 1)));

    // LERC2 v4: 10..14 checksum, 14..18 height, 18..22 width, 22..26 depth
    let mut v4 = Vec::new();
    v4.extend_from_slice(b"Lerc2 ");
    v4.extend_from_slice(&4i32.to_le_bytes());
    v4.extend_from_slice(&0u32.to_le_bytes());
    v4.extend_from_slice(&1u32.to_le_bytes()); // partial strip height=1
    v4.extend_from_slice(&256u32.to_le_bytes()); // width=256
    v4.extend_from_slice(&3u32.to_le_bytes()); // depth=3 RGB
    assert_eq!(parse_lerc_header_dims(&v4), Some((256, 1, 3)));

    // Crafted LERC2 v4 OOM attempt: height = 100_000_000, width = 1, depth = 1
    let mut v4_oom = Vec::new();
    v4_oom.extend_from_slice(b"Lerc2 ");
    v4_oom.extend_from_slice(&4i32.to_le_bytes());
    v4_oom.extend_from_slice(&0u32.to_le_bytes());
    v4_oom.extend_from_slice(&100_000_000u32.to_le_bytes());
    v4_oom.extend_from_slice(&1u32.to_le_bytes());
    v4_oom.extend_from_slice(&1u32.to_le_bytes());
    assert_eq!(parse_lerc_header_dims(&v4_oom), Some((1, 100_000_000, 1)));

    // LERC1 with 9-byte prefix + NUL (no trailing space)
    let mut v1 = Vec::new();
    v1.extend_from_slice(b"CntZImage\0");
    v1.extend_from_slice(&11i32.to_le_bytes()); // version
    v1.extend_from_slice(&8i32.to_le_bytes()); // image_type
    v1.extend_from_slice(&1024u32.to_le_bytes()); // height
    v1.extend_from_slice(&2048u32.to_le_bytes()); // width
    assert_eq!(parse_lerc_header_dims(&v1), Some((2048, 1024, 1)));
}

#[cfg(feature = "deflate")]
#[test]
fn decompress_gzip_limited_handles_small_cap_and_hostile_isize_trailer() {
    // Must not panic when max_out_bytes < 4096 or == 0.
    let gz = compress_gzip(b"hello cogzilla").unwrap();
    assert_eq!(decompress_gzip_limited(&gz, 64).unwrap(), b"hello cogzilla");
    assert!(matches!(
        decompress_gzip_limited(&gz, 4),
        Err(CodecError::OutputLimitExceeded { limit: 4 })
    ));
    assert!(matches!(
        decompress_gzip_limited(&gz, 0),
        Err(CodecError::OutputLimitExceeded { limit: 0 })
    ));
    // Invalid header reports Deflate error.
    assert!(matches!(
        decompress_gzip_limited(b"not-a-gzip-stream", 64),
        Err(CodecError::Deflate(_))
    ));
    // Hostile 18-byte gzip header with 0xFFFF_FFFF ISIZE trailer must fail cleanly without OOM.
    let mut hostile = [0u8; 18];
    hostile[0] = 0x1f;
    hostile[1] = 0x8b;
    hostile[14..18].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        decompress_gzip_limited(&hostile, 64 * 1024 * 1024),
        Err(CodecError::Deflate(_))
    ));
}

#[cfg(feature = "brotli")]
#[test]
fn compress_and_decompress_brotli_roundtrip_and_limit() {
    let payload = b"cogzilla brotli roundtrip test payload ".repeat(64);
    let br = compress_brotli(&payload).unwrap();
    assert!(br.len() < payload.len());
    assert_eq!(
        decompress_brotli_limited(&br, payload.len()).unwrap(),
        payload
    );
    assert!(matches!(
        decompress_brotli_limited(&br, 16),
        Err(CodecError::OutputLimitExceeded { limit: 16 })
    ));
    assert!(matches!(
        decompress_brotli_limited(&br, 0),
        Err(CodecError::OutputLimitExceeded { limit: 0 })
    ));
    // Invalid/corrupt brotli payload reports Brotli error.
    let corrupt = [0xFFu8; 32];
    assert!(matches!(
        decompress_brotli_limited(&corrupt, 1024),
        Err(CodecError::Brotli(_))
    ));
}

#[test]
fn typed_codec_helpers_report_unsupported_when_feature_disabled() {
    let sample = b"cogzilla";
    #[cfg(not(feature = "deflate"))]
    {
        assert!(matches!(
            compress_gzip(sample),
            Err(CodecError::Unsupported(_))
        ));
        assert!(matches!(
            compress_zlib(sample),
            Err(CodecError::Unsupported(_))
        ));
        assert!(matches!(
            decompress_gzip_limited(sample, 64),
            Err(CodecError::Unsupported(_))
        ));
    }
    #[cfg(not(feature = "brotli"))]
    {
        assert!(matches!(
            compress_brotli(sample),
            Err(CodecError::Unsupported(_))
        ));
        assert!(matches!(
            decompress_brotli_limited(sample, 64),
            Err(CodecError::Unsupported(_))
        ));
    }
    #[cfg(not(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32"))))]
    {
        assert!(matches!(
            compress_zstd(sample, 3),
            Err(CodecError::Unsupported(_))
        ));
    }
    let _ = sample;
}

#[cfg(all(feature = "deflate", feature = "zstd"))]
#[test]
fn inflate_into_zstd_into_and_scratch_reuse_roundtrip_and_bounds() {
    let payload: Vec<u8> = (0..1024u32).flat_map(|v| v.to_le_bytes()).collect();
    let gz = compress_gzip(&payload).unwrap();
    let zl = compress_zlib(&payload).unwrap();
    #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
    let zs = compress_zstd(&payload, 3).unwrap();

    with_codec_scratch(|scratch| {
        let dst = scratch.resize_zeroed(payload.len());
        let n_gz = inflate_into(&gz, dst, DeflateWrapper::Gzip).unwrap();
        assert_eq!(&dst[..n_gz], payload.as_slice());

        let dst = scratch.resize_zeroed(payload.len());
        let n_zl = inflate_into(&zl, dst, DeflateWrapper::Zlib).unwrap();
        assert_eq!(&dst[..n_zl], payload.as_slice());

        #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
        {
            let dst = scratch.resize_zeroed(payload.len());
            let n_zs = zstd_into(&zs, dst).unwrap();
            assert_eq!(&dst[..n_zs], payload.as_slice());
        }

        // Oversized frame must be refused before decompressing without over-allocating.
        let tiny = scratch.resize_zeroed(16);
        #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
        assert!(matches!(
            zstd_into(&zs, tiny),
            Err(CodecError::SizeMismatch { expected: 16, got }) if got == payload.len()
        ));
        assert!(inflate_into(&gz, tiny, DeflateWrapper::Gzip).is_err());
        assert!(inflate_into(&zl, tiny, DeflateWrapper::Zlib).is_err());

        // Truncated/corrupt zstd headers report ZstdHeader, not Deflate.
        assert!(matches!(
            zstd_into(&[0, 1], tiny),
            Err(CodecError::ZstdHeader(_))
        ));
        assert!(matches!(
            zstd_into(&[0, 0, 0, 0], tiny),
            Err(CodecError::ZstdHeader(_))
        ));

        // Re-entrant with_codec_scratch falls back safely without panicking.
        with_codec_scratch(|inner| {
            let d = inner.resize_zeroed(payload.len());
            assert_eq!(
                inflate_into(&zl, d, DeflateWrapper::Zlib).unwrap(),
                payload.len()
            );
            #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
            assert_eq!(zstd_into(&zs, d).unwrap(), payload.len());
        });
    });

    // Oversized (>4 MiB) scratch allocation is shrunk back to 1 MiB on drop, and cleared on entry.
    with_codec_scratch(|scratch| {
        let _ = scratch.resize_zeroed(5 * 1024 * 1024);
    });
    with_codec_scratch(|scratch| {
        assert!(scratch.as_vec_mut().is_empty());
        assert!(scratch.as_vec_mut().capacity() <= 4 * 1024 * 1024);
    });

    // Direct owned-vec helpers roundtrip and reject hostile headers before allocating.
    assert_eq!(
        inflate_to_vec(&gz, payload.len(), DeflateWrapper::Gzip).unwrap(),
        payload
    );
    assert_eq!(
        inflate_to_vec(&zl, payload.len(), DeflateWrapper::Zlib).unwrap(),
        payload
    );
    #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
    assert_eq!(zstd_to_vec(&zs, payload.len()).unwrap(), payload);
    assert!(matches!(
        zstd_to_vec(&[0, 1], 128 * 1024 * 1024),
        Err(CodecError::ZstdHeader(_))
    ));
}

#[cfg(feature = "deflate")]
fn build_test_png(
    width: u32,
    height: u32,
    color_type: u8,
    filtered_scanlines: &[u8],
    plte: Option<&[u8]>,
    trns: Option<&[u8]>,
) -> Vec<u8> {
    let mut out = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let push_chunk = |buf: &mut Vec<u8>, tag: [u8; 4], data: &[u8]| {
        buf.extend_from_slice(&(data.len() as u32).to_be_bytes());
        buf.extend_from_slice(&tag);
        buf.extend_from_slice(data);
        let mut h = crc32fast::Hasher::new();
        h.update(&tag);
        h.update(data);
        buf.extend_from_slice(&h.finalize().to_be_bytes());
    };
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = color_type;
    push_chunk(&mut out, *b"IHDR", &ihdr);
    if let Some(p) = plte {
        push_chunk(&mut out, *b"PLTE", p);
    }
    if let Some(t) = trns {
        push_chunk(&mut out, *b"tRNS", t);
    }
    let zlib = compress_zlib(filtered_scanlines).unwrap();
    // Split across 2 IDAT chunks to exercise multi-IDAT concatenation.
    let mid = zlib.len() / 2;
    push_chunk(&mut out, *b"IDAT", &zlib[..mid]);
    push_chunk(&mut out, *b"IDAT", &zlib[mid..]);
    push_chunk(&mut out, *b"IEND", &[]);
    out
}

#[cfg(feature = "deflate")]
#[test]
fn png_decoder_handles_all_row_filters_indexed_trns_and_rejects_corrupt_crc() {
    // 5x5 RGBA image where rows use filters 0 (None), 1 (Sub), 2 (Up), 3 (Avg), 4 (Paeth).
    let w = 4usize;
    let h = 5usize;
    let bpp = 4usize;
    let mut raw_rgba = Vec::with_capacity(w * h * bpp);
    for y in 0..h {
        for x in 0..w {
            raw_rgba.push(((x * 40 + y * 20) & 0xFF) as u8);
            raw_rgba.push(((x * 15 + y * 50) & 0xFF) as u8);
            raw_rgba.push(((x * 70 + y * 10) & 0xFF) as u8);
            raw_rgba.push(if y == 4 && x == 3 { 0 } else { 255 });
        }
    }
    let mut filtered = Vec::with_capacity(h * (1 + w * bpp));
    for y in 0..h {
        let filter = y as u8;
        filtered.push(filter);
        let cur = &raw_rgba[y * w * bpp..(y + 1) * w * bpp];
        let prev = if y > 0 {
            &raw_rgba[(y - 1) * w * bpp..y * w * bpp]
        } else {
            &[][..]
        };
        for i in 0..w * bpp {
            let left = if i >= bpp { cur[i - bpp] } else { 0 };
            let up = if !prev.is_empty() { prev[i] } else { 0 };
            let up_left = if i >= bpp && !prev.is_empty() {
                prev[i - bpp]
            } else {
                0
            };
            let pred = match filter {
                0 => 0,
                1 => left,
                2 => up,
                3 => ((left as u16 + up as u16) >> 1) as u8,
                4 => {
                    let p = left as i32 + up as i32 - up_left as i32;
                    let pa = (p - left as i32).abs();
                    let pb = (p - up as i32).abs();
                    let pc = (p - up_left as i32).abs();
                    if pa <= pb && pa <= pc {
                        left
                    } else if pb <= pc {
                        up
                    } else {
                        up_left
                    }
                }
                _ => unreachable!(),
            };
            filtered.push(cur[i].wrapping_sub(pred));
        }
    }
    let mut png_bytes = build_test_png(w as u32, h as u32, 6, &filtered, None, None);
    let dec = decode_png_image(&png_bytes).unwrap();
    assert_eq!(dec.width, 4);
    assert_eq!(dec.height, 5);
    assert_eq!(dec.channels, 4);
    assert_eq!(dec.pixels, raw_rgba);

    // Corrupt a byte inside the PNG and verify CRC check catches it cleanly.
    png_bytes[20] ^= 0xFF;
    assert!(matches!(
        decode_png_image(&png_bytes),
        Err(CodecError::Png(_))
    ));

    // Indexed color_type=3 with PLTE + tRNS
    let plte = [10u8, 20, 30, 200, 100, 50];
    let trns = [0u8, 255];
    let indexed_filtered = [0u8, 0, 1, 0, 1, 0]; // 2x2
    let idx_png = build_test_png(2, 2, 3, &indexed_filtered, Some(&plte), Some(&trns));
    let dec_idx = decode_png_image(&idx_png).unwrap();
    assert_eq!(dec_idx.channels, 4);
    assert_eq!(
        dec_idx.pixels,
        vec![
            10, 20, 30, 0, 200, 100, 50, 255, 200, 100, 50, 255, 10, 20, 30, 0
        ]
    );
}

#[cfg(feature = "deflate")]
#[test]
fn decode_terrain_tile_roundtrips_terrarium_and_terrainrgb_with_nodata() {
    // 2x1 Terrarium RGBA PNG: pixel 0 = 4392.125 m (Mt. Rainier), pixel 1 = nodata (alpha=0)
    // Terrarium: v = 4392.125 + 32768 = 37160.125 -> R=145, G=40, B=32
    let elev = 4392.125f32;
    let v = elev as f64 + 32768.0;
    let r = (v / 256.0).floor() as u8;
    let g = (v.floor() as u32 & 0xFF) as u8;
    let b = ((v - v.floor()) * 256.0).floor() as u8;
    let filtered = [0u8, r, g, b, 255, 0, 0, 0, 0];
    let png = build_test_png(2, 1, 6, &filtered, None, None);
    let (w, h, band) =
        decode_terrain_tile(&png, ImageFormatHint::Png, TerrainEncoding::Terrarium).unwrap();
    assert_eq!((w, h), (2, 1));
    assert!((band.data.get_f32(0) - elev).abs() < 1e-3);
    assert!(band.data.get_f32(1).is_nan());
    assert!(!band.stats.all_nodata);
    assert!(!band.stats.no_nodata);

    // 2x1 Terrain-RGB RGB PNG: pixel 0 = 1234.5 m -> raw = (1234.5 + 10000) * 10 = 112345
    let raw_trgb: u32 = 112_345;
    let trgb_filtered = [
        0u8,
        ((raw_trgb >> 16) & 0xFF) as u8,
        ((raw_trgb >> 8) & 0xFF) as u8,
        (raw_trgb & 0xFF) as u8,
        1,
        134,
        160, // 100000 * 0.1 - 10000 = 0.0 m
    ];
    let png_trgb = build_test_png(2, 1, 2, &trgb_filtered, None, None);
    let (_, _, band_trgb) =
        decode_terrain_tile(&png_trgb, ImageFormatHint::Png, TerrainEncoding::TerrainRgb).unwrap();
    assert!((band_trgb.data.get_f32(0) - 1234.5).abs() < 1e-3);
    assert!((band_trgb.data.get_f32(1) - 0.0).abs() < 1e-3);
    assert!(band_trgb.stats.no_nodata);
}

#[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
#[test]
fn decompress_zstd_limited_roundtrip_and_bounds() {
    let payload = b"cogzilla pmtiles zstd directory payload ".repeat(32);
    let zs = compress_zstd(&payload, 3).unwrap();
    assert_eq!(
        decompress_zstd_limited(&zs, payload.len()).unwrap(),
        payload
    );
    assert!(decompress_zstd_limited(&zs, 16).is_err());
    assert!(decompress_zstd_limited(&zs, 0).is_err());
}

/// Hand-assemble a Zstd frame (RFC 8878) from raw blocks of `block` bytes, with or without a
/// declared `Frame_Content_Size`. Independent of any encoder, so it works on both backends.
#[cfg(feature = "zstd")]
fn zstd_raw_frame(payload: &[u8], known_size: bool, block: usize) -> Vec<u8> {
    let mut frame = vec![0x28, 0xB5, 0x2F, 0xFD];
    if known_size {
        // Single_Segment_flag + 4-byte Frame_Content_Size.
        frame.push(0xA0);
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    } else {
        // No Frame_Content_Size; Window_Descriptor 0x50 = 1 MiB window.
        frame.extend_from_slice(&[0x00, 0x50]);
    }
    if payload.is_empty() {
        // Last_Block = 1, Block_Type = 0 (Raw_Block), Block_Size = 0.
        frame.extend_from_slice(&[0x01, 0x00, 0x00]);
        return frame;
    }
    let chunks: Vec<&[u8]> = payload.chunks(block).collect();
    for (i, chunk) in chunks.iter().enumerate() {
        let last = u32::from(i + 1 == chunks.len());
        let header = ((chunk.len() as u32) << 3) | last; // Block_Type 0 = Raw_Block
        frame.extend_from_slice(&header.to_le_bytes()[..3]);
        frame.extend_from_slice(chunk);
    }
    frame
}

#[cfg(feature = "zstd")]
#[test]
fn decompress_zstd_limited_reports_limit_not_corruption_2767() {
    let payload: Vec<u8> = (0..20_000u32).map(|i| (i % 251) as u8).collect();
    let len = payload.len();
    for (known_size, block) in [(true, len), (true, 3_000), (false, len), (false, 3_000)] {
        let frame = zstd_raw_frame(&payload, known_size, block);
        let ctx = format!("known_size={known_size} block={block}");
        assert_eq!(
            decompress_zstd_limited(&frame, len).unwrap(),
            payload,
            "{ctx}"
        );
        assert_eq!(
            decompress_zstd_limited(&frame, len + 1).unwrap(),
            payload,
            "{ctx}"
        );
        for max in [len - 1, len / 2, 1, 0] {
            let err = decompress_zstd_limited(&frame, max).unwrap_err();
            assert!(
                matches!(err, CodecError::OutputLimitExceeded { limit } if limit == max),
                "{ctx} max={max}: {err:?}"
            );
            assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{ctx} max={max}");
        }

        // Genuine corruption stays `Corrupt`, with room to spare and at a tight cap alike.
        let mut bad_block = frame.clone();
        let first_block = if known_size { 9 } else { 6 };
        bad_block[first_block] |= 0x06; // Block_Type 3 = Reserved
        let truncated = &frame[..frame.len() - 100];
        for (what, bytes) in [
            ("bad magic", &b"not-a-zstd-frame"[..]),
            ("short", &frame[..3]),
            ("reserved block type", &bad_block[..]),
            ("truncated", truncated),
        ] {
            let err = decompress_zstd_limited(bytes, len).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::Corrupt, "{ctx} {what}: {err:?}");
        }
        // Corrupt/truncated headers stay Corrupt even at max_out_bytes == 0.
        for (what, bytes) in [
            ("bad magic", &b"not-a-zstd-frame"[..]),
            ("short", &frame[..3]),
        ] {
            let err0 = decompress_zstd_limited(bytes, 0).unwrap_err();
            assert_eq!(
                err0.kind(),
                ErrorKind::Corrupt,
                "{ctx} {what} max=0: {err0:?}"
            );
        }
    }

    // Valid empty frames succeed at max_out_bytes == 0.
    for known_size in [true, false] {
        let empty = zstd_raw_frame(&[], known_size, 1);
        assert!(
            decompress_zstd_limited(&empty, 0).unwrap().is_empty(),
            "empty known_size={known_size} at max=0"
        );
    }

    // Single-segment frame declaring > 128 MiB must report
    // OutputLimitExceeded rather than ZstdHeader on both C and pure-Rust backends.
    let mut huge_decl = vec![0x28, 0xB5, 0x2F, 0xFD, 0xA0];
    huge_decl.extend_from_slice(&(256u32 * 1024 * 1024).to_le_bytes());
    huge_decl.extend_from_slice(&[0x01, 0x00, 0x00]);
    let err = decompress_zstd_limited(&huge_decl, 1024).unwrap_err();
    assert!(
        matches!(err, CodecError::OutputLimitExceeded { limit: 1024 }),
        "huge declared single-segment frame: {err:?}"
    );
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);

    // RFC 8878 §3.1.1.1.1: reserved FHD bit 0x08 must be rejected as Corrupt before
    // comparing declared Frame_Content_Size against max_out_bytes == 0.
    let valid_1b = [0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x01, 0x09, 0x00, 0x00, 0x41];
    let reserved_bit_1b = [0x28, 0xB5, 0x2F, 0xFD, 0x28, 0x01, 0x09, 0x00, 0x00, 0x41];
    let err_valid = decompress_zstd_limited(&valid_1b, 0).unwrap_err();
    assert!(
        matches!(err_valid, CodecError::OutputLimitExceeded { limit: 0 }),
        "valid 1B frame at max=0: {err_valid:?}"
    );
    let err_reserved = decompress_zstd_limited(&reserved_bit_1b, 0).unwrap_err();
    assert_eq!(
        err_reserved.kind(),
        ErrorKind::Corrupt,
        "reserved-bit 1B frame at max=0: {err_reserved:?}"
    );
}

#[cfg(any(feature = "deflate", feature = "brotli", feature = "zstd"))]
#[test]
fn limited_decompressors_agree_on_limit_and_corruption_kinds_2767() {
    type Limited = fn(&[u8], usize) -> Result<Vec<u8>, CodecError>;
    let payload: Vec<u8> = (0..20_000u32).map(|i| (i % 251) as u8).collect();
    let len = payload.len();
    let mut cases: Vec<(&str, Vec<u8>, Vec<u8>, Limited)> = Vec::new();
    #[cfg(feature = "deflate")]
    cases.push((
        "gzip",
        compress_gzip(&payload).unwrap(),
        compress_gzip(&[]).unwrap(),
        decompress_gzip_limited,
    ));
    #[cfg(feature = "brotli")]
    cases.push((
        "brotli",
        compress_brotli(&payload).unwrap(),
        compress_brotli(&[]).unwrap(),
        decompress_brotli_limited,
    ));
    #[cfg(feature = "zstd")]
    cases.push((
        "zstd",
        zstd_raw_frame(&payload, false, 3_000),
        zstd_raw_frame(&[], false, 1),
        decompress_zstd_limited,
    ));
    #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
    cases.push((
        "zstd-encoder",
        compress_zstd(&payload, 3).unwrap(),
        compress_zstd(&[], 3).unwrap(),
        decompress_zstd_limited,
    ));
    for (name, stream, empty_stream, decode) in cases {
        assert_eq!(decode(&stream, len).unwrap(), payload, "{name}");
        assert!(decode(&empty_stream, 0).unwrap().is_empty(), "{name} empty");
        for max in [len - 1, 0] {
            let err = decode(&stream, max).unwrap_err();
            assert!(
                matches!(err, CodecError::OutputLimitExceeded { limit } if limit == max),
                "{name} max={max}: {err:?}"
            );
            assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{name} max={max}");
        }
        for bytes in [&b"not-a-valid-stream"[..], &stream[..stream.len() / 2]] {
            let err = decode(bytes, len).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::Corrupt, "{name}: {err:?}");
        }
        let err0 = decode(b"not-a-valid-stream", 0).unwrap_err();
        assert_eq!(err0.kind(), ErrorKind::Corrupt, "{name} max=0: {err0:?}");
    }
}

#[cfg(feature = "deflate")]
#[test]
fn compress_zlib_into_and_zstd_into_reuse_buffers_and_roundtrip() {
    let mut buf = Vec::new();
    for n in [0usize, 1, 17, 1024, 65536] {
        let src: Vec<u8> = (0..n).map(|i| ((i * 13) ^ (i >> 5)) as u8).collect();
        compress_zlib_into(&src, &mut buf).unwrap();
        let mut dec = vec![0u8; n.max(1)];
        let got = inflate_into(&buf, &mut dec[..n], DeflateWrapper::Zlib).unwrap();
        assert_eq!(got, n);
        assert_eq!(&dec[..n], &src[..]);

        #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
        {
            compress_zstd_into(&src, 3, &mut buf).unwrap();
            let got_z = zstd_into(&buf, &mut dec[..n]).unwrap();
            assert_eq!(got_z, n);
            assert_eq!(&dec[..n], &src[..]);
        }
        #[cfg(not(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32"))))]
        {
            assert!(matches!(
                compress_zstd_into(&src, 3, &mut buf),
                Err(CodecError::Unsupported(_))
            ));
        }
    }
}

#[test]
fn terrain_encoding_parse_display_and_from_str() {
    assert_eq!(TerrainEncoding::Terrarium.as_str(), "terrarium");
    assert_eq!(TerrainEncoding::TerrainRgb.as_str(), "terrainrgb");
    assert_eq!(TerrainEncoding::Terrarium.to_string(), "terrarium");
    assert_eq!(TerrainEncoding::TerrainRgb.to_string(), "terrainrgb");

    for (raw, expected) in [
        ("terrarium", TerrainEncoding::Terrarium),
        ("  TERRARIUM ", TerrainEncoding::Terrarium),
        ("terrainrgb", TerrainEncoding::TerrainRgb),
        ("terrain-rgb", TerrainEncoding::TerrainRgb),
        ("Terrain-RGB", TerrainEncoding::TerrainRgb),
        ("mapbox", TerrainEncoding::TerrainRgb),
        (" MapBox\t", TerrainEncoding::TerrainRgb),
    ] {
        assert_eq!(TerrainEncoding::parse(raw), Some(expected), "raw={raw:?}");
        assert_eq!(
            raw.parse::<TerrainEncoding>().unwrap(),
            expected,
            "raw={raw:?}"
        );
    }

    for bad in ["", "   ", "png", "dem", "terrain_rgb"] {
        assert_eq!(TerrainEncoding::parse(bad), None, "bad={bad:?}");
        assert!(bad.parse::<TerrainEncoding>().is_err(), "bad={bad:?}");
    }
}

#[test]
fn compression_codec_roundtrip_and_max_bytes_rejection() {
    let payload = b"cogzilla unified CompressionCodec payload -- repeated text ".repeat(32);

    let codecs: &[(CompressionCodec, i32)] = &[
        #[cfg(feature = "deflate")]
        (CompressionCodec::Deflate, 6),
        #[cfg(feature = "deflate")]
        (CompressionCodec::Gzip, 6),
        #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
        (CompressionCodec::Zstd, 3),
        #[cfg(feature = "brotli")]
        (CompressionCodec::Brotli, 4),
    ];

    for &(codec, level) in codecs {
        let compressed = codec.compress(&payload, level).unwrap();
        assert!(!compressed.is_empty(), "{codec:?} produced empty stream");

        // Exact and larger caps succeed.
        assert_eq!(
            codec.decompress(&compressed, payload.len()).unwrap(),
            payload,
            "{codec:?} exact-cap roundtrip"
        );
        assert_eq!(
            codec.decompress(&compressed, payload.len() * 4).unwrap(),
            payload,
            "{codec:?} generous-cap roundtrip"
        );

        // Smaller cap and zero cap reject with CodecError.
        let err_small: CodecError = codec.decompress(&compressed, 16).unwrap_err();
        assert!(
            !err_small.to_string().is_empty(),
            "{codec:?} small-cap error should have display text"
        );
        let err_zero: CodecError = codec.decompress(&compressed, 0).unwrap_err();
        assert!(
            !err_zero.to_string().is_empty(),
            "{codec:?} zero-cap error should have display text"
        );
    }

    #[cfg(not(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32"))))]
    {
        assert!(matches!(
            CompressionCodec::Zstd.compress(&payload, 3),
            Err(CodecError::Unsupported(_))
        ));
    }

    #[cfg(not(feature = "deflate"))]
    {
        assert!(matches!(
            CompressionCodec::Deflate.compress(&payload, 6),
            Err(CodecError::Unsupported(_))
        ));
        assert!(matches!(
            CompressionCodec::Deflate.decompress(&payload, 64),
            Err(CodecError::Unsupported(_))
        ));
    }

    #[cfg(not(feature = "brotli"))]
    {
        assert!(matches!(
            CompressionCodec::Brotli.compress(&payload, 4),
            Err(CodecError::Unsupported(_))
        ));
        assert!(matches!(
            CompressionCodec::Brotli.decompress(&payload, 64),
            Err(CodecError::Unsupported(_))
        ));
    }
}

/// Minimal PackBits literal encoder for codec regression tests.
fn encode_packbits_literals(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for chunk in data.chunks(128) {
        out.push((chunk.len() - 1) as u8);
        out.extend_from_slice(chunk);
    }
    out
}

#[test]
fn short_tile_and_strip_decodes_return_size_mismatch_1190() {
    let tile_w = 256u32;
    let tile_h = 256u32;
    let full_len = (tile_w * tile_h) as usize;
    let half_len = full_len / 2;
    let full_raw: Vec<u8> = (0..full_len)
        .map(|i| (((i * 31) ^ (i >> 3)) % 251 + 1) as u8)
        .collect();
    let half_raw = &full_raw[..half_len];

    let make_layout =
        |compression: Compression, predictor: Predictor, is_stripped: bool| BlockLayout {
            tile_width: tile_w,
            tile_height: tile_h,
            samples_per_pixel: 1,
            sample_type: SampleType::Uint8,
            compression,
            predictor,
            planar_config: PlanarConfig::Chunky,
            byte_order: ByteOrder::Little,
            photometric: 1,
            extra_samples: Vec::new(),
            jpeg_tables: None,
            is_stripped,
            ycbcr: None,
        };

    // 1. LZW: halved TileByteCounts (truncated stream) and valid short stream (with EOI)
    // must both return SizeMismatch, for both Predictor::None and Predictor::HorizontalInt,
    // and for both tiled and stripped layouts.
    let lzw_full = encode_tiff_lzw(&full_raw);
    let lzw_halved = &lzw_full[..lzw_full.len() / 2];
    let lzw_short_eoi = encode_tiff_lzw(half_raw);

    for is_stripped in [false, true] {
        for pred in [Predictor::None, Predictor::HorizontalInt] {
            let layout = make_layout(Compression::Lzw, pred, is_stripped);
            assert!(
                decode_tile(&lzw_full, &layout, None).is_ok(),
                "valid full LZW tile should decode (stripped={is_stripped}, pred={pred:?})"
            );
            assert!(
                matches!(
                    decode_tile(lzw_halved, &layout, None),
                    Err(CodecError::SizeMismatch { expected, got })
                        if expected == full_len && got < full_len
                ),
                "halved LZW stream must fail with SizeMismatch (stripped={is_stripped}, pred={pred:?})"
            );
            assert!(
                matches!(
                    decode_tile(&lzw_short_eoi, &layout, None),
                    Err(CodecError::SizeMismatch { expected, got })
                        if expected == full_len && got == half_len
                ),
                "short EOI LZW stream must fail with SizeMismatch (stripped={is_stripped}, pred={pred:?})"
            );
        }
    }

    // 2. Deflate: valid stream decoding to half a tile must return SizeMismatch.
    #[cfg(feature = "deflate")]
    {
        let deflate_full = CompressionCodec::Deflate.compress(&full_raw, 6).unwrap();
        let deflate_half = CompressionCodec::Deflate.compress(half_raw, 6).unwrap();
        for is_stripped in [false, true] {
            for pred in [Predictor::None, Predictor::HorizontalInt] {
                let layout = make_layout(Compression::Deflate, pred, is_stripped);
                assert!(decode_tile(&deflate_full, &layout, None).is_ok());
                assert!(
                    matches!(
                        decode_tile(&deflate_half, &layout, None),
                        Err(CodecError::SizeMismatch { expected, got })
                            if expected == full_len && got == half_len
                    ),
                    "short Deflate stream must fail with SizeMismatch (stripped={is_stripped}, pred={pred:?})"
                );
            }
        }
    }

    // 3. Zstd: valid stream decoding to half a tile must return SizeMismatch.
    #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
    {
        let zstd_full = CompressionCodec::Zstd.compress(&full_raw, 3).unwrap();
        let zstd_half = CompressionCodec::Zstd.compress(half_raw, 3).unwrap();
        for is_stripped in [false, true] {
            for pred in [Predictor::None, Predictor::HorizontalInt] {
                let layout = make_layout(Compression::Zstd, pred, is_stripped);
                assert!(decode_tile(&zstd_full, &layout, None).is_ok());
                assert!(
                    matches!(
                        decode_tile(&zstd_half, &layout, None),
                        Err(CodecError::SizeMismatch { expected, got })
                            if expected == full_len && got == half_len
                    ),
                    "short Zstd stream must fail with SizeMismatch (stripped={is_stripped}, pred={pred:?})"
                );
            }
        }
    }

    // 4. Uncompressed and PackBits: short tiled AND short stripped payloads must return SizeMismatch.
    let packbits_full = encode_packbits_literals(&full_raw);
    let packbits_half = encode_packbits_literals(half_raw);
    for is_stripped in [false, true] {
        let raw_layout = make_layout(Compression::None, Predictor::None, is_stripped);
        assert!(decode_tile(&full_raw, &raw_layout, None).is_ok());
        assert!(matches!(
            decode_tile(half_raw, &raw_layout, None),
            Err(CodecError::SizeMismatch { expected, got })
                if expected == full_len && got == half_len
        ));

        let pb_layout = make_layout(Compression::PackBits, Predictor::None, is_stripped);
        assert!(decode_tile(&packbits_full, &pb_layout, None).is_ok());
        assert!(matches!(
            decode_tile(&packbits_half, &pb_layout, None),
            Err(CodecError::SizeMismatch { expected, got })
                if expected == full_len && got == half_len
        ));
    }

    // 5. Valid partial final strips (exact actual_rows < tile_height) continue to decode cleanly.
    let strip_w = 32u32;
    let rows_per_strip = 16u32;
    let actual_rows = 5u32;
    let partial_len = (strip_w * actual_rows) as usize;
    let partial_raw: Vec<u8> = (0..partial_len)
        .map(|i| ((i * 7) % 250 + 1) as u8)
        .collect();
    let make_strip_layout = |compression: Compression| BlockLayout {
        tile_width: strip_w,
        tile_height: rows_per_strip,
        samples_per_pixel: 1,
        sample_type: SampleType::Uint8,
        compression,
        predictor: Predictor::None,
        planar_config: PlanarConfig::Chunky,
        byte_order: ByteOrder::Little,
        photometric: 1,
        extra_samples: Vec::new(),
        jpeg_tables: None,
        is_stripped: true,
        ycbcr: None,
    };

    #[allow(unused_mut)] // Only the feature-gated pushes below need it.
    let mut strip_cases: Vec<(Compression, Vec<u8>)> = vec![
        (Compression::None, partial_raw.clone()),
        (
            Compression::PackBits,
            encode_packbits_literals(&partial_raw),
        ),
        (Compression::Lzw, encode_tiff_lzw(&partial_raw)),
    ];
    #[cfg(feature = "deflate")]
    strip_cases.push((
        Compression::Deflate,
        CompressionCodec::Deflate.compress(&partial_raw, 6).unwrap(),
    ));
    #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
    strip_cases.push((
        Compression::Zstd,
        CompressionCodec::Zstd.compress(&partial_raw, 3).unwrap(),
    ));

    for (comp, encoded) in strip_cases {
        let layout = make_strip_layout(comp);
        let tile = decode_tile_rows(&encoded, &layout, None, actual_rows).unwrap();
        assert_eq!(tile.bands[0].width, strip_w);
        assert_eq!(tile.bands[0].height, actual_rows);
        for (i, &px) in partial_raw.iter().enumerate() {
            assert_eq!(tile.bands[0].data.get_f32(i), f32::from(px));
        }
    }

    // 6. Internal mask tiles also reject short decodes instead of zero-filling transparency.
    let mask_raw = vec![255u8; 16 * 16];
    let mask_half = &mask_raw[..16 * 8];
    let make_mask = |compression: Compression| MaskBlockLayout {
        tile_width: 16,
        tile_height: 16,
        bits_per_sample: 8,
        compression,
        predictor: Predictor::None,
    };
    assert!(matches!(
        decode_mask_tile(mask_half, &make_mask(Compression::None)),
        Err(CodecError::SizeMismatch {
            expected: 256,
            got: 128
        })
    ));
    assert!(matches!(
        decode_mask_tile(&encode_tiff_lzw(mask_half), &make_mask(Compression::Lzw)),
        Err(CodecError::SizeMismatch {
            expected: 256,
            got: 128
        })
    ));
    assert!(matches!(
        decode_mask_tile(
            &encode_packbits_literals(mask_half),
            &make_mask(Compression::PackBits)
        ),
        Err(CodecError::SizeMismatch {
            expected: 256,
            got: 128
        })
    ));
    #[cfg(feature = "deflate")]
    assert!(matches!(
        decode_mask_tile(
            &CompressionCodec::Deflate.compress(mask_half, 6).unwrap(),
            &make_mask(Compression::Deflate)
        ),
        Err(CodecError::SizeMismatch {
            expected: 256,
            got: 128
        })
    ));
    #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
    assert!(matches!(
        decode_mask_tile(
            &CompressionCodec::Zstd.compress(mask_half, 3).unwrap(),
            &make_mask(Compression::Zstd)
        ),
        Err(CodecError::SizeMismatch {
            expected: 256,
            got: 128
        })
    ));
}

#[test]
fn decode_tile_rejects_unsupported_predictor_for_sample_type() {
    let make_layout = |sample_type: SampleType, predictor: Predictor| BlockLayout {
        tile_width: 8,
        tile_height: 4,
        samples_per_pixel: 1,
        sample_type,
        compression: Compression::None,
        predictor,
        planar_config: PlanarConfig::Chunky,
        byte_order: ByteOrder::Little,
        photometric: 1,
        extra_samples: Vec::new(),
        is_stripped: false,
        ycbcr: None,
        jpeg_tables: None,
    };

    // Predictor 3 (floating-point) is unsupported on all integer & complex-int sample types.
    for (st, expected_substr) in [
        (SampleType::Uint1, "uint1"),
        (SampleType::Uint4, "uint4"),
        (SampleType::Uint8, "uint8"),
        (SampleType::Int8, "int8"),
        (SampleType::Uint12, "uint12"),
        (SampleType::Uint16, "uint16"),
        (SampleType::Int16, "int16"),
        (SampleType::Uint32, "uint32"),
        (SampleType::Int32, "int32"),
        (SampleType::Uint64, "uint64"),
        (SampleType::Int64, "int64"),
        (SampleType::CInt16, "cint16"),
        (SampleType::CInt32, "cint32"),
    ] {
        let layout = make_layout(st, Predictor::FloatingPoint);
        let bytes = vec![0u8; st.row_bytes(8, 1).unwrap() * 4];
        let err = decode_tile(&bytes, &layout, None).unwrap_err();
        assert!(
            matches!(err, CodecError::Unsupported(_)),
            "expected CodecError::Unsupported for predictor 3 on {st:?}, got {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains("predictor 3") && msg.contains(expected_substr),
            "error message must name both predictor and sample type, got: {msg}"
        );
    }

    // Predictor 2 (horizontal differencing) is unsupported on 1-, 4-, and 12-bit packed types.
    for (st, expected_substr) in [
        (SampleType::Uint1, "1-bit"),
        (SampleType::Uint4, "4-bit"),
        (SampleType::Uint12, "12-bit"),
    ] {
        let layout = make_layout(st, Predictor::HorizontalInt);
        let bytes = vec![0u8; st.row_bytes(8, 1).unwrap() * 4];
        let err = decode_tile(&bytes, &layout, None).unwrap_err();
        assert!(
            matches!(err, CodecError::Unsupported(_)),
            "expected CodecError::Unsupported for predictor 2 on {st:?}, got {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains("predictor 2") && msg.contains(expected_substr),
            "error message must name both predictor and bit depth, got: {msg}"
        );
    }

    // Mask tiles: 1-bit masks reject predictors 2 & 3; 8-bit masks reject predictor 3.
    for (bps, pred, pred_str, type_str) in [
        (1u16, Predictor::HorizontalInt, "predictor 2", "1-bit"),
        (1u16, Predictor::FloatingPoint, "predictor 3", "1-bit"),
        (8u16, Predictor::FloatingPoint, "predictor 3", "uint8"),
    ] {
        let mask = MaskBlockLayout {
            tile_width: 8,
            tile_height: 4,
            bits_per_sample: bps,
            compression: Compression::None,
            predictor: pred,
        };
        let bytes = vec![0u8; if bps == 1 { 4 } else { 32 }];
        let err = decode_mask_tile(&bytes, &mask).unwrap_err();
        let msg = err.to_string();
        assert!(
            matches!(err, CodecError::Unsupported(_))
                && msg.contains(pred_str)
                && msg.contains(type_str),
            "expected Unsupported naming {pred_str} and {type_str}, got: {msg}"
        );
    }

    // Valid combinations continue to decode cleanly.
    for (st, pred) in [
        (SampleType::Uint8, Predictor::HorizontalInt),
        (SampleType::Uint16, Predictor::HorizontalInt),
        (SampleType::Int32, Predictor::HorizontalInt),
        (SampleType::Float16, Predictor::FloatingPoint),
        (SampleType::Float32, Predictor::FloatingPoint),
        (SampleType::Float64, Predictor::FloatingPoint),
        (SampleType::CFloat32, Predictor::FloatingPoint),
        (SampleType::CFloat64, Predictor::FloatingPoint),
    ] {
        let layout = make_layout(st, pred);
        let bytes = vec![0u8; st.row_bytes(8, 1).unwrap() * 4];
        decode_tile(&bytes, &layout, None)
            .unwrap_or_else(|e| panic!("expected {pred:?} on {st:?} to succeed, got {e:?}"));
    }
}

#[test]
fn codec_error_kind_classifies_every_variant() {
    let cases: &[(CodecError, ErrorKind)] = &[
        (CodecError::Deflate("bad stream".into()), ErrorKind::Corrupt),
        (CodecError::Brotli("bad stream".into()), ErrorKind::Corrupt),
        (CodecError::Zstd(1), ErrorKind::Corrupt),
        (
            CodecError::ZstdHeader("truncated frame"),
            ErrorKind::Corrupt,
        ),
        (CodecError::Lzw("invalid code"), ErrorKind::Corrupt),
        (CodecError::Jpeg("bad SOI".into()), ErrorKind::Corrupt),
        (CodecError::Png("bad CRC".into()), ErrorKind::Corrupt),
        (CodecError::Webp, ErrorKind::Corrupt),
        (CodecError::Lerc("bad header".into()), ErrorKind::Corrupt),
        (CodecError::Jxl("bad codestream".into()), ErrorKind::Corrupt),
        (
            CodecError::Unsupported("compression 99".into()),
            ErrorKind::Unsupported,
        ),
        (
            CodecError::SizeMismatch {
                expected: 64,
                got: 32,
            },
            ErrorKind::Corrupt,
        ),
        (
            CodecError::OutputLimitExceeded { limit: 1024 },
            ErrorKind::LimitExceeded,
        ),
    ];

    for (err, expected) in cases {
        assert_eq!(err.kind(), *expected, "unexpected kind for {err:?}");
    }
}

#[test]
fn packbits_decodes_literals_repeats_noop_and_rejects_truncated_runs() {
    // Mixed PackBits stream:
    //   0x02 (literal 3 bytes): 10, 20, 30
    //   0x80 (-128 = no-op, skipped)
    //   0xFD (-3 => repeat 1 - (-3) = 4 times): 0xAA
    //   0x00 (literal 1 byte): 99
    let stream = [0x02u8, 10, 20, 30, 0x80, 0xFD, 0xAA, 0x00, 99];
    let mut dst = [0u8; 8];
    let n = decode_packbits(&stream, &mut dst).unwrap();
    assert_eq!(n, 8);
    assert_eq!(dst, [10, 20, 30, 0xAA, 0xAA, 0xAA, 0xAA, 99]);

    // Repeat run longer than remaining dst clamps safely without OOB.
    let overflow_repeat = [0xF0u8, 0x55]; // repeat 17 times into 4-byte dst
    let mut small = [0u8; 4];
    assert_eq!(decode_packbits(&overflow_repeat, &mut small).unwrap(), 4);
    assert_eq!(small, [0x55; 4]);

    // Truncated literal run (header claims 5 bytes, only 2 present) -> Err(CodecError::Deflate)
    let trunc_lit = [0x04u8, 1, 2];
    assert!(matches!(
        decode_packbits(&trunc_lit, &mut dst),
        Err(CodecError::Deflate(_))
    ));

    // Truncated repeat run (missing value byte after -2 header) -> Err(CodecError::Deflate)
    let trunc_rep = [0xFEu8];
    assert!(matches!(
        decode_packbits(&trunc_rep, &mut dst),
        Err(CodecError::Deflate(_))
    ));
}

#[test]
fn decompress_output_limit_and_corrupt_streams_across_codecs() {
    let payload = b"cogzilla deterministic codec limit & corruption test payload ".repeat(16);

    #[cfg(feature = "deflate")]
    {
        // Gzip exact boundary vs off-by-one OutputLimitExceeded
        let gz = compress_gzip(&payload).unwrap();
        assert_eq!(
            decompress_gzip_limited(&gz, payload.len()).unwrap(),
            payload
        );
        assert!(matches!(
            decompress_gzip_limited(&gz, payload.len() - 1),
            Err(CodecError::OutputLimitExceeded { limit }) if limit == payload.len() - 1
        ));
        // Truncated gzip & corrupted CRC32 trailer
        assert!(matches!(
            decompress_gzip_limited(&gz[..gz.len() / 2], payload.len()),
            Err(CodecError::Deflate(_))
        ));
        let mut corrupt_gz = gz.clone();
        let crc_idx = corrupt_gz.len() - 6;
        corrupt_gz[crc_idx] ^= 0xFF;
        assert!(matches!(
            decompress_gzip_limited(&corrupt_gz, payload.len()),
            Err(CodecError::Deflate(_))
        ));

        // Zlib truncated & corrupted Adler-32 trailer
        let zl = compress_zlib(&payload).unwrap();
        assert!(matches!(
            CompressionCodec::Deflate.decompress(&zl[..zl.len() / 2], payload.len()),
            Err(CodecError::Deflate(_))
        ));
        let mut corrupt_zl = zl.clone();
        let adler_idx = corrupt_zl.len() - 1;
        corrupt_zl[adler_idx] ^= 0xFF;
        assert!(matches!(
            CompressionCodec::Deflate.decompress(&corrupt_zl, payload.len()),
            Err(CodecError::Deflate(_))
        ));
    }

    #[cfg(feature = "brotli")]
    {
        let br = compress_brotli(&payload).unwrap();
        assert_eq!(brotli_to_vec(&br, payload.len()).unwrap(), payload);
        assert!(matches!(
            brotli_to_vec(&br, payload.len() - 1),
            Err(CodecError::OutputLimitExceeded { limit }) if limit == payload.len() - 1
        ));
        assert!(matches!(
            decompress_brotli_limited(&br, payload.len() - 1),
            Err(CodecError::OutputLimitExceeded { limit }) if limit == payload.len() - 1
        ));
        // Truncated brotli stream
        assert!(matches!(
            brotli_to_vec(&br[..br.len() / 2], payload.len()),
            Err(CodecError::Brotli(_))
        ));
    }

    #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
    {
        let zs = compress_zstd(&payload, 3).unwrap();
        assert!(decompress_zstd_limited(&zs, payload.len() - 1).is_err());
        assert!(decompress_zstd_limited(&zs[..zs.len() / 2], payload.len()).is_err());
        let mut corrupt_zs = zs.clone();
        let last = corrupt_zs.len() - 1;
        corrupt_zs[last] ^= 0xFF;
        assert!(decompress_zstd_limited(&corrupt_zs, payload.len()).is_err());
    }

    // Suppress unused variable warning when compiled with --no-default-features.
    let _ = &payload;
}

#[test]
fn corrupt_jpeg_and_deflate_errors_use_display_formatting() {
    #[cfg(feature = "jpeg")]
    {
        let err = decode_jpeg_image(b"not a valid jpeg").unwrap_err();
        let msg = err.to_string();
        assert!(!msg.is_empty(), "JPEG error display should be non-empty");
        assert!(
            !msg.contains("FormatStatic(") && !msg.contains("Format(\""),
            "JPEG error should use Display rather than Debug dump: {msg}"
        );
    }

    #[cfg(feature = "deflate")]
    {
        // Valid zlib header (0x78, 0x9c) followed by corrupt compressed payload.
        let corrupt_zlib = [0x78u8, 0x9c, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00];
        let err = CompressionCodec::Deflate
            .decompress(&corrupt_zlib, 64)
            .unwrap_err();
        let msg = err.to_string();
        assert!(!msg.is_empty(), "Deflate error display should be non-empty");
        assert!(
            !msg.contains("BadData")
                && !msg.contains("InsufficientSpace")
                && !msg.contains("Zlib")
                && !msg.contains("Gzip"),
            "Deflate error should use Display and lowercase wrapper label rather than Debug dump: {msg}"
        );
    }
}

#[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
#[test]
fn zstd_prefix_into_matches_full_decode_and_handles_fallbacks() {
    let payload: Vec<u8> = (0usize..(512 * 1024))
        .map(|i| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xFF) as u8)
        .collect();
    let compressed = compress_zstd(&payload, 3).unwrap();

    // 1. Decoding the first 64 KiB from a 128 KiB compressed prefix matches full decode exactly.
    let prefix = &compressed[..compressed.len().min(128 * 1024)];
    let mut dst = vec![0u8; 64 * 1024];
    assert_eq!(
        zstd_prefix_into(prefix, &mut dst, Some(payload.len())).unwrap(),
        Some(dst.len())
    );
    assert_eq!(dst, payload[..64 * 1024]);

    // 2. Truncated prefix returns Ok(None) for clean fallback.
    let mut big = vec![0u8; 256 * 1024];
    assert_eq!(
        zstd_prefix_into(&compressed[..64], &mut big, Some(payload.len())).unwrap(),
        None
    );

    // 3. Concatenated multi-frame (fcs < expected) returns Ok(None) rather than SizeMismatch.
    let mut two_frames = compress_zstd(&payload[..128 * 1024], 1).unwrap();
    two_frames.extend_from_slice(&compress_zstd(&payload[128 * 1024..256 * 1024], 1).unwrap());
    let mut out = vec![0u8; 64 * 1024];
    assert_eq!(
        zstd_prefix_into(&two_frames, &mut out, Some(256 * 1024)).unwrap(),
        None
    );

    // 4. Declared frame size exceeding expected returns Err(SizeMismatch).
    assert!(matches!(
        zstd_prefix_into(prefix, &mut dst, Some(payload.len() - 1)),
        Err(CodecError::SizeMismatch { .. })
    ));
}

#[cfg(feature = "zstd")]
#[test]
fn zstd_prefix_into_decodes_single_segment_prefix_on_all_backends() {
    // Build a valid RFC 8878 single-segment Zstd frame with FCS = 128 KiB and two 64 KiB Raw blocks.
    // Magic (4) + FHD (1: Single_Segment=1, FCS_Flag=2 -> 4-byte FCS, Checksum=0) + FCS (4) = 9 bytes.
    let block0: Vec<u8> = (0usize..65_536)
        .map(|i| ((i * 13 + 7) & 0xFF) as u8)
        .collect();
    let total_len: u32 = 131_072;
    let mut frame_prefix = Vec::with_capacity(9 + 3 + block0.len());
    frame_prefix.extend_from_slice(&[0x28, 0xB5, 0x2F, 0xFD]);
    frame_prefix.push((2 << 6) | 0x20); // FCS_Flag=2 (4B), Single_Segment=1, Checksum=0
    frame_prefix.extend_from_slice(&total_len.to_le_bytes());
    // Block 0 header: Last_Block=0, Block_Type=0 (Raw), Block_Size=65536
    let bh0: u32 = (block0.len() as u32) << 3;
    frame_prefix.extend_from_slice(&bh0.to_le_bytes()[..3]);
    frame_prefix.extend_from_slice(&block0);
    // Deliberately omit block 1 (simulating a narrowed HTTP Range prefix GET).

    assert!(zstd_prefix_supported());
    let mut dst = vec![0u8; 65_536];
    assert_eq!(
        zstd_prefix_into(&frame_prefix, &mut dst, Some(total_len as usize)).unwrap(),
        Some(65_536)
    );
    assert_eq!(dst, block0);

    // Incomplete frame header (6 bytes < 9-byte header) must return Ok(None), not Err.
    assert_eq!(
        zstd_prefix_into(&frame_prefix[..6], &mut dst, Some(total_len as usize)).unwrap(),
        None
    );
}

#[cfg(feature = "deflate")]
#[test]
fn gzip_multi_member_concatenated_and_empty_members() {
    let m1 = compress_gzip(b"first-member:").unwrap();
    let m2 = compress_gzip(b"second-member:").unwrap();
    let m3 = compress_gzip(b"third-member").unwrap();
    let empty = compress_gzip(b"").unwrap();

    // Multi-member concatenation across CompressionCodec::Gzip, decompress_gzip_limited,
    // inflate_into, and inflate_to_vec.
    let mut three = Vec::new();
    three.extend_from_slice(&m1);
    three.extend_from_slice(&m2);
    three.extend_from_slice(&m3);
    let expected = b"first-member:second-member:third-member";

    assert_eq!(
        CompressionCodec::Gzip
            .decompress(&three, expected.len())
            .unwrap(),
        expected
    );
    assert_eq!(
        decompress_gzip_limited(&three, expected.len()).unwrap(),
        expected
    );
    assert_eq!(
        inflate_to_vec(&three, expected.len(), DeflateWrapper::Gzip).unwrap(),
        expected
    );
    let mut dst = vec![0u8; expected.len() + 8];
    let n = inflate_into(&three, &mut dst, DeflateWrapper::Gzip).unwrap();
    assert_eq!(&dst[..n], expected);

    // Concatenated empty members decode to empty output.
    let mut two_empty = Vec::new();
    two_empty.extend_from_slice(&empty);
    two_empty.extend_from_slice(&empty);
    assert_eq!(
        CompressionCodec::Gzip.decompress(&two_empty, 0).unwrap(),
        b""
    );
    assert_eq!(decompress_gzip_limited(&two_empty, 16).unwrap(), b"");
    assert_eq!(
        inflate_into(&two_empty, &mut [], DeflateWrapper::Gzip).unwrap(),
        0
    );

    // Empty members interspersed with non-empty members.
    let mut mixed = Vec::new();
    mixed.extend_from_slice(&empty);
    mixed.extend_from_slice(&m1);
    mixed.extend_from_slice(&empty);
    mixed.extend_from_slice(&m3);
    mixed.extend_from_slice(&empty);
    let expected_mixed = b"first-member:third-member";
    assert_eq!(
        CompressionCodec::Gzip
            .decompress(&mixed, expected_mixed.len())
            .unwrap(),
        expected_mixed
    );
    assert_eq!(
        inflate_to_vec(&mixed, expected_mixed.len(), DeflateWrapper::Gzip).unwrap(),
        expected_mixed
    );
}

#[cfg(feature = "deflate")]
#[test]
fn gzip_multi_member_cumulative_output_limit_and_bomb_protection() {
    // Two members whose individual sizes fit under the limit, but cumulative size exceeds it.
    let chunk = vec![b'A'; 12_000];
    let member = compress_gzip(&chunk).unwrap();
    let mut two_members = Vec::new();
    two_members.extend_from_slice(&member);
    two_members.extend_from_slice(&member);

    // Exact cumulative boundary succeeds.
    let decoded = CompressionCodec::Gzip
        .decompress(&two_members, 24_000)
        .unwrap();
    assert_eq!(decoded.len(), 24_000);

    // Off-by-one below cumulative total fails with SizeMismatch / OutputLimitExceeded.
    assert!(matches!(
        CompressionCodec::Gzip.decompress(&two_members, 23_999),
        Err(CodecError::SizeMismatch {
            expected: 23_999,
            ..
        })
    ));
    assert!(matches!(
        decompress_gzip_limited(&two_members, 23_999),
        Err(CodecError::OutputLimitExceeded { limit: 23_999 })
    ));
    assert!(matches!(
        inflate_to_vec(&two_members, 23_999, DeflateWrapper::Gzip),
        Err(CodecError::SizeMismatch {
            expected: 23_999,
            got: 24_000,
        })
    ));

    // Limit equal to first member still rejects when second member emits bytes.
    assert!(matches!(
        CompressionCodec::Gzip.decompress(&two_members, 12_000),
        Err(CodecError::SizeMismatch {
            expected: 12_000,
            ..
        })
    ));
    assert!(matches!(
        decompress_gzip_limited(&two_members, 12_000),
        Err(CodecError::OutputLimitExceeded { limit: 12_000 })
    ));

    // Multi-member decompression bomb: 64 members * 64 KiB = 4 MiB total, capped at 100 KiB.
    let bomb_chunk = vec![0u8; 64 * 1024];
    let bomb_member = compress_gzip(&bomb_chunk).unwrap();
    let mut bomb = Vec::with_capacity(bomb_member.len() * 64);
    for _ in 0..64 {
        bomb.extend_from_slice(&bomb_member);
    }
    assert!(matches!(
        CompressionCodec::Gzip.decompress(&bomb, 100 * 1024),
        Err(CodecError::SizeMismatch {
            expected: 102_400,
            ..
        })
    ));
    assert!(matches!(
        decompress_gzip_limited(&bomb, 100 * 1024),
        Err(CodecError::OutputLimitExceeded { limit: 102_400 })
    ));
}

#[cfg(feature = "deflate")]
#[test]
fn gzip_multi_member_corrupt_second_member_propagates_error() {
    let m1 = compress_gzip(b"valid-first").unwrap();
    let m2 = compress_gzip(b"second-payload").unwrap();

    // 1. Trailing non-gzip garbage after a valid first member.
    let mut trailing_garbage = m1.clone();
    trailing_garbage.extend_from_slice(b"not-a-gzip-member");
    assert!(matches!(
        CompressionCodec::Gzip.decompress(&trailing_garbage, 1024),
        Err(CodecError::Deflate(_))
    ));
    assert!(matches!(
        decompress_gzip_limited(&trailing_garbage, 1024),
        Err(CodecError::Deflate(_))
    ));
    assert!(matches!(
        inflate_to_vec(&trailing_garbage, 1024, DeflateWrapper::Gzip),
        Err(CodecError::Deflate(_))
    ));

    // 2. Truncated second member:
    //    - truncated mid-stream with generous cap propagates Deflate error,
    //    - truncated second header propagates Deflate error even when cap equals member 1's length.
    let mut truncated_second_body = m1.clone();
    truncated_second_body.extend_from_slice(&m2[..m2.len() / 2]);
    assert!(matches!(
        CompressionCodec::Gzip.decompress(&truncated_second_body, 1024),
        Err(CodecError::Deflate(_))
    ));
    let mut truncated_second_header = m1.clone();
    truncated_second_header.extend_from_slice(&m2[..5]);
    assert!(matches!(
        CompressionCodec::Gzip.decompress(&truncated_second_header, b"valid-first".len()),
        Err(CodecError::Deflate(_))
    ));
    assert!(matches!(
        inflate_to_vec(
            &truncated_second_header,
            b"valid-first".len(),
            DeflateWrapper::Gzip
        ),
        Err(CodecError::Deflate(_))
    ));

    // 3. Corrupted CRC32 trailer in the second member.
    let mut bad_crc_second = m1.clone();
    let mut m2_bad_crc = m2.clone();
    let crc_idx = m2_bad_crc.len() - 6;
    m2_bad_crc[crc_idx] ^= 0xFF;
    bad_crc_second.extend_from_slice(&m2_bad_crc);
    assert!(matches!(
        CompressionCodec::Gzip.decompress(&bad_crc_second, 1024),
        Err(CodecError::Deflate(_))
    ));
    assert!(matches!(
        decompress_gzip_limited(&bad_crc_second, 1024),
        Err(CodecError::Deflate(_))
    ));
    assert!(matches!(
        inflate_to_vec(&bad_crc_second, 1024, DeflateWrapper::Gzip),
        Err(CodecError::Deflate(_))
    ));
}

#[cfg(feature = "zstd")]
#[test]
fn zstd_complete_frames_and_checksums_2971() {
    const A: &[u8] = b"\x28\xb5\x2f\xfd\x20\x01\x09\0\0A";
    const B: &[u8] = b"\x28\xb5\x2f\xfd\x20\x01\x09\0\0B";
    // Low 32 bits of XXH64("A", 0), little endian.
    const VALID: &[u8] = b"\x28\xb5\x2f\xfd\x24\x01\x09\0\0A\x84\xb6\x95\xd0";
    const BAD: &[u8] = b"\x28\xb5\x2f\xfd\x24\x01\x09\0\0A\0\0\0\0";
    let pure = pure_zstd_limited;
    for stream in [
        [A, B].concat(),
        [VALID, B].concat(),
        [A, b"\x50\x2a\x4d\x18\x01\0\0\0!", B].concat(),
        [A, &zstd_raw_frame(b"B", false, 1)].concat(),
    ] {
        assert_eq!(pure(&stream, 2).unwrap(), b"AB");
        assert_eq!(zstd_to_vec(&stream, 2).unwrap(), b"AB");
        assert_eq!(decompress_zstd_limited(&stream, 2).unwrap(), b"AB");
        assert!(pure(&stream, 1).is_err());
        assert!(zstd_into(&stream, &mut [0; 1]).is_err());
        assert!(matches!(
            decompress_zstd_limited(&stream, 1),
            Err(CodecError::OutputLimitExceeded { limit: 1 })
        ));
    }
    for stream in [
        BAD.to_vec(),
        [A, BAD].concat(),
        [A, &B[..9]].concat(),
        [A, b"garbage"].concat(),
        [A, &VALID[..13]].concat(),
        [A, b"\x50\x2a\x4d\x18\x01\0\0\0"].concat(),
    ] {
        assert!(pure(&stream, 2).is_err());
        assert!(zstd_into(&stream, &mut [0; 2]).is_err());
        assert!(decompress_zstd_limited(&stream, 2).is_err());
    }
}

#[cfg(feature = "zstd")]
#[test]
fn exact_and_prefix_have_distinct_completion_contracts() {
    let codec = CompressionCodec::Zstd;
    let src = zstd_raw_frame(b"abcdefgh", true, 4);
    let full = codec.decode_exact(&src, 8).unwrap();
    assert_eq!(full, b"abcdefgh");
    assert!(codec.decode_exact(&src, 9).is_err());
    assert!(codec.decode_exact(&src, 7).is_err());
    let leading = &src[..16];
    assert!(codec.decode_exact(leading, 8).is_err());
    for end in 1..=4 {
        let prefix = codec.decode_prefix(leading, end, 8).unwrap().unwrap();
        assert_eq!(prefix.decoded_end(), end);
        assert_eq!(prefix.expected_total(), 8);
        assert_eq!(prefix.bytes(), &full[..end]);
    }
    for end in [5, 8, 9] {
        assert!(codec.decode_prefix(leading, end, 8).unwrap().is_none());
    }
}

#[cfg(feature = "lerc")]
#[test]
fn unmasked_lerc_preserves_decoder_samples_2971() {
    // Constant zero LERC2 v4, 2x1, with just the first pixel valid.
    for (sample_type, tag, checksum) in [
        (SampleType::Uint8, 1, 0x1b095f01u32),
        (SampleType::Float32, 6, 0x7a096401),
    ] {
        let mut blob = b"Lerc2 \x04\0\0\0".to_vec();
        blob.extend(checksum.to_le_bytes());
        for field in [1i32, 2, 1, 1, 8, 75, tag] {
            blob.extend(field.to_le_bytes());
        }
        blob.extend([0; 24]); // max error, min, max
        blob.extend([5, 0, 0, 0, 1, 0, 0x80, 0, 0x80]); // RLE validity mask
        let layout = BlockLayout {
            tile_width: 2,
            tile_height: 1,
            samples_per_pixel: 1,
            sample_type,
            compression: Compression::Lerc,
            predictor: Predictor::None,
            planar_config: PlanarConfig::Chunky,
            byte_order: ByteOrder::Little,
            photometric: 1,
            extra_samples: vec![],
            is_stripped: false,
            ycbcr: None,
            jpeg_tables: None,
        };
        let raw = decode_tile_rows_exact_unmasked(&blob, &layout, Some(255.), 1).unwrap();
        let masked = decode_tile_rows_exact(&blob, &layout, Some(255.), 1).unwrap();
        assert_eq!(raw.bands[0].data.get_f32(0), 0.);
        assert_eq!(raw.bands[0].data.get_f32(1), 0.);
        assert_eq!(masked.bands[0].data.get_f32(0), 0.);
        assert!(masked.bands[0].data.get_f32(1).is_nan());
    }
}

#[cfg(feature = "jpeg")]
#[test]
fn tiff_rgb_preserves_raw_components_with_and_without_adobe_transform_zero() {
    // One 8x8 MCU with unit quantization and constant RGB components.
    let mut jpeg = b"\xff\xd8\xff\xee\x00\x0eAdobe\x00\x64\0\0\0\0\0".to_vec();
    jpeg.extend([0xff, 0xdb, 0, 67, 0]);
    jpeg.extend([1; 64]);
    jpeg.extend([
        0xff, 0xc0, 0, 17, 8, 0, 8, 0, 8, 3, b'R', 0x11, 0, b'G', 0x11, 0, b'B', 0x11, 0,
    ]);
    // DC categories 0 and 4, AC end-of-block only.
    jpeg.extend([0xff, 0xc4, 0, 39, 0, 1, 1]);
    jpeg.extend([0; 14]);
    jpeg.extend([0, 4, 0x10, 1]);
    jpeg.extend([0; 16]);
    jpeg.extend([0xff, 0xda, 0, 12, 3, b'R', 0, b'G', 0, b'B', 0, 0, 63, 0]);
    jpeg.extend([0x28, 0x4e, 0xff, 0xd9]); // DC values 0, +8, -8
    for adobe in [true, false] {
        if !adobe {
            jpeg.drain(2..18);
        }
        let mut raw = [0; 8 * 8 * 3];
        decode_jpeg_into_buf(&jpeg, 8, 8, 3, 2, &mut raw).unwrap();
        assert_eq!(raw.as_slice(), [128, 129, 127].repeat(64));
    }
}

#[cfg(feature = "lerc")]
#[test]
fn lerc_binary_alpha_expands_validity_and_preserves_data_mask() {
    let layout = BlockLayout {
        tile_width: 2,
        tile_height: 1,
        samples_per_pixel: 2,
        sample_type: SampleType::Uint8,
        compression: Compression::Lerc,
        predictor: Predictor::None,
        planar_config: PlanarConfig::Chunky,
        byte_order: ByteOrder::Little,
        photometric: 1,
        extra_samples: vec![2],
        is_stripped: false,
        ycbcr: None,
        jpeg_tables: None,
    };
    for all_valid in [false, true] {
        // Constant gray 42, depth 1, LERC2 v4. Optional RLE mask marks only pixel zero valid.
        let mut blob = b"Lerc2 \x04\0\0\0".to_vec();
        blob.extend([0; 4]);
        let (valid, size) = if all_valid { (2, 70) } else { (1, 75) };
        for field in [1i32, 2, 1, valid, 8, size, 1] {
            blob.extend(field.to_le_bytes());
        }
        for value in [0.0f64, 42., 42.] {
            blob.extend(value.to_le_bytes());
        }
        if all_valid {
            blob.extend([0; 4]);
        } else {
            blob.extend([5, 0, 0, 0, 1, 0, 0x80, 0, 0x80]);
        }
        let checksum = lerc_core::fletcher32(&blob[14..]);
        blob[10..14].copy_from_slice(&checksum.to_le_bytes());
        for mode in [
            TileDecodeMode::Masked,
            TileDecodeMode::IgnoreAlpha,
            TileDecodeMode::Unmasked,
        ] {
            let tile =
                decode_tile_rows_with_mode(&blob, &layout, TileNodata::default(), 1, mode).unwrap();
            assert_eq!(tile.bands[0].data.get_f32(0), 42.);
            assert_eq!(tile.bands[1].data.get_f32(0), 255.);
            assert_eq!(
                tile.bands[1].data.get_f32(1),
                if all_valid { 255. } else { 0. }
            );
            let second = tile.bands[0].data.get_f32(1);
            if all_valid {
                assert_eq!(second, 42.);
            } else {
                assert_eq!(second.is_nan(), mode != TileDecodeMode::Unmasked);
            }
        }
    }
}

#[cfg(feature = "jpeg")]
#[test]
fn ycbcr_420_right_edge_matches_libjpeg_in_tiles_and_standalone_images() {
    // First 16x16 tile of a 53x37 GDAL JPEG/YCbCr TIFF (quality 75), with
    // JPEGTables merged. RGB is the corresponding GDAL 3.12.2 read, also
    // verified with tifffile + libjpeg-turbo. zune-jpeg 0.4 reversed the
    // horizontal 3:1 weights at x=14, duplicating x=13's chroma.
    let jpeg = include_bytes!("../tests/fixtures/ycbcr420.jpg");
    let reference = include_bytes!("../tests/fixtures/ycbcr420.rgb");
    let image = decode_jpeg_image(jpeg).unwrap();
    assert_eq!((image.width, image.height, image.channels), (16, 16, 3));
    assert_eq!(image.pixels.len(), reference.len());

    // Split the two quantization tables back out at the SOF0 marker.
    let (tables, frame) = jpeg.split_at(140);
    assert_eq!(&frame[..2], &[0xff, 0xc0]);
    let layout = BlockLayout {
        tile_width: 16,
        tile_height: 16,
        samples_per_pixel: 3,
        sample_type: SampleType::Uint8,
        compression: Compression::Jpeg,
        predictor: Predictor::None,
        planar_config: PlanarConfig::Chunky,
        byte_order: ByteOrder::Little,
        photometric: 6,
        extra_samples: Vec::new(),
        is_stripped: false,
        ycbcr: None,
        jpeg_tables: Some([tables, &[0xff, 0xd9]].concat().into_boxed_slice()),
    };
    let tile = decode_tile(&[&[0xff, 0xd8], frame].concat(), &layout, None).unwrap();
    for (i, &expected) in reference.iter().enumerate() {
        let actual = image.pixels[i];
        assert_eq!(tile.bands[i % 3].data.get_f32(i / 3), f32::from(actual));
        // Allow ordinary IDCT, chroma and color-conversion rounding only.
        assert!(
            actual.abs_diff(expected) <= 3,
            "x={} y={} channel={}: {actual} vs {expected}",
            i / 3 % 16,
            i / 48,
            i % 3
        );
    }
}

/// Which bands zero alpha hides, one pixel at a time. Checked against GDAL 3.12.2 mask bands,
/// except the color bands beside alpha in layouts other than two or four bands: GDAL shows those,
/// and cogzilla keeps them hidden as rio-tiler does.
#[test]
fn zero_alpha_hides_only_the_bands_it_governs_3330() {
    const F: bool = false;
    const T: bool = true;
    type Case = (
        u16,
        &'static [u16],
        Option<f64>,
        &'static [u8],
        &'static [bool],
    );
    let cases: &[Case] = &[
        (2, &[1], None, &[0, 0, 0, 0], &[F, F, F, T]),
        (2, &[2], None, &[0, 0, 0, 0], &[F, F, F, T]),
        (1, &[2], None, &[0, 0], &[F, T]),
        // Four bands: alpha governs the extra bands too.
        (1, &[0, 0, 2], None, &[0, 79, 80, 0], &[F, F, F, T]),
        // Five bands: the extra band is data.
        (2, &[0, 1], None, &[0, 0, 0, 79, 0], &[F, F, F, T, T]),
        (2, &[0, 2], None, &[0, 0, 0, 79, 0], &[F, F, F, T, T]),
        (2, &[1, 0], None, &[0, 0, 0, 0, 79], &[F, F, F, T, T]),
        (2, &[2, 0], None, &[0, 0, 0, 0, 79], &[F, F, F, T, T]),
        (2, &[1, 0], None, &[0, 0, 0, 79, 0], &[T; 5]),
        (2, &[2, 0], None, &[0, 0, 0, 79, 0], &[T; 5]),
        (1, &[0, 2], None, &[0, 79, 0], &[F, T, T]),
        (1, &[2, 0], None, &[0, 0, 79], &[F, T, T]),
        (1, &[2, 0, 0], None, &[0, 0, 79, 80], &[F, T, T, T]),
        // Nodata replaces alpha as the validity of every band but alpha itself.
        (2, &[1], Some(193.), &[0, 0, 0, 0], &[T; 4]),
        (2, &[2], Some(193.), &[0, 0, 0, 0], &[T; 4]),
        (2, &[2], Some(193.), &[193, 10, 20, 255], &[F, T, T, T]),
        (2, &[2], Some(193.), &[193, 10, 20, 0], &[F, T, T, T]),
        (2, &[2], Some(193.), &[0, 0, 0, 193], &[T; 4]),
        (1, &[2], Some(193.), &[0, 0], &[T; 2]),
        (2, &[0, 2], Some(193.), &[0, 0, 0, 79, 0], &[T; 5]),
        // A nodata value that the type cannot hold (out of range, fractional, or NaN on int)
        // is no nodata value and leaves alpha in charge.
        (2, &[2], Some(0.5), &[0, 7, 9, 0], &[F, F, F, T]),
        (2, &[2], Some(256.), &[1, 2, 3, 0], &[F, F, F, T]),
        (2, &[2], Some(-1.), &[1, 2, 3, 0], &[F, F, F, T]),
        (2, &[2], Some(f64::NAN), &[1, 2, 3, 0], &[F, F, F, T]),
    ];
    for &(photometric, extra_samples, nodata, pixel, valid) in cases {
        let layout = BlockLayout {
            tile_width: 1,
            tile_height: 1,
            samples_per_pixel: pixel.len() as u16,
            sample_type: SampleType::Uint8,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::None,
            predictor: Predictor::None,
            byte_order: ByteOrder::Little,
            photometric,
            extra_samples: extra_samples.to_vec(),
            jpeg_tables: None,
            is_stripped: false,
            ycbcr: None,
        };
        let context = format!("{extra_samples:?} nodata={nodata:?} {pixel:?}");
        let tile = decode_tile_rows_exact(pixel, &layout, nodata, 1).unwrap();
        let shown: Vec<_> = tile.bands.iter().map(|b| b.data.get_f32(0)).collect();
        for ((&shown, &raw), &valid) in shown.iter().zip(pixel).zip(valid) {
            if valid {
                assert_eq!(shown, f32::from(raw), "{context}");
            } else {
                assert!(shown.is_nan(), "{context}");
            }
        }

        let mut opts = BlockDecodeOptions::new(1);
        if let Some(nd) = nodata.and_then(cogzilla_raster::exact_u64_from_f64)
            && let Ok(nd) = u8::try_from(nd)
        {
            opts = opts.with_nodata(cogzilla_raster::SampleValue::U8(nd));
        }
        let block = decode_block(pixel, &layout, &opts).unwrap();
        for (band, (&raw, &valid)) in pixel.iter().zip(valid).enumerate() {
            let index = cogzilla_raster::BandIndex::new(band as u16 + 1).unwrap();
            let sample = block.band(index).unwrap().sample(0).unwrap();
            assert_eq!(sample.value, cogzilla_raster::SampleValue::U8(raw));
            assert_eq!(sample.valid, valid, "block {context} band {band}");
        }
    }
}

#[test]
fn partial_tile_nodata_64bit_and_near_integer_fractional_nodata_3330() {
    // Partially populated TileNodata (only f64 set) on Uint64 Gray+Alpha: disables alpha AND
    // masks the replacement sentinel 193 while keeping 7 valid.
    let u64_layout = BlockLayout {
        tile_width: 2,
        tile_height: 1,
        samples_per_pixel: 2,
        sample_type: SampleType::Uint64,
        planar_config: PlanarConfig::Chunky,
        compression: Compression::None,
        predictor: Predictor::None,
        byte_order: ByteOrder::Little,
        photometric: 1,
        extra_samples: vec![2],
        jpeg_tables: None,
        is_stripped: false,
        ycbcr: None,
    };
    let raw_u64: Vec<u8> = [193u64, 0, 7, 0]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect();
    let partial_nd = TileNodata {
        f64: Some(193.0),
        i64: None,
        u64: None,
    };
    let tile =
        decode_tile_rows_with_mode(&raw_u64, &u64_layout, partial_nd, 1, TileDecodeMode::Masked)
            .unwrap();
    assert!(tile.bands[0].data.get_f32(0).is_nan());
    assert_eq!(tile.bands[0].data.get_f32(1), 7.0);

    // Near-integer fractional nodata 193.000001 must not round to 193 and mask valid opaque
    // integer samples in either chunky or planar decoding.
    let frac_nd = TileNodata::from_f64(Some(193.000001));
    for (sample_type, chunky_bytes, planar_bytes) in [
        (SampleType::Uint8, vec![193u8, 10, 20, 255], vec![193u8]),
        (
            SampleType::Int16,
            [193i16, 10, 20, 255]
                .into_iter()
                .flat_map(i16::to_le_bytes)
                .collect(),
            193i16.to_le_bytes().to_vec(),
        ),
        (
            SampleType::Int32,
            [193i32, 10, 20, 255]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect(),
            193i32.to_le_bytes().to_vec(),
        ),
    ] {
        for (planar_config, raw) in [
            (PlanarConfig::Chunky, chunky_bytes),
            (PlanarConfig::Planar, planar_bytes),
        ] {
            let layout = BlockLayout {
                tile_width: 1,
                tile_height: 1,
                samples_per_pixel: 4,
                sample_type,
                planar_config,
                compression: Compression::None,
                predictor: Predictor::None,
                byte_order: ByteOrder::Little,
                photometric: 2,
                extra_samples: vec![2],
                jpeg_tables: None,
                is_stripped: false,
                ycbcr: None,
            };
            let decoded =
                decode_tile_rows_with_mode(&raw, &layout, frac_nd, 1, TileDecodeMode::Masked)
                    .unwrap();
            assert_eq!(
                decoded.bands[0].data.get_f32(0),
                193.0,
                "{sample_type:?} {planar_config:?}: 193.000001 must not mask 193"
            );
        }
    }
}
