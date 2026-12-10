use super::*;
use crate::jxl::decode_jxl_tile;
use crate::{BandData, BlockLayout, ByteOrder, Compression, DecodedBand, PlanarConfig, Predictor};
use cogzilla_raster::SampleType;
use proptest::prelude::*;

fn band_u8(b: &DecodedBand) -> &[u8] {
    match &b.data {
        BandData::U8 { data, .. } => data.as_ref(),
        other => panic!("expected BandData::U8, got {other:?}"),
    }
}

fn test_layout(w: u32, h: u32, spp: u16, st: SampleType) -> BlockLayout {
    BlockLayout {
        tile_width: w,
        tile_height: h,
        sample_type: st,
        samples_per_pixel: spp,
        planar_config: PlanarConfig::Chunky,
        compression: Compression::Jxl,
        predictor: Predictor::None,
        byte_order: ByteOrder::Little,
        photometric: if spp >= 3 { 2 } else { 1 },
        extra_samples: Vec::new(),
        jpeg_tables: None,
        is_stripped: false,
        ycbcr: None,
    }
}

#[test]
fn empty_transparent_rgba_tile_is_tiny_and_roundtrips_exact() {
    let rgba = vec![0u8; 256 * 256 * 4];
    let jxl = encode_jxl_rgba8(&rgba, 256, 256, None, true).expect("encode empty rgba");
    assert_eq!(&jxl[..2], &[0xFF, 0x0A], "bare JXL codestream signature");
    assert!(
        jxl.len() <= 64,
        "256x256 transparent tile should be <= 64 bytes, got {}",
        jxl.len()
    );
    let bands = decode_jxl_tile(
        &jxl,
        &test_layout(256, 256, 4, SampleType::Uint8),
        256,
        4,
        None,
    )
    .expect("decode empty rgba");
    assert_eq!(bands.len(), 4);
    for b in &bands {
        assert_eq!(band_u8(b), &vec![0u8; 256 * 256][..]);
    }
}

#[test]
fn rgba8_drops_opaque_alpha_and_clears_rgb_under_zero_alpha() {
    // 1. Opaque RGBA -> drops alpha extra channel (3 channels in JXL header)
    let mut opaque = vec![0u8; 32 * 32 * 4];
    for (i, px) in opaque.chunks_exact_mut(4).enumerate() {
        px[0] = (i % 251) as u8;
        px[1] = ((i * 3) % 253) as u8;
        px[2] = ((i * 7) % 241) as u8;
        px[3] = 255;
    }
    let jxl_opaque = encode_jxl_rgba8(&opaque, 32, 32, None, true).expect("encode opaque");
    // Asking for 4 bands fails because alpha was omitted (`total_ch == 3`), while 3 bands matches exact RGB.
    assert!(
        decode_jxl_tile(
            &jxl_opaque,
            &test_layout(32, 32, 4, SampleType::Uint8),
            32,
            4,
            None
        )
        .is_err()
    );
    let rgb_bands = decode_jxl_tile(
        &jxl_opaque,
        &test_layout(32, 32, 3, SampleType::Uint8),
        32,
        3,
        None,
    )
    .expect("decode 3ch");
    for c in 0..3 {
        let expected: Vec<u8> = opaque.chunks_exact(4).map(|p| p[c]).collect();
        assert_eq!(band_u8(&rgb_bands[c]), &expected[..]);
    }

    // 2. Translucent RGBA with dirty RGB under alpha == 0 -> RGB cleared to 0 where a == 0,
    // straight alpha preserved where a > 0.
    let mut trans = opaque.clone();
    for (i, px) in trans.chunks_exact_mut(4).enumerate() {
        if i % 5 == 0 {
            px[0] = 222;
            px[1] = 111;
            px[2] = 77;
            px[3] = 0;
        } else if i % 7 == 0 {
            px[3] = 128;
        }
    }
    let jxl_trans = encode_jxl_rgba8(&trans, 32, 32, None, true).expect("encode translucent");
    let rgba_bands = decode_jxl_tile(
        &jxl_trans,
        &test_layout(32, 32, 4, SampleType::Uint8),
        32,
        4,
        None,
    )
    .expect("decode 4ch");
    let r = band_u8(&rgba_bands[0]);
    let g = band_u8(&rgba_bands[1]);
    let b = band_u8(&rgba_bands[2]);
    let a = band_u8(&rgba_bands[3]);
    for (i, px) in trans.chunks_exact(4).enumerate() {
        assert_eq!(a[i], px[3]);
        if px[3] == 0 {
            assert_eq!(
                (r[i], g[i], b[i]),
                (0, 0, 0),
                "RGB must be cleared on a == 0"
            );
        } else {
            assert_eq!((r[i], g[i], b[i]), (px[0], px[1], px[2]));
        }
    }
}

#[test]
fn near_lossless_rgba8_bounds_color_error_and_keeps_alpha_bit_exact() {
    let w = 128u32;
    let h = 128u32;
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let a = if x < 16 {
                0u8
            } else if x < 32 {
                ((x - 16) * 15 + 7) as u8
            } else {
                255u8
            };
            let r = ((x * 2 + y) & 255) as u8;
            let g = ((x + y * 3 + ((x * y) % 11)) & 255) as u8;
            let b = ((255 - (x & 255)) ^ (y % 7)) as u8;
            rgba.extend_from_slice(&[r, g, b, a]);
        }
    }

    let lossless_jxl = encode_jxl_rgba8(&rgba, w, h, None, true).unwrap();
    let near_jxl = encode_jxl_rgba8(&rgba, w, h, Some(75.0), false).unwrap();
    assert!(
        near_jxl.len() < lossless_jxl.len(),
        "near-lossless q=75 ({}) should be smaller than lossless ({})",
        near_jxl.len(),
        lossless_jxl.len()
    );

    let bands = decode_jxl_tile(
        &near_jxl,
        &test_layout(w, h, 4, SampleType::Uint8),
        h,
        4,
        None,
    )
    .unwrap();
    let r = band_u8(&bands[0]);
    let g = band_u8(&bands[1]);
    let b = band_u8(&bands[2]);
    let a = band_u8(&bands[3]);
    for (i, px) in rgba.chunks_exact(4).enumerate() {
        assert_eq!(
            a[i], px[3],
            "alpha must stay 100% lossless in near-lossless mode"
        );
        if px[3] == 0 {
            assert_eq!(
                (r[i], g[i], b[i]),
                (0, 0, 0),
                "transparent pixel {i} must stay exact 0 in near-lossless mode"
            );
        } else {
            // q=75 -> q_step = 6 -> max quantization error <= 3
            assert!(
                r[i].abs_diff(px[0]) <= 3,
                "r diff at {i}: {} vs {}",
                r[i],
                px[0]
            );
            assert!(
                g[i].abs_diff(px[1]) <= 3,
                "g diff at {i}: {} vs {}",
                g[i],
                px[1]
            );
            assert!(
                b[i].abs_diff(px[2]) <= 3,
                "b diff at {i}: {} vs {}",
                b[i],
                px[2]
            );
        }
    }
}

#[test]
fn uint16_single_and_multiband_roundtrip_bit_exact_and_beat_deflate_zstd_by_30pct() {
    let w = 256u32;
    let h = 256u32;
    let npix = (w * h) as usize;

    // Realistic 16-bit Copernicus/SRTM DEM tile with gentle ridges, valley, and 12-bit/16-bit detail
    let mut dem_u16 = Vec::with_capacity(npix);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f64 / 256.0;
            let fy = y as f64 / 256.0;
            let ridge = 1800.0
                + 650.0 * (fx * 3.1 + fy * 1.7).sin()
                + 220.0 * (fx * 7.3 - fy * 5.2).cos()
                + 35.0 * ((fx * 19.0).sin() * (fy * 23.0).cos());
            let micro = (((x.wrapping_mul(73) ^ y.wrapping_mul(131)) % 7) as f64) - 3.0;
            dem_u16.push((ridge + micro).round().clamp(0.0, 65535.0) as u16);
        }
    }

    let jxl = encode_jxl_planes(
        JxlPlanes::U16(&[&dem_u16]),
        w,
        h,
        JxlBitDepth::Uint16,
        JxlEncodeOptions::lossless(),
    )
    .unwrap();
    let decoded =
        decode_jxl_tile(&jxl, &test_layout(w, h, 1, SampleType::Uint16), h, 1, None).unwrap();
    assert_eq!(decoded[0].data.as_u16_slice(), Some(&dem_u16[..]));

    // Compare against BOTH raw DEFLATE/ZSTD AND TIFF Predictor-2 (horizontal delta) DEFLATE/ZSTD!
    let raw_bytes: Vec<u8> = dem_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut pred2_bytes = Vec::with_capacity(raw_bytes.len());
    for y in 0..(h as usize) {
        let row = &dem_u16[y * (w as usize)..(y + 1) * (w as usize)];
        pred2_bytes.extend_from_slice(&row[0].to_le_bytes());
        for x in 1..(w as usize) {
            pred2_bytes.extend_from_slice(&row[x].wrapping_sub(row[x - 1]).to_le_bytes());
        }
    }
    let deflate_raw = crate::CompressionCodec::Deflate
        .compress(&raw_bytes, 6)
        .unwrap();
    let zstd_raw = crate::CompressionCodec::Zstd
        .compress(&raw_bytes, 3)
        .unwrap();
    let deflate_p2 = crate::CompressionCodec::Deflate
        .compress(&pred2_bytes, 6)
        .unwrap();
    let zstd_p2 = crate::CompressionCodec::Zstd
        .compress(&pred2_bytes, 3)
        .unwrap();

    let best_tiff_baseline = deflate_raw
        .len()
        .min(zstd_raw.len())
        .min(deflate_p2.len())
        .min(zstd_p2.len());
    assert!(
        jxl.len() * 100 <= best_tiff_baseline * 70,
        "JXL u16 ({} B) must beat best DEFLATE/ZSTD baseline ({} B; raw def={}, raw zstd={}, p2 def={}, p2 zstd={}) by >= 30%",
        jxl.len(),
        best_tiff_baseline,
        deflate_raw.len(),
        zstd_raw.len(),
        deflate_p2.len(),
        zstd_p2.len(),
    );

    // Also verify 4-band RGBN 16-bit multispectral lossless round-trip (extra band != alpha!)
    let mut b2 = Vec::with_capacity(npix);
    let mut b3 = Vec::with_capacity(npix);
    let mut b4 = Vec::with_capacity(npix);
    for &v in &dem_u16 {
        b2.push(v.saturating_add(120));
        b3.push(v.saturating_sub(85));
        b4.push((v / 2).saturating_add(900));
    }
    let jxl_4b = encode_jxl_planes(
        JxlPlanes::U16(&[&dem_u16, &b2, &b3, &b4]),
        w,
        h,
        JxlBitDepth::Uint16,
        JxlEncodeOptions::lossless(),
    )
    .unwrap();
    let dec_4b = decode_jxl_tile(
        &jxl_4b,
        &test_layout(w, h, 4, SampleType::Uint16),
        h,
        4,
        None,
    )
    .unwrap();
    assert_eq!(dec_4b[0].data.as_u16_slice(), Some(&dem_u16[..]));
    assert_eq!(dec_4b[1].data.as_u16_slice(), Some(&b2[..]));
    assert_eq!(dec_4b[2].data.as_u16_slice(), Some(&b3[..]));
    assert_eq!(dec_4b[3].data.as_u16_slice(), Some(&b4[..]));
}

#[test]
fn float32_special_values_and_realistic_dem_beat_deflate_zstd_by_30pct() {
    // 1. Edge IEEE-754 bit patterns: +0.0, -0.0, subnormals, +-Inf, NaN, +-f32::MAX, binade edges
    let specials: [f32; 16] = [
        0.0,
        -0.0,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::from_bits(0x007F_FFFF),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1.0,
        -1.0,
        511.99997,
        512.0,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let jxl_sp = encode_jxl_planes(
        JxlPlanes::F32(&[&specials]),
        4,
        4,
        JxlBitDepth::Float32,
        JxlEncodeOptions::lossless(),
    )
    .unwrap();
    let dec_sp = decode_jxl_tile(
        &jxl_sp,
        &test_layout(4, 4, 1, SampleType::Float32),
        4,
        1,
        None,
    )
    .unwrap();
    let got_sp = dec_sp[0].data.as_f32_slice().unwrap();
    for (i, (&exp, &got)) in specials.iter().zip(got_sp.iter()).enumerate() {
        if exp.is_nan() {
            assert!(got.is_nan(), "expected NaN at {i}, got {got}");
        } else {
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "bit mismatch at {i}: expected {exp:?} ({:#010x}), got {got:?} ({:#010x})",
                exp.to_bits(),
                got.to_bits()
            );
        }
    }

    // 2. Realistic 256x256 float32 coastal DEM with negative bathymetry, zero-crossings,
    // binade jumps (64->128->256->512->1024), NaN nodata mask, and ALL 65k unique f32 values!
    let w = 256u32;
    let h = 256u32;
    let npix = (w * h) as usize;
    let mut dem_f32 = Vec::with_capacity(npix);
    for y in 0..h {
        for x in 0..w {
            if x + y < 40 {
                dem_f32.push(f32::NAN);
                continue;
            }
            let fx = x as f32 / 255.0;
            let fy = y as f32 / 255.0;
            let elev = 320.0
                + 420.0 * (fx * 2.7 + fy * 1.9).sin()
                + 95.0 * (fx * 8.1 - fy * 6.4).cos()
                + 0.001_37 * ((x * 257 + y) as f32);
            dem_f32.push(elev);
        }
    }

    let jxl = encode_jxl_planes(
        JxlPlanes::F32(&[&dem_f32]),
        w,
        h,
        JxlBitDepth::Float32,
        JxlEncodeOptions::lossless(),
    )
    .unwrap();
    let dec =
        decode_jxl_tile(&jxl, &test_layout(w, h, 1, SampleType::Float32), h, 1, None).unwrap();
    let got = dec[0].data.as_f32_slice().unwrap();
    for i in 0..npix {
        if dem_f32[i].is_nan() {
            assert!(got[i].is_nan());
        } else {
            assert_eq!(got[i].to_bits(), dem_f32[i].to_bits());
        }
    }

    // Compare against raw DEFLATE/ZSTD AND TIFF Predictor-3 (byte-shuffled delta) DEFLATE/ZSTD!
    let raw_bytes: Vec<u8> = dem_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut pred3_bytes = vec![0u8; raw_bytes.len()];
    let stride = w as usize;
    for y in 0..(h as usize) {
        let row_raw = &raw_bytes[y * stride * 4..(y + 1) * stride * 4];
        let row_out = &mut pred3_bytes[y * stride * 4..(y + 1) * stride * 4];
        // TIFF Predictor 3: big-endian/byte-plane shuffle per row + horizontal byte delta
        let mut shuffled = vec![0u8; stride * 4];
        for x in 0..stride {
            // MSB-first byte shuffle as per TIFF TN3
            shuffled[x] = row_raw[x * 4 + 3];
            shuffled[stride + x] = row_raw[x * 4 + 2];
            shuffled[2 * stride + x] = row_raw[x * 4 + 1];
            shuffled[3 * stride + x] = row_raw[x * 4];
        }
        row_out[0] = shuffled[0];
        for i in 1..shuffled.len() {
            row_out[i] = shuffled[i].wrapping_sub(shuffled[i - 1]);
        }
    }

    let def_raw = crate::CompressionCodec::Deflate
        .compress(&raw_bytes, 6)
        .unwrap();
    let zstd_raw = crate::CompressionCodec::Zstd
        .compress(&raw_bytes, 3)
        .unwrap();
    let def_p3 = crate::CompressionCodec::Deflate
        .compress(&pred3_bytes, 6)
        .unwrap();
    let zstd_p3 = crate::CompressionCodec::Zstd
        .compress(&pred3_bytes, 3)
        .unwrap();

    let best_raw = def_raw.len().min(zstd_raw.len());
    let best_p3 = def_p3.len().min(zstd_p3.len());
    assert!(
        jxl.len() * 100 <= best_raw * 70,
        "JXL f32 ({} B) must beat raw DEFLATE/ZSTD ({} B) by >= 30%",
        jxl.len(),
        best_raw,
    );
    assert!(
        jxl.len() < best_p3,
        "JXL f32 ({} B) should also beat Predictor-3 DEFLATE/ZSTD ({} B; p3_def={}, p3_zstd={})",
        jxl.len(),
        best_p3,
        def_p3.len(),
        zstd_p3.len(),
    );
}

#[test]
fn float32_monotone_palette_crushes_quantized_lidar_dem() {
    // Centimeter-quantized LiDAR DEM (`0.01 m` steps across -25 m .. +95 m -> ~12,000 unique floats)
    let w = 256u32;
    let h = 256u32;
    let mut dem = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f64 / 256.0;
            let fy = y as f64 / 256.0;
            let m = -25.0 + 70.0 * (fx * 2.5 + fy * 1.8).sin() + 45.0 * (fx * 5.0 - fy * 3.0).cos();
            let cm = (m * 100.0).round() / 100.0;
            dem.push(cm as f32);
        }
    }
    let jxl = encode_jxl_planes(
        JxlPlanes::F32(&[&dem]),
        w,
        h,
        JxlBitDepth::Float32,
        JxlEncodeOptions::lossless(),
    )
    .unwrap();
    let dec =
        decode_jxl_tile(&jxl, &test_layout(w, h, 1, SampleType::Float32), h, 1, None).unwrap();
    let got = dec[0].data.as_f32_slice().unwrap();
    for (a, b) in dem.iter().zip(got.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let raw_bytes: Vec<u8> = dem.iter().flat_map(|v| v.to_le_bytes()).collect();
    let zstd_raw = crate::CompressionCodec::Zstd
        .compress(&raw_bytes, 3)
        .unwrap();
    assert!(
        jxl.len() * 100 <= zstd_raw.len() * 50,
        "Monotone palette JXL ({} B) should be > 50% smaller than ZSTD ({} B)",
        jxl.len(),
        zstd_raw.len()
    );
}

#[test]
fn multi_group_and_degenerate_dimensions_roundtrip_bit_exact() {
    // Test 1x1, 1x19, 17x1, 1024x1024, and multi-group 1080x1050 (> 1024 in both axes)
    for &(w, h) in &[(1u32, 1u32), (1, 19), (17, 1), (1025, 3), (1060, 1040)] {
        let npix = (w * h) as usize;
        let mut rgb = Vec::with_capacity(npix * 3);
        for i in 0..npix {
            rgb.push(((i * 7 + 13) & 255) as u8);
            rgb.push(((i * 11 + 29) & 255) as u8);
            rgb.push(((i * 17 + 53) & 255) as u8);
        }
        let jxl = encode_jxl_rgb8(&rgb, w, h, None, true).expect("encode rgb");
        let dec = decode_jxl_tile(&jxl, &test_layout(w, h, 3, SampleType::Uint8), h, 3, None)
            .expect("decode rgb");
        let r = band_u8(&dec[0]);
        let g = band_u8(&dec[1]);
        let b = band_u8(&dec[2]);
        for i in 0..npix {
            assert_eq!(
                (r[i], g[i], b[i]),
                (rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]),
                "mismatch at pixel {i} for {w}x{h}"
            );
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn prop_arbitrary_u16_roundtrips_bit_exact(
        w in 1u32..=48,
        h in 1u32..=48,
        bands in 1usize..=4,
        seed in any::<u64>(),
    ) {
        let npix = (w * h) as usize;
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut data: Vec<Vec<u16>> = Vec::with_capacity(bands);
        for _ in 0..bands {
            let mut plane = Vec::with_capacity(npix);
            for _ in 0..npix {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                plane.push(s as u16);
            }
            data.push(plane);
        }
        let refs: Vec<&[u16]> = data.iter().map(Vec::as_slice).collect();
        let jxl = encode_jxl_planes(
            JxlPlanes::U16(&refs),
            w,
            h,
            JxlBitDepth::Uint16,
            JxlEncodeOptions::lossless(),
        ).unwrap();
        let dec = decode_jxl_tile(
            &jxl,
            &test_layout(w, h, bands as u16, SampleType::Uint16),
            h,
            bands,
            None,
        ).unwrap();
        for b in 0..bands {
            prop_assert_eq!(dec[b].data.as_u16_slice(), Some(data[b].as_slice()));
        }
    }

    #[test]
    fn prop_arbitrary_f32_bitpatterns_roundtrip_bit_exact(
        w in 1u32..=36,
        h in 1u32..=36,
        bands in 1usize..=3,
        seed in any::<u64>(),
    ) {
        let npix = (w * h) as usize;
        let mut s = seed ^ 0xD1B5_4A32_D192_ED03;
        let mut data: Vec<Vec<f32>> = Vec::with_capacity(bands);
        for _ in 0..bands {
            let mut plane = Vec::with_capacity(npix);
            for _ in 0..npix {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let bits = match s & 15 {
                    0 => 0x0000_0000, // +0.0
                    1 => 0x8000_0000, // -0.0
                    2 => 0x7F80_0000, // +Inf
                    3 => 0xFF80_0000, // -Inf
                    4 => 0x7FC0_0000, // NaN
                    _ => s as u32,
                };
                plane.push(f32::from_bits(bits));
            }
            data.push(plane);
        }
        let refs: Vec<&[f32]> = data.iter().map(Vec::as_slice).collect();
        let jxl = encode_jxl_planes(
            JxlPlanes::F32(&refs),
            w,
            h,
            JxlBitDepth::Float32,
            JxlEncodeOptions::lossless(),
        ).unwrap();
        let dec = decode_jxl_tile(
            &jxl,
            &test_layout(w, h, bands as u16, SampleType::Float32),
            h,
            bands,
            None,
        ).unwrap();
        for b in 0..bands {
            let got = dec[b].data.as_f32_slice().unwrap();
            for (exp, g) in data[b].iter().zip(got.iter()) {
                prop_assert_eq!(g.to_bits(), exp.to_bits());
            }
        }
    }
}

#[test]
fn quant_step_is_monotonic_and_range_guards_reject_invalid_samples() {
    let mut prev = JxlEncodeOptions::visual(Some(1.0), false).quant_step(JxlBitDepth::Uint8);
    for q_int in 2..=100 {
        let cur =
            JxlEncodeOptions::visual(Some(q_int as f32), false).quant_step(JxlBitDepth::Uint8);
        assert!(
            cur <= prev,
            "quant_step must not increase with quality: q={} -> {cur} > q={} -> {prev}",
            q_int,
            q_int - 1
        );
        prev = cur;
    }
    assert_eq!(
        JxlEncodeOptions::visual(Some(75.0), false).quant_step(JxlBitDepth::Uint8),
        6
    );
    assert_eq!(
        JxlEncodeOptions::visual(Some(100.0), false).quant_step(JxlBitDepth::Uint8),
        1
    );
    // Uint12 rejects >= 4096 instead of silently masking to 0.
    assert!(
        encode_jxl_planes(
            JxlPlanes::U16(&[&[4096u16]]),
            1,
            1,
            JxlBitDepth::Uint12,
            JxlEncodeOptions::lossless(),
        )
        .is_err()
    );
    // Planar i32 rejects out-of-range Uint8 samples.
    assert!(
        encode_jxl_planar_i32(
            &[vec![256i32]],
            1,
            1,
            JxlBitDepth::Uint8,
            JxlEncodeOptions::lossless()
        )
        .is_err()
    );
}

#[test]
fn level10_isobmff_container_signaling_and_level5_bare_codestream() {
    const JXL_SIG_BOX: &[u8] = &[
        0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
    ];
    // 1. Level 5 tiles (`Uint8` RGBA, 4-band `Uint16`) stay bare `0xFF 0x0A` codestreams.
    let u16_4b = [100u16, 200, 300, 400];
    let jxl_u16_l5 = encode_jxl_planes(
        JxlPlanes::U16(&[&u16_4b, &u16_4b, &u16_4b, &u16_4b]),
        2,
        2,
        JxlBitDepth::Uint16,
        JxlEncodeOptions::lossless(),
    )
    .unwrap();
    assert_eq!(&jxl_u16_l5[..2], &[0xFF, 0x0A]);

    // 2. Float32 exceeds Level 5 (32-bit samples) -> wrapped in ISOBMFF container with `jxll` = 10.
    let f32_vals = [
        f32::from_bits(0x4D55_4E93),
        f32::from_bits(0x3F00_5950),
        f32::from_bits(0x7FC0_1234),
        -0.0f32,
    ];
    let jxl_f32 = encode_jxl_planes(
        JxlPlanes::F32(&[&f32_vals]),
        2,
        2,
        JxlBitDepth::Float32,
        JxlEncodeOptions::lossless(),
    )
    .unwrap();
    assert!(jxl_f32.starts_with(JXL_SIG_BOX));
    assert_eq!(&jxl_f32[16..20], b"ftyp");
    assert_eq!(&jxl_f32[36..41], &[b'j', b'x', b'l', b'l', 10]);
    assert_eq!(&jxl_f32[45..49], b"jxlc");
    assert_eq!(&jxl_f32[49..51], &[0xFF, 0x0A]);
    let dec_f32 = decode_jxl_tile(
        &jxl_f32,
        &test_layout(2, 2, 1, SampleType::Float32),
        2,
        1,
        None,
    )
    .unwrap();
    let got = dec_f32[0].data.as_f32_slice().unwrap();
    for (g, e) in got.iter().zip(f32_vals.iter()) {
        assert_eq!(g.to_bits(), e.to_bits());
    }

    // 3. 8-band `Uint16` (`num_extra = 5 > 4`) exceeds Level 5 -> also wrapped in Level 10 container.
    let bands8: Vec<&[u16]> = vec![&u16_4b; 8];
    let jxl_u16_8b = encode_jxl_planes(
        JxlPlanes::U16(&bands8),
        2,
        2,
        JxlBitDepth::Uint16,
        JxlEncodeOptions::lossless(),
    )
    .unwrap();
    assert!(jxl_u16_8b.starts_with(JXL_SIG_BOX));
    let dec_8b = decode_jxl_tile(
        &jxl_u16_8b,
        &test_layout(2, 2, 8, SampleType::Uint16),
        2,
        8,
        None,
    )
    .unwrap();
    assert_eq!(dec_8b.len(), 8);
    for b in &dec_8b {
        assert_eq!(b.data.as_u16_slice(), Some(&u16_4b[..]));
    }
}

#[test]
fn ma_tree_node_budget_handles_tiny_64_band_float32_roundtrip() {
    // 2x1 x 64-band Float32 has only `local_samples = 128` -> `node_limit = 1152`, whereas
    // 64 separate Float32 per-channel trees would exceed 1,800 nodes without budget fallback!
    let mut bands_data: Vec<[f32; 2]> = Vec::with_capacity(64);
    for b in 0..64u32 {
        let v0 = if b % 9 == 0 {
            f32::from_bits(0x7FC0_0000 | (b + 1))
        } else {
            (b as f32) * 1.375 - 20.0
        };
        let v1 = -((b as f32) * 0.25 + 0.125);
        bands_data.push([v0, v1]);
    }
    let band_refs: Vec<&[f32]> = bands_data.iter().map(|a| &a[..]).collect();
    let jxl = encode_jxl_planes(
        JxlPlanes::F32(&band_refs),
        2,
        1,
        JxlBitDepth::Float32,
        JxlEncodeOptions::lossless(),
    )
    .expect("encode 2x1x64 f32 within MA-tree node budget");
    let dec = decode_jxl_tile(
        &jxl,
        &test_layout(2, 1, 64, SampleType::Float32),
        1,
        64,
        None,
    )
    .expect("jxl-oxide must accept MA-tree node count <= 1024 + local_samples");
    assert_eq!(dec.len(), 64);
    for (b, plane) in bands_data.iter().enumerate() {
        let got = dec[b].data.as_f32_slice().unwrap();
        assert_eq!(got[0].to_bits(), plane[0].to_bits(), "band {b} px 0");
        assert_eq!(got[1].to_bits(), plane[1].to_bits(), "band {b} px 1");
    }
}

#[test]
fn empty_rgba8_encoder_uses_bounded_memory_across_single_and_multigroup_tiles() {
    let jxl_256 = encode_jxl_empty_rgba8(256, 256).unwrap();
    assert_eq!(&jxl_256[..2], &[0xFF, 0x0A]);
    assert!(jxl_256.len() <= 64);
    let dec_256 = decode_jxl_tile(
        &jxl_256,
        &test_layout(256, 256, 4, SampleType::Uint8),
        256,
        4,
        None,
    )
    .unwrap();
    for b in &dec_256 {
        assert!(band_u8(b).iter().all(|&v| v == 0));
    }

    // Multi-group 1040x1040 empty transparent tile decodes cleanly to all zeros.
    let jxl_mg = encode_jxl_empty_rgba8(1040, 1040).unwrap();
    let dec_mg = decode_jxl_tile(
        &jxl_mg,
        &test_layout(1040, 1040, 4, SampleType::Uint8),
        1040,
        4,
        None,
    )
    .unwrap();
    for b in &dec_mg {
        assert_eq!(band_u8(b).len(), 1040 * 1040);
        assert!(band_u8(b).iter().all(|&v| v == 0));
    }

    // 16384x16384 (1 GiB raw RGBA) encodes in microseconds without allocating pixel buffers.
    let jxl_16k = encode_jxl_empty_rgba8(16_384, 16_384).unwrap();
    assert_eq!(&jxl_16k[..2], &[0xFF, 0x0A]);
    assert!(
        jxl_16k.len() <= 4096,
        "16k empty tile was {} B",
        jxl_16k.len()
    );
}
