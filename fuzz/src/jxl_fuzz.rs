//! Differential fuzz harness for the pure-Rust Modular JPEG-XL encoder
//! (`cogzilla_codec::jxl_encode`).
//!
//! Every encoded bitstream is decoded through `cogzilla_codec::jxl::decode_jxl_tile`
//! (`jxl-oxide`) and checked pixel-by-pixel / bit-for-bit against the input (or within
//! `±(q_step / 2)` for near-lossless 8-bit visual modes, with bit-exact alpha).
//!
//! When `COGZILLA_FUZZ_DJXL=1` is set in the environment, every encoded bitstream is
//! also verified with `djxl <file> --disable_output` (`libjxl` reference decoder) so
//! spec-conformance divergences between `jxl-oxide` and `libjxl` are caught.

use std::sync::atomic::{AtomicU64, Ordering};

use cogzilla_codec::jxl::decode_jxl_tile;
use cogzilla_codec::jxl_encode::{
    AlphaMode, JxlPlanes, JxlQuality, encode_jxl_empty_rgba8, encode_jxl_gray_alpha8,
    encode_jxl_planes, encode_jxl_rgb8, encode_jxl_rgba8, jxl_quality,
};
use cogzilla_codec::{
    BandData, BlockLayout, ByteOrder, Compression, DecodedBand, PlanarConfig, Predictor,
};
use cogzilla_raster::SampleType;

const DIMS: [u32; 16] = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 31, 32, 33, 64];

const SPECIAL_F32: [f32; 16] = [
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

fn layout(w: u32, h: u32, spp: u16, sample_type: SampleType) -> BlockLayout {
    BlockLayout {
        tile_width: w,
        tile_height: h,
        sample_type,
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

fn band_u8(b: &DecodedBand) -> &[u8] {
    match &b.data {
        BandData::U8 { data, .. } => data.as_ref(),
        other => panic!("expected BandData::U8, got {other:?}"),
    }
}

fn verify_djxl(jxl: &[u8], ctx: &str) {
    if std::env::var_os("COGZILLA_FUZZ_DJXL").is_none() {
        return;
    }
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("cogzilla-fuzz-{}-{id}.jxl", std::process::id()));
    std::fs::write(&path, jxl).expect("write temp jxl for djxl");
    let out = std::process::Command::new("djxl")
        .arg(&path)
        .arg("--disable_output")
        .output();
    let _ = std::fs::remove_file(&path);
    match out {
        Ok(o) if o.status.success() => {}
        Ok(o) => {
            panic!(
                "djxl rejected {ctx} ({} bytes): status={:?}, stderr={}",
                jxl.len(),
                o.status,
                String::from_utf8_lossy(&o.stderr),
            );
        }
        Err(e) => {
            panic!("COGZILLA_FUZZ_DJXL is set but failed to run `djxl`: {e}");
        }
    }
}

fn fill_bytes(body: &[u8], len: usize, pattern: u8) -> Vec<u8> {
    if body.is_empty() {
        return vec![0; len];
    }
    match pattern & 3 {
        // Raw repeating fuzzer bytes.
        0 => (0..len).map(|i| body[i % body.len()]).collect(),
        // Low-cardinality palette-friendly values (<= 16 distinct values).
        1 => {
            let k = usize::from(body[0] % 16) + 1;
            (0..len).map(|i| body[(i % k) % body.len()]).collect()
        }
        // Smooth gradient perturbed by fuzzer bytes (triggers WP / Gradient / YCoCg-R).
        2 => (0..len)
            .map(|i| ((i as u8).wrapping_mul(3)).wrapping_add(body[i % body.len()] & 0x0F))
            .collect(),
        // Trailing-zero shifted values (triggers leaf multiplier = 1 << tz).
        _ => {
            let shift = (body[0] % 4) + 1;
            (0..len).map(|i| body[i % body.len()] << shift).collect()
        }
    }
}

fn fill_u16(body: &[u8], len: usize, pattern: u8, mask: u16) -> Vec<u16> {
    if body.is_empty() {
        return vec![0; len];
    }
    let raw = |i: usize| -> u16 {
        let lo = body[(i * 2) % body.len()];
        let hi = body[(i * 2 + 1) % body.len()];
        u16::from_le_bytes([lo, hi]) & mask
    };
    match pattern & 3 {
        0 => (0..len).map(raw).collect(),
        // Low-cardinality scientific palette.
        1 => {
            let k = usize::from(body[0] % 32) + 1;
            (0..len).map(|i| raw(i % k)).collect()
        }
        // Smooth elevation-like ramp + small noise.
        2 => (0..len)
            .map(|i| (((i * 7) as u16).wrapping_add(raw(i) & 0x001F)) & mask)
            .collect(),
        // Trailing-zero shifted samples (e.g. 12-bit left-shifted or quantized).
        _ => {
            let shift = (body[0] % 5) + 1;
            (0..len).map(|i| (raw(i) << shift) & mask).collect()
        }
    }
}

fn fill_f32(body: &[u8], len: usize, pattern: u8) -> Vec<f32> {
    if body.is_empty() {
        return vec![0.0; len];
    }
    let raw_f32 = |i: usize| -> f32 {
        let b0 = body[(i * 4) % body.len()];
        let b1 = body[(i * 4 + 1) % body.len()];
        let b2 = body[(i * 4 + 2) % body.len()];
        let b3 = body[(i * 4 + 3) % body.len()];
        f32::from_le_bytes([b0, b1, b2, b3])
    };
    match pattern & 3 {
        // Arbitrary f32 bit patterns mixed with IEEE-754 specials (NaN, +-Inf, +-0.0, subnormals).
        0 => (0..len)
            .map(|i| {
                let tag = body[i % body.len()];
                if tag & 0x07 == 0 {
                    SPECIAL_F32[(tag >> 3) as usize % SPECIAL_F32.len()]
                } else {
                    raw_f32(i)
                }
            })
            .collect(),
        // Low-cardinality monotone scientific float palette (including NaNs and negatives).
        1 => {
            let k = usize::from(body[0] % 24) + 1;
            (0..len)
                .map(|i| {
                    let idx = i % k;
                    if idx == 0 {
                        f32::NAN
                    } else {
                        ((idx as f32) - (k as f32) * 0.5) * 12.25
                    }
                })
                .collect()
        }
        // Smooth DEM-like surface with zero-crossings and NaN nodata island.
        2 => (0..len)
            .map(|i| {
                let b = body[i % body.len()];
                if b < 16 {
                    f32::NAN
                } else if b == 16 {
                    -0.0
                } else {
                    (i as f32 - (len as f32) * 0.5) * 0.375 + f32::from(b) * 0.01
                }
            })
            .collect(),
        // Pure IEEE-754 special torture (sign boundaries, NaN payloads, subnormals, +-Inf).
        _ => (0..len)
            .map(|i| {
                let b = body[i % body.len()];
                if b & 1 == 0 {
                    SPECIAL_F32[(b >> 1) as usize % SPECIAL_F32.len()]
                } else {
                    // Arbitrary quiet/signaling NaN payload or negative finite.
                    let payload = u32::from(b) | 1;
                    if b & 2 == 0 {
                        f32::from_bits(0x7FC0_0000 | payload)
                    } else {
                        f32::from_bits(0xFFC0_0000 | payload)
                    }
                }
            })
            .collect(),
    }
}

fn max_u8_quant_err(quality: Option<f32>, lossless: bool) -> u8 {
    if lossless {
        return 0;
    }
    let q = quality
        .filter(|v| v.is_finite())
        .unwrap_or(85.0)
        .clamp(1.0, 100.0);
    let q_step = if q >= 99.5 {
        1
    } else if q >= 75.0 {
        (1 + ((100.0 - q) * 0.20).round() as u32).max(2)
    } else {
        (6 + ((75.0 - q) * 0.35).round() as u32).clamp(6, 32)
    };
    (q_step / 2) as u8
}

/// Execute one differential fuzz iteration on arbitrary bytes.
pub fn run(data: &[u8]) {
    if data.len() < 4 {
        return;
    }
    let mode = data[0] % 8;
    let w = DIMS[usize::from(data[1]) % DIMS.len()];
    let h = DIMS[usize::from(data[2]) % DIMS.len()];
    let flags = data[3];
    let body = &data[4..];
    let npix = (w as usize) * (h as usize);

    let lossless = flags & 1 == 0;
    let quality = if lossless {
        None
    } else {
        Some(1.0 + f32::from((flags >> 1) & 0x3F) * (99.0 / 63.0))
    };
    let pattern = flags >> 6;

    match mode {
        // 0: RGBA8 (lossless + near-lossless, opaque-alpha omission, transparent RGB zeroing)
        0 => {
            let mut rgba = fill_bytes(body, npix * 4, pattern);
            // Force all-opaque or all-transparent on some inputs to hit fast paths.
            match (flags >> 4) & 3 {
                1 => {
                    for px in rgba.chunks_exact_mut(4) {
                        px[3] = 255;
                    }
                }
                2 => {
                    for px in rgba.chunks_exact_mut(4) {
                        px[3] = 0;
                    }
                }
                _ => {}
            }
            let jxl = encode_jxl_rgba8(&rgba, w, h, quality, lossless).expect("encode_jxl_rgba8");
            verify_djxl(
                &jxl,
                &format!("rgba8 {w}x{h} lossless={lossless} q={quality:?}"),
            );

            let all_opaque = rgba.chunks_exact(4).all(|p| p[3] == 255);
            let spp = if all_opaque { 3 } else { 4 };
            let bands = decode_jxl_tile(
                &jxl,
                &layout(w, h, spp, SampleType::Uint8),
                h,
                spp as usize,
                None,
            )
            .expect("decode rgba8");
            let max_err = max_u8_quant_err(quality, lossless);
            let r = band_u8(&bands[0]);
            let g = band_u8(&bands[1]);
            let b = band_u8(&bands[2]);
            let a = if spp == 4 {
                Some(band_u8(&bands[3]))
            } else {
                None
            };
            for (i, px) in rgba.chunks_exact(4).enumerate() {
                if let Some(alpha) = a {
                    assert_eq!(alpha[i], px[3], "rgba8 {w}x{h} alpha mismatch at {i}");
                }
                if px[3] == 0 {
                    assert_eq!(
                        (r[i], g[i], b[i]),
                        (0, 0, 0),
                        "rgba8 {w}x{h} transparent rgb!=0 at {i}"
                    );
                } else {
                    assert!(r[i].abs_diff(px[0]) <= max_err, "rgba8 r diff at {i}");
                    assert!(g[i].abs_diff(px[1]) <= max_err, "rgba8 g diff at {i}");
                    assert!(b[i].abs_diff(px[2]) <= max_err, "rgba8 b diff at {i}");
                }
            }
        }

        // 1: RGB8 (lossless + near-lossless)
        1 => {
            let rgb = fill_bytes(body, npix * 3, pattern);
            let jxl = encode_jxl_rgb8(&rgb, w, h, quality, lossless).expect("encode_jxl_rgb8");
            verify_djxl(
                &jxl,
                &format!("rgb8 {w}x{h} lossless={lossless} q={quality:?}"),
            );

            let bands = decode_jxl_tile(&jxl, &layout(w, h, 3, SampleType::Uint8), h, 3, None)
                .expect("decode rgb8");
            let max_err = max_u8_quant_err(quality, lossless);
            for c in 0..3 {
                let got = band_u8(&bands[c]);
                for (i, px) in rgb.chunks_exact(3).enumerate() {
                    assert!(
                        got[i].abs_diff(px[c]) <= max_err,
                        "rgb8 {w}x{h} ch={c} at {i}: got={} exp={} max_err={max_err}",
                        got[i],
                        px[c]
                    );
                }
            }
        }

        // 2: Gray8 & GrayAlpha8 (lossless + near-lossless)
        2 => {
            let with_alpha = flags & 0x10 != 0;
            let max_err = max_u8_quant_err(quality, lossless);
            if with_alpha {
                let mut la = fill_bytes(body, npix * 2, pattern);
                if flags & 0x20 != 0 {
                    for px in la.chunks_exact_mut(2) {
                        px[1] = 255;
                    }
                }
                let jxl = encode_jxl_gray_alpha8(&la, w, h, quality, lossless)
                    .expect("encode_jxl_gray_alpha8");
                verify_djxl(&jxl, &format!("la8 {w}x{h} lossless={lossless}"));

                let all_opaque = la.chunks_exact(2).all(|p| p[1] == 255);
                let spp = if all_opaque { 1 } else { 2 };
                let bands = decode_jxl_tile(
                    &jxl,
                    &layout(w, h, spp, SampleType::Uint8),
                    h,
                    spp as usize,
                    None,
                )
                .expect("decode la8");
                let l = band_u8(&bands[0]);
                let a = if spp == 2 {
                    Some(band_u8(&bands[1]))
                } else {
                    None
                };
                for (i, px) in la.chunks_exact(2).enumerate() {
                    if let Some(alpha) = a {
                        assert_eq!(alpha[i], px[1], "la8 alpha mismatch at {i}");
                    }
                    if px[1] == 0 {
                        assert_eq!(l[i], 0, "la8 transparent luma!=0 at {i}");
                    } else {
                        assert!(l[i].abs_diff(px[0]) <= max_err, "la8 luma diff at {i}");
                    }
                }
            } else {
                let gray = fill_bytes(body, npix, pattern);
                let jxl = encode_jxl_planes(
                    JxlPlanes::U8(&[&gray]),
                    w,
                    h,
                    AlphaMode::None,
                    jxl_quality(quality, lossless),
                )
                .expect("encode_jxl_gray8");
                verify_djxl(&jxl, &format!("gray8 {w}x{h} lossless={lossless}"));

                let bands = decode_jxl_tile(&jxl, &layout(w, h, 1, SampleType::Uint8), h, 1, None)
                    .expect("decode gray8");
                let got = band_u8(&bands[0]);
                for (i, &exp) in gray.iter().enumerate() {
                    assert!(got[i].abs_diff(exp) <= max_err, "gray8 diff at {i}");
                }
            }
        }

        // 3: Zero-alloc constant empty RGBA8 tile
        3 => {
            let jxl = encode_jxl_empty_rgba8(w, h).expect("encode_jxl_empty_rgba8");
            verify_djxl(&jxl, &format!("empty_rgba8 {w}x{h}"));
            let bands = decode_jxl_tile(&jxl, &layout(w, h, 4, SampleType::Uint8), h, 4, None)
                .expect("decode empty_rgba8");
            for b in &bands {
                assert!(
                    band_u8(b).iter().all(|&v| v == 0),
                    "empty_rgba8 non-zero pixel"
                );
            }
        }

        // 4: Multi-band lossless Uint8 planes (1..=8 bands, including >4 Level 10 box)
        4 => {
            let n_bands = usize::from(flags % 8) + 1;
            let has_alpha = n_bands >= 2 && (flags & 0x20 != 0);
            let planes: Vec<Vec<u8>> = (0..n_bands)
                .map(|b| {
                    let shift = b.min(body.len());
                    fill_bytes(&body[shift..], npix, pattern.wrapping_add(b as u8))
                })
                .collect();
            let refs: Vec<&[u8]> = planes.iter().map(Vec::as_slice).collect();
            let alpha_mode = if has_alpha {
                AlphaMode::Trailing
            } else {
                AlphaMode::None
            };
            let jxl =
                encode_jxl_planes(JxlPlanes::U8(&refs), w, h, alpha_mode, JxlQuality::Lossless)
                    .expect("encode_jxl_u8_planes");
            verify_djxl(
                &jxl,
                &format!("u8_planes {w}x{h} bands={n_bands} alpha={has_alpha}"),
            );

            let bands = decode_jxl_tile(
                &jxl,
                &layout(w, h, n_bands as u16, SampleType::Uint8),
                h,
                n_bands,
                None,
            )
            .expect("decode u8_planes");
            for b in 0..n_bands {
                assert_eq!(
                    band_u8(&bands[b]),
                    planes[b].as_slice(),
                    "u8_planes band {b} mismatch"
                );
            }
        }

        // 5: Scientific lossless Uint12 & Uint16 planes (1..=10 bands, including Level 10 box)
        5 => {
            let is_u12 = flags & 0x10 != 0;
            let n_bands = usize::from(flags % 10) + 1;
            let has_alpha = n_bands >= 2 && (flags & 0x20 != 0);
            let mask: u16 = if is_u12 { 0x0FFF } else { 0xFFFF };
            let planes: Vec<Vec<u16>> = (0..n_bands)
                .map(|b| {
                    let shift = b.min(body.len());
                    fill_u16(&body[shift..], npix, pattern.wrapping_add(b as u8), mask)
                })
                .collect();
            let refs: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
            let alpha_mode = if has_alpha {
                AlphaMode::Trailing
            } else {
                AlphaMode::None
            };
            let jxl = if is_u12 {
                encode_jxl_planes(
                    JxlPlanes::U12(&refs),
                    w,
                    h,
                    alpha_mode,
                    JxlQuality::Lossless,
                )
            } else {
                encode_jxl_planes(
                    JxlPlanes::U16(&refs),
                    w,
                    h,
                    alpha_mode,
                    JxlQuality::Lossless,
                )
            }
            .expect("encode u16/u12 planes");
            let st = if is_u12 {
                SampleType::Uint12
            } else {
                SampleType::Uint16
            };
            verify_djxl(
                &jxl,
                &format!("{st:?}_planes {w}x{h} bands={n_bands} alpha={has_alpha}"),
            );

            let bands = decode_jxl_tile(&jxl, &layout(w, h, n_bands as u16, st), h, n_bands, None)
                .expect("decode u16/u12 planes");
            for b in 0..n_bands {
                assert_eq!(
                    bands[b].data.as_u16_slice(),
                    Some(planes[b].as_slice()),
                    "{st:?} band {b} mismatch"
                );
            }
        }

        // 6: Scientific lossless Float32 planes (1..=6 bands, NaN/Inf/sign-boundary torture)
        6 => {
            let n_bands = usize::from(flags % 6) + 1;
            let planes: Vec<Vec<f32>> = (0..n_bands)
                .map(|b| {
                    let shift = b.min(body.len());
                    fill_f32(&body[shift..], npix, pattern.wrapping_add(b as u8))
                })
                .collect();
            let refs: Vec<&[f32]> = planes.iter().map(Vec::as_slice).collect();
            let jxl = encode_jxl_planes(
                JxlPlanes::F32(&refs),
                w,
                h,
                AlphaMode::None,
                JxlQuality::Lossless,
            )
            .expect("encode_jxl_f32_planes");
            verify_djxl(&jxl, &format!("f32_planes {w}x{h} bands={n_bands}"));

            let bands = decode_jxl_tile(
                &jxl,
                &layout(w, h, n_bands as u16, SampleType::Float32),
                h,
                n_bands,
                None,
            )
            .expect("decode f32_planes");
            for b in 0..n_bands {
                let got = bands[b].data.as_f32_slice().expect("f32 slice");
                assert_eq!(got.len(), npix);
                for (i, (&exp, &g)) in planes[b].iter().zip(got.iter()).enumerate() {
                    if exp.is_nan() {
                        assert!(g.is_nan(), "f32 band {b} at {i}: expected NaN, got {g}");
                    } else {
                        assert_eq!(
                            g.to_bits(),
                            exp.to_bits(),
                            "f32 band {b} at {i}: got {g:?} ({:#010x}), exp {exp:?} ({:#010x})",
                            g.to_bits(),
                            exp.to_bits(),
                        );
                    }
                }
            }
        }

        // 7: Multi-group (> 1024px) framing across Uint8, Uint16, and Float32
        _ => {
            let (mw, mh) = if flags & 1 == 0 {
                (1025u32, 2u32)
            } else {
                (2u32, 1025u32)
            };
            let mnpix = (mw as usize) * (mh as usize);
            match (flags >> 1) % 3 {
                0 => {
                    let plane = fill_bytes(body, mnpix, pattern);
                    let jxl = encode_jxl_planes(
                        JxlPlanes::U8(&[&plane]),
                        mw,
                        mh,
                        AlphaMode::None,
                        JxlQuality::Lossless,
                    )
                    .expect("encode multigroup u8");
                    verify_djxl(&jxl, &format!("multigroup u8 {mw}x{mh}"));
                    let bands =
                        decode_jxl_tile(&jxl, &layout(mw, mh, 1, SampleType::Uint8), mh, 1, None)
                            .expect("decode multigroup u8");
                    assert_eq!(band_u8(&bands[0]), plane.as_slice());
                }
                1 => {
                    let plane = fill_u16(body, mnpix, pattern, 0xFFFF);
                    let jxl = encode_jxl_planes(
                        JxlPlanes::U16(&[&plane]),
                        mw,
                        mh,
                        AlphaMode::None,
                        JxlQuality::Lossless,
                    )
                    .expect("encode multigroup u16");
                    verify_djxl(&jxl, &format!("multigroup u16 {mw}x{mh}"));
                    let bands =
                        decode_jxl_tile(&jxl, &layout(mw, mh, 1, SampleType::Uint16), mh, 1, None)
                            .expect("decode multigroup u16");
                    assert_eq!(bands[0].data.as_u16_slice(), Some(plane.as_slice()));
                }
                _ => {
                    let plane = fill_f32(body, mnpix, pattern);
                    let jxl = encode_jxl_planes(
                        JxlPlanes::F32(&[&plane]),
                        mw,
                        mh,
                        AlphaMode::None,
                        JxlQuality::Lossless,
                    )
                    .expect("encode multigroup f32");
                    verify_djxl(&jxl, &format!("multigroup f32 {mw}x{mh}"));
                    let bands =
                        decode_jxl_tile(&jxl, &layout(mw, mh, 1, SampleType::Float32), mh, 1, None)
                            .expect("decode multigroup f32");
                    let got = bands[0].data.as_f32_slice().expect("f32 slice");
                    for (i, (&exp, &g)) in plane.iter().zip(got.iter()).enumerate() {
                        if exp.is_nan() {
                            assert!(g.is_nan(), "multigroup f32 at {i}: expected NaN, got {g}");
                        } else {
                            assert_eq!(
                                g.to_bits(),
                                exp.to_bits(),
                                "multigroup f32 bit mismatch at {i}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::run;

    #[test]
    fn replay_jxl_encode_seeds() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("seeds/jxl_encode");
        let mut count = 0usize;
        for entry in std::fs::read_dir(&dir).expect("read seeds/jxl_encode") {
            let path = entry.expect("seed entry").path();
            if path.is_file() {
                let bytes = std::fs::read(&path).expect("read seed");
                run(&bytes);
                count += 1;
            }
        }
        assert!(count >= 18, "expected at least 18 seeds, ran {count}");
    }

    #[test]
    fn smoke_fuzz_2000_inputs() {
        let mut state = 0x5EED_0791_CAFE_BABEu64;
        let mut next_u8 = || -> u8 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8
        };
        let mut buf = Vec::with_capacity(256);
        for _ in 0..2_000 {
            let len = 4 + usize::from(next_u8() % 128);
            buf.clear();
            for _ in 0..len {
                buf.push(next_u8());
            }
            run(&buf);
        }
    }
}
