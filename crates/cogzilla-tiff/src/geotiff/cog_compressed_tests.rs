use crate::{Compression, PlanarConfig, Predictor, parse_cog};
use bytes::BufMut;
use cogzilla_raster::SampleType;

use super::*;

fn test_encode_npy_header(descr: &str, shape: &[usize]) -> Vec<u8> {
    let mut s = String::from("(");
    for (i, d) in shape.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&d.to_string());
    }
    if shape.len() == 1 {
        s.push(',');
    }
    s.push(')');
    let mut dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {s}, }}");
    let total_unpadded = 10 + dict.len() + 1;
    let pad = (64 - (total_unpadded % 64)) % 64;
    for _ in 0..pad {
        dict.push(' ');
    }
    dict.push('\n');
    let mut out = Vec::with_capacity(10 + dict.len());
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    out
}

fn walk_ifd_tags_ascending(file: &[u8]) -> (bool, Vec<(u16, Vec<u16>)>) {
    let u16_at = |at: usize| u16::from_le_bytes([file[at], file[at + 1]]);
    let u32_at =
        |at: usize| u32::from_le_bytes([file[at], file[at + 1], file[at + 2], file[at + 3]]);
    let u64_at = |at: usize| u64::from_le_bytes(file[at..at + 8].try_into().unwrap());
    let (is_big, mut next) = match &file[..4] {
        b"II*\0" => (false, u64::from(u32_at(4))),
        b"II+\0" => (true, u64_at(8)),
        other => panic!("unexpected TIFF magic: {other:?}"),
    };
    let mut all_ifds = Vec::new();
    while next != 0 {
        let at = next as usize;
        let (n, entries_start, stride) = if is_big {
            (u64_at(at) as usize, at + 8, 20usize)
        } else {
            (usize::from(u16_at(at)), at + 2, 12usize)
        };
        let mut tags = Vec::with_capacity(n);
        for i in 0..n {
            tags.push(u16_at(entries_start + i * stride));
        }
        assert!(
            tags.windows(2).all(|w| w[0] < w[1]),
            "IFD tags not strictly ascending: {tags:?}"
        );
        all_ifds.push((tags.len() as u16, tags));
        let next_ptr_at = entries_start + n * stride;
        next = if is_big {
            u64_at(next_ptr_at)
        } else {
            u64::from(u32_at(next_ptr_at))
        };
    }
    (is_big, all_ifds)
}

fn decode_full_res_pixels_f64(file: &[u8]) -> (crate::IfdMeta, Vec<Vec<f64>>) {
    let index = parse_cog(file).expect("parse_cog");
    let ifd = index.full_res().clone();
    let pixels = decode_ifd_pixels_f64(file, &ifd);
    (ifd, pixels)
}

fn decode_ifd_pixels_f64(file: &[u8], ifd: &crate::IfdMeta) -> Vec<Vec<f64>> {
    let w = ifd.width as usize;
    let h = ifd.height as usize;
    let bands = usize::from(ifd.samples_per_pixel);
    let planar = matches!(ifd.planar_config, PlanarConfig::Planar);
    let planes = if planar { bands } else { 1 };
    let mut out = vec![vec![0.0f64; w * h]; bands];
    for plane in 0..planes {
        for ty in 0..ifd.tiles_down {
            for tx in 0..ifd.tiles_across {
                let (off, cnt) = ifd
                    .tile_byte_range(tx, ty, plane as u16)
                    .expect("tile range");
                let tile_idx = ifd.tile_index(tx, ty, plane as u16);
                let th = ifd.block_height(tile_idx as u32);
                let decoded = cogzilla_codec::decode_tile_rows_exact_unmasked(
                    &file[off as usize..off as usize + cnt as usize],
                    &ifd.layout,
                    None,
                    th,
                )
                .expect("decode tile");
                let x0 = (tx as usize) * (ifd.tile_width as usize);
                let y0 = (ty as usize) * (ifd.tile_height as usize);
                let vw = w.saturating_sub(x0).min(ifd.tile_width as usize);
                let vh = h.saturating_sub(y0).min(th as usize);
                for (bi, db) in decoded.bands.iter().enumerate() {
                    let bg = if planar { plane } else { bi };
                    for ry in 0..vh {
                        for rx in 0..vw {
                            out[bg][(y0 + ry) * w + (x0 + rx)] =
                                db.data.get_f64(ry * (ifd.tile_width as usize) + rx);
                        }
                    }
                }
            }
        }
    }
    out
}

fn synth_sample_f64(sample: GeoTiffSample, idx: usize) -> f64 {
    match sample {
        GeoTiffSample::U8 => ((idx * 37 + 5) % 256) as f64,
        GeoTiffSample::I8 => (((idx * 29) % 200) as i32 - 100) as f64,
        GeoTiffSample::U16 => ((idx * 1009 + 13) % 65535) as f64,
        GeoTiffSample::I16 => (((idx * 757) % 60000) as i32 - 30000) as f64,
        GeoTiffSample::U32 => ((idx as u32).wrapping_mul(1_000_003) % 1_000_000_000) as f64,
        GeoTiffSample::I32 => (((idx as i32).wrapping_mul(999_983)) % 1_000_000_000) as f64,
        // Within exact IEEE-754 f64 53-bit integer range for lossless f64 round-trip comparison
        GeoTiffSample::U64 => ((idx as u64).wrapping_mul(1_000_000_007) % (1u64 << 50)) as f64,
        GeoTiffSample::I64 => {
            (((idx as i64).wrapping_mul(1_000_000_007) % (1i64 << 49)) - (1i64 << 48)) as f64
        }
        GeoTiffSample::F32 => {
            if idx.is_multiple_of(19) {
                f64::NAN
            } else {
                f64::from((idx as f32) * 0.25 - 42.5)
            }
        }
        GeoTiffSample::F64 => {
            if idx.is_multiple_of(23) {
                f64::NAN
            } else {
                (idx as f64) * 0.125 - 1234.75
            }
        }
    }
}

fn write_sample_le(buf: &mut BytesMut, sample: GeoTiffSample, val: f64) {
    match sample {
        GeoTiffSample::U8 => buf.put_u8(val as u8),
        GeoTiffSample::I8 => buf.put_i8(val as i8),
        GeoTiffSample::U16 => buf.put_u16_le(val as u16),
        GeoTiffSample::I16 => buf.put_i16_le(val as i16),
        GeoTiffSample::U32 => buf.put_u32_le(val as u32),
        GeoTiffSample::I32 => buf.put_i32_le(val as i32),
        GeoTiffSample::U64 => buf.put_u64_le(val as u64),
        GeoTiffSample::I64 => buf.put_i64_le(val as i64),
        GeoTiffSample::F32 => buf.put_f32_le(val as f32),
        GeoTiffSample::F64 => buf.put_f64_le(val),
    }
}

#[test]
fn roundtrip_all_10_dtypes_layouts_compressions_predictors_and_edge_tiles() {
    use GeoTiffSample::*;
    let all_samples = [U8, I8, U16, I16, U32, I32, U64, I64, F32, F64];
    // Non-multiple dimensions exercising right & bottom partial tiles (75x43 with 32x32 tiles)
    let (w, h) = (75u32, 43u32);
    let pixels = (w * h) as usize;
    let epsg_cases: &[([f64; 4], u16)] = &[
        ([8.0, 45.0, 9.0, 46.0], 4326),
        ([-1000.0, 2000.0, 3000.0, 5000.0], 3857),
        ([399960.0, 4890240.0, 509760.0, 5000040.0], 32633),
        ([170.0, -10.0, -170.0, 10.0], 4326),
    ];

    for (s_idx, &sample) in all_samples.iter().enumerate() {
        let pred_choices = if sample.is_float() {
            [Some(Predictor::None), Some(Predictor::FloatingPoint)]
        } else {
            [Some(Predictor::None), Some(Predictor::HorizontalInt)]
        };
        for layout in [GeoTiffLayout::Chunky, GeoTiffLayout::Planar] {
            #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
            let comps: &[Compression] =
                &[Compression::None, Compression::Deflate, Compression::Zstd];
            #[cfg(not(all(feature = "c-codecs", not(target_arch = "wasm32"))))]
            let comps: &[Compression] = &[Compression::None, Compression::Deflate];
            for &comp in comps {
                for &pred in &pred_choices {
                    if comp == Compression::None && pred != Some(Predictor::None) {
                        continue;
                    }
                    for tile_size in [None, Some(32u32)] {
                        let bands: u16 = if (s_idx + (layout as usize)).is_multiple_of(2) {
                            3
                        } else {
                            2
                        };
                        let extra: &[u16] = if bands == 3 { &[0, 0] } else { &[2] };
                        let (bbox, epsg) = epsg_cases[s_idx % epsg_cases.len()];
                        let nodata = if sample.is_float() {
                            Some("nan")
                        } else if s_idx % 2 == 0 {
                            Some("-9999.5")
                        } else {
                            Some("0")
                        };
                        let spec = GeoTiffSpec {
                            width: w,
                            height: h,
                            bands,
                            sample,
                            sample_format_tag: true,
                            layout,
                            photometric: GeoTiffPhotometric::MinIsBlack,
                            extra_samples: extra,
                            nodata,
                            bbox,
                            epsg,
                        };
                        let opts = GeoTiffWriteOptions {
                            compression: comp,
                            predictor: pred,
                            tile_size,
                            overviews: false,
                            zstd_level: 3,
                            bigtiff: BigTiffMode::Auto,
                        };
                        let mut expected_bands = vec![vec![0.0f64; pixels]; usize::from(bands)];
                        for p in 0..pixels {
                            for b in 0..usize::from(bands) {
                                expected_bands[b][p] =
                                    synth_sample_f64(sample, p * 7 + b * 101 + s_idx);
                            }
                        }
                        let file = write_geotiff_with_options(&spec, opts, |buf| {
                            if layout == GeoTiffLayout::Planar {
                                for b in 0..usize::from(bands) {
                                    for p in 0..pixels {
                                        write_sample_le(buf, sample, expected_bands[b][p]);
                                    }
                                }
                            } else {
                                for p in 0..pixels {
                                    for b in 0..usize::from(bands) {
                                        write_sample_le(buf, sample, expected_bands[b][p]);
                                    }
                                }
                            }
                        });
                        let (is_big, ifds) = walk_ifd_tags_ascending(&file);
                        assert!(!is_big);
                        assert_eq!(ifds.len(), 1);
                        assert_eq!(is_geotiff_compressed(&file), comp != Compression::None);

                        let (ifd, got_bands) = decode_full_res_pixels_f64(&file);
                        assert_eq!(ifd.compression, comp);
                        let exp_pred = match opts.resolved_predictor(sample) {
                            Some(2) => Predictor::HorizontalInt,
                            Some(3) => Predictor::FloatingPoint,
                            _ => Predictor::None,
                        };
                        assert_eq!(ifd.predictor, exp_pred);
                        assert_eq!(ifd.is_stripped, tile_size.is_none());
                        for b in 0..usize::from(bands) {
                            for p in 0..pixels {
                                let exp = expected_bands[b][p];
                                let got = got_bands[b][p];
                                if exp.is_nan() {
                                    assert!(got.is_nan(), "NaN mismatch sample={sample:?}");
                                } else {
                                    assert_eq!(
                                        got, exp,
                                        "value mismatch sample={sample:?} layout={layout:?} comp={comp:?} pred={pred:?} tile={tile_size:?} b={b} p={p}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn tiled_edge_padded_300x275_with_256_tiles_and_overviews_cog_order() {
    let (w, h) = (300u32, 275u32);
    let pixels = (w * h) as usize;
    let spec = GeoTiffSpec {
        width: w,
        height: h,
        bands: 1,
        sample: GeoTiffSample::F32,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: Some("nan"),
        bbox: [0.0, 0.0, 300.0, 275.0],
        epsg: 3857,
    };
    let opts = GeoTiffWriteOptions {
        compression: Compression::Zstd,
        predictor: None,
        tile_size: Some(256),
        overviews: true,
        zstd_level: 3,
        bigtiff: BigTiffMode::Auto,
    };
    let expected: Vec<f32> = (0..pixels).map(|i| (i as f32) * 0.5).collect();
    let file = write_geotiff_with_options(&spec, opts, |buf| {
        for &v in &expected {
            buf.put_f32_le(v);
        }
    });
    let (_is_big, ifds) = walk_ifd_tags_ascending(&file);
    assert_eq!(
        ifds.len(),
        2,
        "300x275 with 256px tiles should emit 1 overview IFD (150x138)"
    );
    assert!(!ifds[0].1.contains(&254));
    assert_eq!(ifds[1].1[0], 254);

    let index = parse_cog(&file).unwrap();
    assert_eq!(index.ifds.len(), 2);
    assert_eq!((index.ifds[0].width, index.ifds[0].height), (300, 275));
    assert_eq!((index.ifds[1].width, index.ifds[1].height), (150, 138));
    // COG invariant: coarsest overview tiles come before full-res tiles, and all IFDs precede tile data.
    assert!(index.ifds[1].tile_offsets[0] < index.ifds[0].tile_offsets[0]);
    let (_ifd, got) = decode_full_res_pixels_f64(&file);
    for (i, &exp) in expected.iter().enumerate() {
        assert_eq!(got[0][i], f64::from(exp));
    }
}

#[test]
fn bigtiff_auto_upgrades_past_4gib_and_parses_cleanly() {
    // 32768 * 32768 * 4 bytes = 4,294,967,296 bytes (> u32::MAX Classic limit)
    // Streamed via 4096x4096 Zstd tiles (64 tiles) in < 2s even in unoptimized debug builds.
    let (w, h) = (32_768u32, 32_768u32);
    let spec = GeoTiffSpec {
        width: w,
        height: h,
        bands: 1,
        sample: GeoTiffSample::F32,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: Some("nan"),
        bbox: [-180.0, -90.0, 180.0, 90.0],
        epsg: 4326,
    };
    let opts = GeoTiffWriteOptions {
        compression: Compression::Zstd,
        predictor: Some(Predictor::None),
        tile_size: Some(4096),
        overviews: false,
        zstd_level: 1,
        bigtiff: BigTiffMode::Auto,
    };
    let file = write_geotiff_tiled_with_options(&spec, opts, |tx, ty, _band, dst| {
        let val = ((tx * 7 + ty * 13) as f32) * 1.25;
        let bytes = val.to_le_bytes();
        dst[..4].copy_from_slice(&bytes);
        let mut filled = 4usize;
        while filled < dst.len() {
            let take = filled.min(dst.len() - filled);
            dst.copy_within(0..take, filled);
            filled += take;
        }
    });
    assert_eq!(&file[..4], b"II+\0", "expected BigTIFF header past 4 GiB");
    let (is_big, ifds) = walk_ifd_tags_ascending(&file);
    assert!(is_big);
    assert_eq!(ifds.len(), 1);
    let index = parse_cog(&file).expect("parse BigTIFF via cogzilla-tiff");
    let ifd = index.full_res();
    assert_eq!((ifd.width, ifd.height), (w, h));
    assert_eq!(ifd.tiles_across, 8);
    assert_eq!(ifd.tiles_down, 8);
    for (tx, ty) in [(0, 0), (4, 5), (7, 7)] {
        let (off, cnt) = ifd.tile_byte_range(tx, ty, 0).unwrap();
        let decoded = cogzilla_codec::decode_tile_rows_exact_unmasked(
            &file[off as usize..off as usize + cnt as usize],
            &ifd.layout,
            None,
            4096,
        )
        .unwrap();
        let expected = ((tx * 7 + ty * 13) as f32) * 1.25;
        assert_eq!(decoded.bands[0].data.get_f32(0), expected);
        assert_eq!(decoded.bands[0].data.get_f32(4096 * 4096 - 1), expected);
    }

    // Also verify BigTiffMode::Force with Predictor 3 and >4 GiB 64-bit backpatch encoding.
    let small = GeoTiffSpec {
        width: 64,
        height: 64,
        bands: 3,
        sample: GeoTiffSample::F32,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[0, 0],
        nodata: Some("-9999.5"),
        bbox: [0.0, 0.0, 64.0, 64.0],
        epsg: 3857,
    };
    let force_opts = GeoTiffWriteOptions {
        compression: Compression::Deflate,
        predictor: Some(Predictor::FloatingPoint),
        tile_size: Some(32),
        overviews: true,
        zstd_level: 3,
        bigtiff: BigTiffMode::Force,
    };
    let forced = write_geotiff_with_options(&small, force_opts, |buf| {
        for i in 0..64 * 64 * 3 {
            buf.put_f32_le((i as f32) * 0.5);
        }
    });
    assert_eq!(&forced[..4], b"II+\0");
    let (big, ov_ifds) = walk_ifd_tags_ascending(&forced);
    assert!(big);
    assert_eq!(ov_ifds.len(), 2);
    let (_ifd, dec) = decode_full_res_pixels_f64(&forced);
    assert_eq!(dec[0][0], 0.0);
    assert_eq!(dec[2][64 * 64 - 1], ((64 * 64 * 3 - 1) as f64) * 0.5);
}

#[test]
fn smooth_4096_f32_achieves_high_compression_ratio_and_retype_reads_compressed_tiled() {
    // Use 1024x1024 4-band f32 (~16 MiB) smooth terrain ramp for fast unit-test speed
    // while verifying >= 3x reduction under both Deflate+P3 and Zstd+P3.
    let (w, h) = (1024u32, 1024u32);
    let pixels = (w * h) as usize;
    let bands = 4usize;
    let spec = GeoTiffSpec {
        width: w,
        height: h,
        bands: bands as u16,
        sample: GeoTiffSample::F32,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[0, 0, 2],
        nodata: Some("nan"),
        bbox: [0.0, 0.0, 1024.0, 1024.0],
        epsg: 3857,
    };
    let raw_bytes = pixels * bands * 4;
    for comp in [Compression::Deflate, Compression::Zstd] {
        let opts = GeoTiffWriteOptions {
            compression: comp,
            predictor: Some(Predictor::FloatingPoint),
            tile_size: Some(256),
            overviews: false,
            zstd_level: 3,
            bigtiff: BigTiffMode::Auto,
        };
        let file = write_geotiff_tiled_with_options(&spec, opts, |tx, ty, _band, dst| {
            for ry in 0..256usize {
                let y = (ty as usize) * 256 + ry;
                for rx in 0..256usize {
                    let x = (tx as usize) * 256 + rx;
                    let base = (ry * 256 + rx) * 16;
                    let elev = ((x + y) as f32) * 0.25 + 100.0;
                    dst[base..base + 4].copy_from_slice(&elev.to_le_bytes());
                    dst[base + 4..base + 8].copy_from_slice(&(elev * 0.5).to_le_bytes());
                    dst[base + 8..base + 12].copy_from_slice(&(elev * 2.0).to_le_bytes());
                    dst[base + 12..base + 16].copy_from_slice(&255.0f32.to_le_bytes());
                }
            }
        });
        assert!(
            file.len() * 3 <= raw_bytes,
            "expected >=3x compression for {comp:?}: {} vs {raw_bytes}",
            file.len()
        );
    }

    // Verify retype_f32_geotiff_with_options reads back a compressed tiled Predictor-3 GeoTIFF
    let small_spec = GeoTiffSpec {
        width: 30,
        height: 20,
        bands: 2,
        sample: GeoTiffSample::F32,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[2],
        nodata: Some("nan"),
        bbox: [0.0, 0.0, 30.0, 20.0],
        epsg: 3857,
    };
    let src_opts = GeoTiffWriteOptions {
        compression: Compression::Zstd,
        predictor: Some(Predictor::FloatingPoint),
        tile_size: Some(16),
        overviews: false,
        zstd_level: 3,
        bigtiff: BigTiffMode::Auto,
    };
    let src_tif = write_geotiff_with_options(&small_spec, src_opts, |buf| {
        for i in 0..600usize {
            buf.put_f32_le((i as f32) + 1.0);
            buf.put_f32_le(255.0);
        }
    });
    let dst_opts = GeoTiffWriteOptions {
        compression: Compression::Deflate,
        predictor: Some(Predictor::HorizontalInt),
        tile_size: Some(16),
        overviews: false,
        zstd_level: 3,
        bigtiff: BigTiffMode::Auto,
    };
    let retyped =
        retype_f32_geotiff_with_options(&src_tif, SampleType::Uint16, true, None, |v| v, dst_opts)
            .expect("retype compressed tiled f32 -> compressed tiled u16");
    let (ifd, got) = decode_full_res_pixels_f64(&retyped);
    assert_eq!(ifd.sample_type, SampleType::Uint16);
    assert_eq!(ifd.compression, Compression::Deflate);
    assert_eq!(ifd.predictor, Predictor::HorizontalInt);
    assert_eq!(got[0][0], 1.0);
    assert_eq!(got[0][599], 600.0);
    assert_eq!(got[1][0], f64::from(u16::MAX));
}

#[test]
fn encode_geotiff_from_npy_with_nodata_preserves_tag_across_dtypes_and_omits_when_masked() {
    let cases = [
        (
            "<i2",
            (-9999i16).to_le_bytes().repeat(4),
            "-9999",
            Some(-9999i64),
            None,
            Some(-9999.0f64),
        ),
        (
            "<i8",
            9_007_199_254_740_993i64.to_le_bytes().repeat(4),
            "9007199254740993",
            Some(9_007_199_254_740_993),
            Some(9_007_199_254_740_993u64),
            Some(9_007_199_254_740_992.0),
        ),
        (
            "<u8",
            9_007_199_254_740_995u64.to_le_bytes().repeat(4),
            "9007199254740995",
            Some(9_007_199_254_740_995),
            Some(9_007_199_254_740_995),
            Some(9_007_199_254_740_996.0),
        ),
        (
            "<f8",
            (-9999.5f64).to_le_bytes().repeat(4),
            "-9999.5",
            None,
            None,
            Some(-9999.5),
        ),
    ];
    for (descr, payload, nd_str, exp_i64, exp_u64, exp_f64) in cases {
        let mut npy = test_encode_npy_header(descr, &[1, 2, 2]);
        npy.extend_from_slice(&payload);
        let tif = encode_geotiff_from_npy_with_nodata_and_options(
            &npy,
            [8.0, 45.0, 9.0, 46.0],
            4326,
            false,
            Some(nd_str),
            GeoTiffWriteOptions::default(),
        )
        .expect("encode with nodata");
        let idx = crate::parse_cog(&tif).expect("parse encoded geotiff");
        assert_eq!(idx.nodata_i64, exp_i64, "dtype {descr} nodata_i64");
        assert_eq!(idx.nodata_u64, exp_u64, "dtype {descr} nodata_u64");
        assert_eq!(idx.nodata_f64, exp_f64, "dtype {descr} nodata_f64");

        // When return_mask=true (2 planes: data + mask), GDAL_NODATA must be omitted.
        let mut npy_masked = test_encode_npy_header(descr, &[2, 2, 2]);
        npy_masked.extend_from_slice(&payload);
        npy_masked.extend_from_slice(&payload);
        let tif_masked = encode_geotiff_from_npy_with_nodata_and_options(
            &npy_masked,
            [8.0, 45.0, 9.0, 46.0],
            4326,
            true,
            Some(nd_str),
            GeoTiffWriteOptions::default(),
        )
        .expect("encode masked");
        let idx_masked = crate::parse_cog(&tif_masked).expect("parse masked geotiff");
        assert_eq!(
            idx_masked.nodata_i64, None,
            "masked {descr} must omit GDAL_NODATA"
        );
        assert_eq!(
            idx_masked.nodata_u64, None,
            "masked {descr} must omit GDAL_NODATA"
        );
        assert_eq!(
            idx_masked.nodata_f64, None,
            "masked {descr} must omit GDAL_NODATA"
        );
    }
}

#[test]
fn encode_geotiff_from_npy_handles_all_10_dtypes_including_u64_i64() {
    for (descr, sample) in [
        ("|u1", SampleType::Uint8),
        ("|i1", SampleType::Int8),
        ("<u2", SampleType::Uint16),
        ("<i2", SampleType::Int16),
        ("<u4", SampleType::Uint32),
        ("<i4", SampleType::Int32),
        ("|u8", SampleType::Uint64),
        ("<u8", SampleType::Uint64),
        ("<i8", SampleType::Int64),
        ("<f4", SampleType::Float32),
        ("<f8", SampleType::Float64),
    ] {
        let hdr = test_encode_npy_header(descr, &[1, 3, 4]);
        let mut npy = hdr;
        let bw = sample.bytes_per_sample();
        for i in 0..12usize {
            match sample {
                SampleType::Uint8 => npy.push((i as u8) + 10),
                SampleType::Int8 => npy.push(((i as i8) - 5) as u8),
                SampleType::Uint16 => npy.extend_from_slice(&((i as u16) * 100).to_le_bytes()),
                SampleType::Int16 => npy.extend_from_slice(&(((i as i16) - 5) * 100).to_le_bytes()),
                SampleType::Uint32 => npy.extend_from_slice(&((i as u32) * 100_000).to_le_bytes()),
                SampleType::Int32 => {
                    npy.extend_from_slice(&(((i as i32) - 5) * 100_000).to_le_bytes())
                }
                SampleType::Uint64 => {
                    npy.extend_from_slice(&((i as u64) * 1_000_000_000_000).to_le_bytes())
                }
                SampleType::Int64 => {
                    npy.extend_from_slice(&(((i as i64) - 5) * 1_000_000_000_000).to_le_bytes())
                }
                SampleType::Float32 => npy.extend_from_slice(&((i as f32) * 1.5).to_le_bytes()),
                SampleType::Float64 => npy.extend_from_slice(&((i as f64) * 1.5).to_le_bytes()),
                _ => unreachable!(),
            }
        }
        let _ = bw;
        let tif = encode_geotiff_from_npy_with_options(
            &npy,
            [8.0, 45.0, 9.0, 46.0],
            4326,
            false,
            GeoTiffWriteOptions {
                compression: Compression::Zstd,
                predictor: None,
                tile_size: Some(16),
                overviews: false,
                zstd_level: 3,
                bigtiff: BigTiffMode::Auto,
            },
        )
        .unwrap_or_else(|| panic!("encode npy descr={descr}"));
        let (ifd, _got) = decode_full_res_pixels_f64(&tif);
        assert_eq!(ifd.sample_type, sample, "descr={descr}");
    }
}

#[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
#[test]
fn try_write_geotiff_with_options_emits_zstd_when_c_codecs_enabled() {
    let spec = GeoTiffSpec {
        width: 32,
        height: 32,
        bands: 1,
        sample: GeoTiffSample::F32,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: Some("nan"),
        bbox: [0.0, 0.0, 32.0, 32.0],
        epsg: 3857,
    };
    let opts = GeoTiffWriteOptions {
        compression: Compression::Zstd,
        predictor: Some(Predictor::FloatingPoint),
        tile_size: Some(16),
        overviews: false,
        zstd_level: 3,
        bigtiff: BigTiffMode::Auto,
    };
    let file = try_write_geotiff_with_options(&spec, opts, |buf| {
        for i in 0..(32 * 32) {
            buf.put_f32_le(i as f32);
        }
    })
    .expect("zstd geotiff succeeds with c-codecs");
    let (ifd, got) = decode_full_res_pixels_f64(&file);
    assert_eq!(ifd.compression, Compression::Zstd);
    assert_eq!(got[0][0], 0.0);
    assert_eq!(got[0][32 * 32 - 1], (32 * 32 - 1) as f64);
}

#[cfg(not(all(feature = "c-codecs", not(target_arch = "wasm32"))))]
#[test]
fn zstd_without_c_codecs_errors_on_try_and_downgrades_on_legacy_wrappers() {
    let spec = GeoTiffSpec {
        width: 32,
        height: 32,
        bands: 1,
        sample: GeoTiffSample::F32,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: Some("nan"),
        bbox: [0.0, 0.0, 32.0, 32.0],
        epsg: 3857,
    };
    for tile_size in [None, Some(16)] {
        let opts = GeoTiffWriteOptions {
            compression: Compression::Zstd,
            predictor: Some(Predictor::FloatingPoint),
            tile_size,
            overviews: false,
            zstd_level: 3,
            bigtiff: BigTiffMode::Auto,
        };
        let err = try_write_geotiff_with_options(&spec, opts, |buf| {
            for i in 0..(32 * 32) {
                buf.put_f32_le(i as f32);
            }
        })
        .expect_err("try_write_geotiff_with_options must reject Zstd without c-codecs");
        assert!(matches!(err, cogzilla_codec::CodecError::Unsupported(_)));

        let file = write_geotiff_with_options(&spec, opts, |buf| {
            for i in 0..(32 * 32) {
                buf.put_f32_le(i as f32);
            }
        });
        let (ifd, got) = decode_full_res_pixels_f64(&file);
        assert_eq!(ifd.compression, Compression::Deflate);
        assert_eq!(got[0][0], 0.0);
        assert_eq!(got[0][32 * 32 - 1], (32 * 32 - 1) as f64);
    }
}

#[test]
fn try_write_geotiff_tiled_returns_err_on_overflow_and_ok_on_valid() {
    let spec = GeoTiffSpec {
        width: 32,
        height: 32,
        bands: 1,
        sample: GeoTiffSample::F32,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: None,
        bbox: [0.0, 0.0, 32.0, 32.0],
        epsg: 3857,
    };
    let ok_opts = GeoTiffWriteOptions {
        compression: Compression::Deflate,
        tile_size: Some(16),
        ..Default::default()
    };
    let bytes = try_write_geotiff_tiled_with_options(&spec, ok_opts, |_tx, _ty, _b, dst| {
        dst.fill(0);
    })
    .expect("valid tiled deflate geotiff");
    assert!(!bytes.is_empty());

    let overflow_opts = GeoTiffWriteOptions {
        compression: Compression::None,
        tile_size: Some(u32::MAX - 15),
        ..Default::default()
    };
    let err = try_write_geotiff_tiled_with_options(
        &GeoTiffSpec {
            bands: u16::MAX,
            sample: GeoTiffSample::F64,
            ..spec
        },
        overflow_opts,
        |_tx, _ty, _b, _dst| {},
    )
    .expect_err("overflowing tile byte size must return Err, not panic");
    assert!(matches!(err, cogzilla_codec::CodecError::Unsupported(_)));
    assert!(err.to_string().contains("overflows usize"));
}

#[test]
fn try_write_geotiff_enforces_tile_size_multiple_of_16_buffered_and_callback() {
    let spec = GeoTiffSpec {
        width: 32,
        height: 32,
        bands: 1,
        sample: GeoTiffSample::U8,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: None,
        bbox: [0.0, 0.0, 32.0, 32.0],
        epsg: 3857,
    };
    let affine = [1.0, 0.0, 0.0, 0.0, -1.0, 32.0];

    // Reject 0 and non-multiples of 16 across buffered, affine, and callback-based writers.
    for bad_ts in [0u32, 1, 15, 17, 20, 255] {
        let opts = GeoTiffWriteOptions {
            compression: Compression::Deflate,
            tile_size: Some(bad_ts),
            ..Default::default()
        };

        let mut buffered_called = false;
        let err = try_write_geotiff_with_options(&spec, opts, |buf| {
            buffered_called = true;
            buf.put_bytes(0, 32 * 32);
        })
        .expect_err("buffered writer must reject non-multiple-of-16 tile_size");
        assert!(
            !buffered_called,
            "buffered callback must not run for invalid tile_size={bad_ts}"
        );
        assert!(matches!(err, cogzilla_codec::CodecError::Unsupported(_)));
        assert!(
            err.to_string().contains("positive multiple of 16"),
            "unexpected error message for tile_size={bad_ts}: {err}"
        );

        let err_affine = try_write_geotiff_affine_with_options(&spec, affine, opts, |buf| {
            buf.put_bytes(0, 32 * 32);
        })
        .expect_err("affine writer must reject non-multiple-of-16 tile_size");
        assert!(matches!(
            err_affine,
            cogzilla_codec::CodecError::Unsupported(_)
        ));
        assert!(err_affine.to_string().contains("positive multiple of 16"));

        let mut tile_called = false;
        let err_tiled = try_write_geotiff_tiled_with_options(&spec, opts, |_tx, _ty, _b, _dst| {
            tile_called = true;
        })
        .expect_err("callback tiled writer must reject non-multiple-of-16 tile_size");
        assert!(
            !tile_called,
            "tile callback must not run for invalid tile_size={bad_ts}"
        );
        assert!(matches!(
            err_tiled,
            cogzilla_codec::CodecError::Unsupported(_)
        ));
        assert!(err_tiled.to_string().contains("positive multiple of 16"));
    }

    // Valid multiples of 16 produce valid tiled GeoTIFFs with matching TileWidth/TileLength.
    for good_ts in [16u32, 32] {
        let opts = GeoTiffWriteOptions {
            compression: Compression::Deflate,
            tile_size: Some(good_ts),
            ..Default::default()
        };

        let file_buf = try_write_geotiff_with_options(&spec, opts, |buf| {
            buf.put_bytes(7, 32 * 32);
        })
        .expect("buffered writer must accept valid multiple-of-16 tile_size");
        let (ifd_buf, _) = decode_full_res_pixels_f64(&file_buf);
        assert!(!ifd_buf.is_stripped);
        assert_eq!(ifd_buf.tile_width, good_ts);
        assert_eq!(ifd_buf.tile_height, good_ts);

        let file_affine = try_write_geotiff_affine_with_options(&spec, affine, opts, |buf| {
            buf.put_bytes(7, 32 * 32);
        })
        .expect("affine writer must accept valid multiple-of-16 tile_size");
        let (ifd_affine, _) = decode_full_res_pixels_f64(&file_affine);
        assert!(!ifd_affine.is_stripped);
        assert_eq!(ifd_affine.tile_width, good_ts);
        assert_eq!(ifd_affine.tile_height, good_ts);

        let file_tiled = try_write_geotiff_tiled_with_options(&spec, opts, |_tx, _ty, _b, dst| {
            dst.fill(7);
        })
        .expect("callback tiled writer must accept valid multiple-of-16 tile_size");
        let (ifd_tiled, _) = decode_full_res_pixels_f64(&file_tiled);
        assert!(!ifd_tiled.is_stripped);
        assert_eq!(ifd_tiled.tile_width, good_ts);
        assert_eq!(ifd_tiled.tile_height, good_ts);
    }

    // None produces a valid stripped GeoTIFF for buffered/affine writers, and default 256-tile COG for tiled writer.
    let strip_opts = GeoTiffWriteOptions {
        compression: Compression::Deflate,
        tile_size: None,
        ..Default::default()
    };
    let file_strip = try_write_geotiff_with_options(&spec, strip_opts, |buf| {
        buf.put_bytes(3, 32 * 32);
    })
    .expect("buffered writer with tile_size=None must emit stripped GeoTIFF");
    let (ifd_strip, _) = decode_full_res_pixels_f64(&file_strip);
    assert!(ifd_strip.is_stripped);

    let file_affine_strip =
        try_write_geotiff_affine_with_options(&spec, affine, strip_opts, |buf| {
            buf.put_bytes(3, 32 * 32);
        })
        .expect("affine writer with tile_size=None must emit stripped GeoTIFF");
    let (ifd_affine_strip, _) = decode_full_res_pixels_f64(&file_affine_strip);
    assert!(ifd_affine_strip.is_stripped);

    let file_tiled_default =
        try_write_geotiff_tiled_with_options(&spec, strip_opts, |_tx, _ty, _b, dst| {
            dst.fill(3);
        })
        .expect("callback tiled writer with tile_size=None must default to 256x256 tiles");
    let (ifd_tiled_default, _) = decode_full_res_pixels_f64(&file_tiled_default);
    assert!(!ifd_tiled_default.is_stripped);
    assert_eq!(ifd_tiled_default.tile_width, 256);
    assert_eq!(ifd_tiled_default.tile_height, 256);
}

/// Read raw 8-byte little-endian samples from every pixel of an uncompressed tiled IFD.
fn read_uncompressed_ifd_8byte_pixels(file: &[u8], ifd: &crate::IfdMeta) -> Vec<[u8; 8]> {
    assert!(!ifd.is_stripped);
    assert_eq!(ifd.samples_per_pixel, 1);
    let w = ifd.width as usize;
    let h = ifd.height as usize;
    let tw = ifd.tile_width as usize;
    let th = ifd.tile_height as usize;
    let mut out = vec![[0u8; 8]; w * h];
    for ty in 0..ifd.tiles_down {
        for tx in 0..ifd.tiles_across {
            let (off, cnt) = ifd.tile_byte_range(tx, ty, 0).expect("tile byte range");
            let tile = &file[off as usize..off as usize + cnt as usize];
            let (chunks, rem) = tile.as_chunks::<8>();
            assert!(rem.is_empty());
            assert_eq!(chunks.len(), tw * th);
            let x0 = (tx as usize) * tw;
            let y0 = (ty as usize) * th;
            let vw = w.saturating_sub(x0).min(tw);
            let vh = h.saturating_sub(y0).min(th);
            for ry in 0..vh {
                for rx in 0..vw {
                    out[(y0 + ry) * w + (x0 + rx)] = chunks[ry * tw + rx];
                }
            }
        }
    }
    out
}

#[test]
fn odd_width_overview_averages_by_pixel_overlap() {
    let spec = GeoTiffSpec {
        width: 17,
        height: 16,
        bands: 1,
        sample: GeoTiffSample::F64,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: None,
        bbox: [0.0, 0.0, 17.0, 16.0],
        epsg: 3857,
    };
    let opts = GeoTiffWriteOptions {
        tile_size: Some(16),
        overviews: true,
        ..Default::default()
    };
    let file = try_write_geotiff_with_options(&spec, opts, |buf| {
        for i in 0..17 * 16 {
            buf.put_f64_le(if i % 17 == 15 { 100.0 } else { 0.0 });
        }
    })
    .unwrap();
    let index = parse_cog(&file).unwrap();
    let overview = &index.ifds[1];
    assert_eq!((overview.width, overview.height), (9, 8));
    for row in read_uncompressed_ifd_8byte_pixels(&file, overview).chunks_exact(9) {
        assert!((f64::from_le_bytes(row[7]) - 100.0 / 17.0).abs() < 1e-9);
        assert!((f64::from_le_bytes(row[8]) - 800.0 / 17.0).abs() < 1e-9);
    }
}

#[test]
fn odd_overview_preserves_integer_precision_and_mask_footprint() {
    let base = u64::MAX - 17 * 17;
    let mut values = [base; 17 * 17];
    values[15 * 17 + 15] = u64::MAX;
    let source: Vec<_> = values.into_iter().flat_map(u64::to_le_bytes).collect();
    let spec = sizing_spec_2836((17, 17), 1, GeoTiffSample::U64, GeoTiffLayout::Chunky, None);
    let plan = TiffValidityPlan::declared(&spec);
    let p = Downsample2xParams {
        src_w: 17,
        src_h: 17,
        plan: &plan,
    };
    let (raw, _) = downsample_2x_raw(&source, SampleValidity::ALL_VALID, p);
    let mut mask = [0; 17 * 17];
    mask[15 * 17 + 15] = 1;
    let (masked, valid) = downsample_2x_raw(
        &source,
        SampleValidity {
            opacity: Opacity::U8(&mask),
            ..SampleValidity::ALL_VALID
        },
        p,
    );
    let overview_mask = downsample_2x_mask(&mask, 17, 17, false);
    let valid = valid.view(1, 81, None);
    for (i, &m) in overview_mask.iter().enumerate() {
        assert_eq!(valid.is_sample_valid(0, i), m != 0);
    }
    for i in 0..81 {
        let overlap = match (i % 9, i / 9) {
            (7, 7) => 1,
            (8, 7) | (7, 8) => 8,
            (8, 8) => 64,
            _ => 0,
        };
        assert_eq!(
            u64::from_le_bytes(raw.as_chunks::<8>().0[i]),
            base + overlap
        );
        assert_eq!(overview_mask[i], u8::from(overlap > 0));
        assert_eq!(
            u64::from_le_bytes(masked.as_chunks::<8>().0[i]),
            if overlap > 0 { u64::MAX } else { 0 }
        );
    }
}

#[test]
fn overviews_preserve_constant_u64_i64_and_large_f64_across_all_ifds() {
    let affine = [1.0, 0.0, 0.0, 0.0, -1.0, 64.0];
    let opts = GeoTiffWriteOptions {
        compression: Compression::None,
        predictor: None,
        tile_size: Some(16),
        overviews: true,
        zstd_level: 3,
        bigtiff: BigTiffMode::Auto,
    };
    let make_spec = |sample: GeoTiffSample| GeoTiffSpec {
        width: 64,
        height: 64,
        bands: 1,
        sample,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: None,
        bbox: [0.0, 0.0, 64.0, 64.0],
        epsg: 3857,
    };

    // Constant uint64: 2^53 + 1 and u64::MAX must remain exact in 64x64, 32x32, and 16x16 IFDs.
    for expected in [9_007_199_254_740_993u64, u64::MAX] {
        let file = try_write_geotiff_affine_with_options(
            &make_spec(GeoTiffSample::U64),
            affine,
            opts,
            |buf| {
                for _ in 0..64 * 64 {
                    buf.put_u64_le(expected);
                }
            },
        )
        .expect("write constant u64 geotiff with overviews");
        let index = parse_cog(&file).expect("parse u64 geotiff");
        assert_eq!(index.ifds.len(), 3);
        assert_eq!((index.ifds[0].width, index.ifds[0].height), (64, 64));
        assert_eq!((index.ifds[1].width, index.ifds[1].height), (32, 32));
        assert_eq!((index.ifds[2].width, index.ifds[2].height), (16, 16));
        for (level, ifd) in index.ifds.iter().enumerate() {
            let pixels = read_uncompressed_ifd_8byte_pixels(&file, ifd);
            assert!(
                pixels.iter().all(|&b| u64::from_le_bytes(b) == expected),
                "u64 constant {expected} drifted in IFD level {level}"
            );
        }
    }

    // Constant int64: -(2^53 + 1) and i64::MIN must remain exact in 64x64, 32x32, and 16x16 IFDs.
    for expected in [-9_007_199_254_740_993i64, i64::MIN] {
        let file = try_write_geotiff_affine_with_options(
            &make_spec(GeoTiffSample::I64),
            affine,
            opts,
            |buf| {
                for _ in 0..64 * 64 {
                    buf.put_i64_le(expected);
                }
            },
        )
        .expect("write constant i64 geotiff with overviews");
        let index = parse_cog(&file).expect("parse i64 geotiff");
        assert_eq!(index.ifds.len(), 3);
        assert_eq!((index.ifds[1].width, index.ifds[1].height), (32, 32));
        assert_eq!((index.ifds[2].width, index.ifds[2].height), (16, 16));
        for (level, ifd) in index.ifds.iter().enumerate() {
            let pixels = read_uncompressed_ifd_8byte_pixels(&file, ifd);
            assert!(
                pixels.iter().all(|&b| i64::from_le_bytes(b) == expected),
                "i64 constant {expected} drifted in IFD level {level}"
            );
        }
    }

    // Constant float64: 1e308, -1e308, and f64::MAX must remain finite and exact in all IFDs.
    for expected in [1e308_f64, -1e308_f64, f64::MAX] {
        let file = try_write_geotiff_affine_with_options(
            &make_spec(GeoTiffSample::F64),
            affine,
            opts,
            |buf| {
                for _ in 0..64 * 64 {
                    buf.put_f64_le(expected);
                }
            },
        )
        .expect("write constant f64 geotiff with overviews");
        let index = parse_cog(&file).expect("parse f64 geotiff");
        assert_eq!(index.ifds.len(), 3);
        assert_eq!((index.ifds[1].width, index.ifds[1].height), (32, 32));
        assert_eq!((index.ifds[2].width, index.ifds[2].height), (16, 16));
        for (level, ifd) in index.ifds.iter().enumerate() {
            let pixels = read_uncompressed_ifd_8byte_pixels(&file, ifd);
            assert!(
                pixels.iter().all(|&b| {
                    let v = f64::from_le_bytes(b);
                    v.is_finite() && v == expected
                }),
                "f64 constant {expected} overflowed or drifted in IFD level {level}"
            );
        }
    }
}

#[test]
fn overviews_mixed_values_u64_i64_and_f64_with_nodata() {
    let affine = [1.0, 0.0, 0.0, 0.0, -1.0, 64.0];
    let opts = GeoTiffWriteOptions {
        compression: Compression::None,
        predictor: None,
        tile_size: Some(16),
        overviews: true,
        zstd_level: 3,
        bigtiff: BigTiffMode::Auto,
    };
    let make_spec = |sample: GeoTiffSample, nodata: Option<&'static str>| GeoTiffSpec {
        width: 64,
        height: 64,
        bands: 1,
        sample,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata,
        bbox: [0.0, 0.0, 64.0, 64.0],
        epsg: 3857,
    };

    // Mixed uint64: 2x2 blocks of [2^53+1, 2^53+1, 2^53+2, 2^53+2] -> exact mean 2^53+1.5 -> rounds half away from zero to 2^53+2.
    let base_u = 9_007_199_254_740_993u64;
    let file_u64 = try_write_geotiff_affine_with_options(
        &make_spec(GeoTiffSample::U64, None),
        affine,
        opts,
        |buf| {
            for y in 0..64 {
                for _x in 0..64 {
                    let v = if y % 2 == 0 { base_u } else { base_u + 1 };
                    buf.put_u64_le(v);
                }
            }
        },
    )
    .expect("write mixed u64 geotiff");
    let idx_u64 = parse_cog(&file_u64).expect("parse mixed u64");
    assert_eq!(idx_u64.ifds.len(), 3);
    for level in [1usize, 2] {
        let pixels = read_uncompressed_ifd_8byte_pixels(&file_u64, &idx_u64.ifds[level]);
        assert!(pixels.iter().all(|&b| u64::from_le_bytes(b) == base_u + 1));
    }

    // Mixed int64: 2x2 blocks of [-(2^53+1), -(2^53+1), -(2^53+2), -(2^53+2)] -> -((2^53)+1.5) -> rounds half away from zero to -(2^53+2).
    let base_i = -9_007_199_254_740_993i64;
    let file_i64 = try_write_geotiff_affine_with_options(
        &make_spec(GeoTiffSample::I64, None),
        affine,
        opts,
        |buf| {
            for y in 0..64 {
                for _x in 0..64 {
                    let v = if y % 2 == 0 { base_i } else { base_i - 1 };
                    buf.put_i64_le(v);
                }
            }
        },
    )
    .expect("write mixed i64 geotiff");
    let idx_i64 = parse_cog(&file_i64).expect("parse mixed i64");
    assert_eq!(idx_i64.ifds.len(), 3);
    for level in [1usize, 2] {
        let pixels = read_uncompressed_ifd_8byte_pixels(&file_i64, &idx_i64.ifds[level]);
        assert!(pixels.iter().all(|&b| i64::from_le_bytes(b) == base_i - 1));
    }

    // Mixed float64 with count=3 (one NaN nodata per 2x2 block):
    // top-half 2x2 blocks: [1e308, 1e308, 1e308, NaN] -> exact 1e308 in 32x32 and 16x16.
    // bottom-half 2x2 blocks: [1e308, 1e308, 0.0, NaN] -> finite 2/3 * 1e308 in 32x32 and 16x16.
    let file_f64 = try_write_geotiff_affine_with_options(
        &make_spec(GeoTiffSample::F64, Some("nan")),
        affine,
        opts,
        |buf| {
            for y in 0..64 {
                for x in 0..64 {
                    let v = match (y % 2, x % 2) {
                        (1, 1) => f64::NAN,
                        (1, 0) if y >= 32 => 0.0,
                        _ => 1e308_f64,
                    };
                    buf.put_f64_le(v);
                }
            }
        },
    )
    .expect("write mixed f64 geotiff with nodata");
    let idx_f64 = parse_cog(&file_f64).expect("parse mixed f64");
    assert_eq!(idx_f64.ifds.len(), 3);
    let expected_two_thirds = (2.0 * (1e308_f64 * 0.25)) / 0.75;
    for level in [1usize, 2] {
        let ifd = &idx_f64.ifds[level];
        let w = ifd.width as usize;
        let h = ifd.height as usize;
        let pixels = read_uncompressed_ifd_8byte_pixels(&file_f64, ifd);
        for y in 0..h {
            for x in 0..w {
                let got = f64::from_le_bytes(pixels[y * w + x]);
                assert!(
                    got.is_finite(),
                    "expected finite pixel at level {level} ({x},{y}), got {got}"
                );
                if y < h / 2 {
                    assert_eq!(got, 1e308_f64);
                } else {
                    assert_eq!(got, expected_two_thirds);
                }
            }
        }
    }
}

#[test]
fn mean_helpers_edge_cases() {
    let mean_u64_4 =
        |v: [u64; 4]| integer_mean(v.map(|x| (i128::from(x), 1)).into_iter()).unwrap() as u64;
    let mean_i64_4 =
        |v: [i64; 4]| integer_mean(v.map(|x| (i128::from(x), 1)).into_iter()).unwrap() as i64;
    let mean_f64_4 = |v: [f64; 4]| {
        float_mean(
            &v.into_iter()
                .filter(|x| !x.is_nan())
                .map(|x| (x, 1))
                .collect::<Vec<_>>(),
        )
    };
    // u64 rounding half away from zero and u64::MAX without overflow
    assert_eq!(mean_u64_4([u64::MAX; 4]), u64::MAX);
    assert_eq!(
        mean_u64_4([u64::MAX, u64::MAX, u64::MAX - 1, u64::MAX - 1]),
        u64::MAX
    );
    assert_eq!(
        mean_u64_4([u64::MAX, u64::MAX - 1, u64::MAX - 1, u64::MAX - 1]),
        u64::MAX - 1
    );

    // i64 rounding half away from zero (positive and negative) and extremes without overflow
    assert_eq!(mean_i64_4([i64::MIN; 4]), i64::MIN);
    assert_eq!(mean_i64_4([i64::MAX; 4]), i64::MAX);
    assert_eq!(mean_i64_4([0, 0, 1, 1]), 1);
    assert_eq!(mean_i64_4([0, 0, -1, -1]), -1);
    assert_eq!(mean_i64_4([0, 0, 0, -1]), 0);
    assert_eq!(mean_i64_4([i64::MIN, i64::MIN, i64::MAX, i64::MAX]), -1);

    // f64 across count 0..=4, extremes, cancellation, and subnormals
    assert!(mean_f64_4([f64::NAN; 4]).is_nan());
    for v in [1e308_f64, -1e308_f64, f64::MAX, -f64::MAX, 1.7e308_f64] {
        assert_eq!(mean_f64_4([v, f64::NAN, f64::NAN, f64::NAN]), v);
        assert_eq!(mean_f64_4([v, v, f64::NAN, f64::NAN]), v);
        assert_eq!(mean_f64_4([v, v, v, f64::NAN]), v);
        assert_eq!(mean_f64_4([v, v, v, v]), v);
    }
    assert_eq!(mean_f64_4([1e308, 1e308, -1e308, -1e308]), 0.0);
    assert_eq!(mean_f64_4([f64::MIN_POSITIVE; 4]), f64::MIN_POSITIVE);
    assert_eq!(mean_f64_4([f64::INFINITY, 1.0, 1.0, 1.0]), f64::INFINITY);
    assert!(mean_f64_4([f64::INFINITY, f64::NEG_INFINITY, 1.0, 1.0]).is_nan());
}

fn read_ifd_band_u8(file: &[u8], ifd: &crate::IfdMeta) -> Vec<Vec<u8>> {
    let w = ifd.width as usize;
    let h = ifd.height as usize;
    let bands = ifd.samples_per_pixel as usize;
    let planar = matches!(ifd.planar_config, crate::PlanarConfig::Planar) && bands > 1;
    let planes = if planar { bands } else { 1 };
    let mut out = vec![vec![0u8; w * h]; bands];
    for plane in 0..planes {
        for ty in 0..ifd.tiles_down {
            for tx in 0..ifd.tiles_across {
                let (off, cnt) = ifd
                    .tile_byte_range(tx, ty, plane as u16)
                    .expect("tile range");
                let slice = &file[off as usize..off as usize + cnt as usize];
                let tile_idx = ifd.tile_index(tx, ty, plane as u16);
                let tile_h = ifd.block_height(tile_idx as u32);
                let decoded = cogzilla_codec::decode_tile_rows_exact_unmasked(
                    slice,
                    &ifd.layout,
                    None,
                    tile_h,
                )
                .expect("decode tile");
                let x0 = (tx as usize) * (ifd.tile_width as usize);
                let y0 = (ty as usize) * (ifd.tile_height as usize);
                let vw = w.saturating_sub(x0).min(ifd.tile_width as usize);
                let vh = h.saturating_sub(y0).min(tile_h as usize);
                for (b_local, db) in decoded.bands.iter().enumerate() {
                    let b_global = if planar { plane } else { b_local };
                    for ry in 0..vh {
                        for rx in 0..vw {
                            let src_i = ry * (ifd.tile_width as usize) + rx;
                            out[b_global][(y0 + ry) * w + (x0 + rx)] =
                                db.data.get_f64(src_i).round() as u8;
                        }
                    }
                }
            }
        }
    }
    out
}

#[test]
fn overviews_u8_with_alpha_mask_exclude_transparent_pixels_and_keep_binary_mask() {
    let opts = GeoTiffWriteOptions {
        compression: Compression::None,
        predictor: None,
        tile_size: Some(256),
        overviews: true,
        zstd_level: 3,
        bigtiff: BigTiffMode::Auto,
    };
    let valid_cols = 301usize;
    for layout in [GeoTiffLayout::Chunky, GeoTiffLayout::Planar] {
        let spec = GeoTiffSpec {
            width: 1024,
            height: 1024,
            bands: 2,
            sample: GeoTiffSample::U8,
            sample_format_tag: true,
            layout,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[2],
            nodata: None,
            bbox: [0.0, 0.0, 1024.0, 1024.0],
            epsg: 3857,
        };
        let file = try_write_geotiff_with_options(&spec, opts, |buf| {
            if layout == GeoTiffLayout::Planar {
                for _y in 0..1024 {
                    for x in 0..1024 {
                        buf.put_u8(if x < valid_cols { 200 } else { 0 });
                    }
                }
                for _y in 0..1024 {
                    for x in 0..1024 {
                        buf.put_u8(if x < valid_cols { 255 } else { 0 });
                    }
                }
            } else {
                for _y in 0..1024 {
                    for x in 0..1024 {
                        if x < valid_cols {
                            buf.put_u8(200);
                            buf.put_u8(255);
                        } else {
                            buf.put_u8(0);
                            buf.put_u8(0);
                        }
                    }
                }
            }
        })
        .expect("write u8+alpha geotiff with overviews");

        let idx = parse_cog(&file).expect("parse cog");
        assert_eq!(idx.ifds.len(), 3);
        assert_eq!((idx.ifds[0].width, idx.ifds[0].height), (1024, 1024));
        assert_eq!((idx.ifds[1].width, idx.ifds[1].height), (512, 512));
        assert_eq!((idx.ifds[2].width, idx.ifds[2].height), (256, 256));

        // Overview 1 (512x512): col 150 averages [200, 0, 200, 0] with mask [255, 0, 255, 0]
        // -> must stay (200, 255), not (100, 128).
        let ov1 = read_ifd_band_u8(&file, &idx.ifds[1]);
        assert_eq!(
            (ov1[0][150], ov1[1][150]),
            (200, 255),
            "ov1 edge ({layout:?})"
        );
        assert_eq!(
            (ov1[0][151], ov1[1][151]),
            (0, 0),
            "ov1 nodata ({layout:?})"
        );

        // Overview 2 (256x256): col 75 averages ov1 [150, 151] -> must stay (200, 255), not (50, 64).
        let ov2 = read_ifd_band_u8(&file, &idx.ifds[2]);
        assert_eq!(
            (ov2[0][75], ov2[1][75]),
            (200, 255),
            "ov2 edge ({layout:?})"
        );
        assert_eq!((ov2[0][76], ov2[1][76]), (0, 0), "ov2 nodata ({layout:?})");
    }
}

#[test]
fn overviews_honor_declared_nodata_across_integer_and_wide_dtypes() {
    let affine = [1.0, 0.0, 0.0, 0.0, -1.0, 64.0];
    let opts = GeoTiffWriteOptions {
        compression: Compression::None,
        predictor: None,
        tile_size: Some(16),
        overviews: true,
        zstd_level: 3,
        bigtiff: BigTiffMode::Auto,
    };
    let make_spec = |sample: GeoTiffSample, nodata: Option<&'static str>| GeoTiffSpec {
        width: 64,
        height: 64,
        bands: 1,
        sample,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata,
        bbox: [0.0, 0.0, 64.0, 64.0],
        epsg: 3857,
    };
    let valid_cols = 17usize; // col 16 valid, col 17 nodata -> ov1 col 8 edge, ov2 col 4 edge

    // U8 with nodata=0
    let file_u8 = try_write_geotiff_affine_with_options(
        &make_spec(GeoTiffSample::U8, Some("0")),
        affine,
        opts,
        |buf| {
            for _y in 0..64 {
                for x in 0..64 {
                    buf.put_u8(if x < valid_cols { 200 } else { 0 });
                }
            }
        },
    )
    .expect("write u8 with nodata=0");
    let idx_u8 = parse_cog(&file_u8).expect("parse u8");
    let ov1_u8 = read_ifd_band_u8(&file_u8, &idx_u8.ifds[1]);
    let ov2_u8 = read_ifd_band_u8(&file_u8, &idx_u8.ifds[2]);
    assert_eq!((ov1_u8[0][8], ov1_u8[0][9]), (200, 0));
    assert_eq!((ov2_u8[0][4], ov2_u8[0][5]), (200, 0));

    // U64 with nodata=0 and exact 2^53+1 valid value
    let exact_u64 = 9_007_199_254_740_993u64;
    let file_u64 = try_write_geotiff_affine_with_options(
        &make_spec(GeoTiffSample::U64, Some("0")),
        affine,
        opts,
        |buf| {
            for _y in 0..64 {
                for x in 0..64 {
                    buf.put_u64_le(if x < valid_cols { exact_u64 } else { 0 });
                }
            }
        },
    )
    .expect("write u64 with nodata=0");
    let idx_u64 = parse_cog(&file_u64).expect("parse u64");
    let ov1_u64 = read_uncompressed_ifd_8byte_pixels(&file_u64, &idx_u64.ifds[1]);
    let ov2_u64 = read_uncompressed_ifd_8byte_pixels(&file_u64, &idx_u64.ifds[2]);
    assert_eq!(u64::from_le_bytes(ov1_u64[8]), exact_u64);
    assert_eq!(u64::from_le_bytes(ov1_u64[9]), 0);
    assert_eq!(u64::from_le_bytes(ov2_u64[4]), exact_u64);
    assert_eq!(u64::from_le_bytes(ov2_u64[5]), 0);

    // I64 with nodata=i64::MIN and exact -(2^53+1) valid value
    let exact_i64 = -9_007_199_254_740_993i64;
    let file_i64 = try_write_geotiff_affine_with_options(
        &make_spec(GeoTiffSample::I64, Some("-9223372036854775808")),
        affine,
        opts,
        |buf| {
            for _y in 0..64 {
                for x in 0..64 {
                    buf.put_i64_le(if x < valid_cols { exact_i64 } else { i64::MIN });
                }
            }
        },
    )
    .expect("write i64 with nodata=i64::MIN");
    let idx_i64 = parse_cog(&file_i64).expect("parse i64");
    let ov1_i64 = read_uncompressed_ifd_8byte_pixels(&file_i64, &idx_i64.ifds[1]);
    let ov2_i64 = read_uncompressed_ifd_8byte_pixels(&file_i64, &idx_i64.ifds[2]);
    assert_eq!(i64::from_le_bytes(ov1_i64[8]), exact_i64);
    assert_eq!(i64::from_le_bytes(ov1_i64[9]), i64::MIN);
    assert_eq!(i64::from_le_bytes(ov2_i64[4]), exact_i64);
    assert_eq!(i64::from_le_bytes(ov2_i64[5]), i64::MIN);

    // F64 with finite nodata=-9999.5 and large finite value 1e308
    let file_f64 = try_write_geotiff_affine_with_options(
        &make_spec(GeoTiffSample::F64, Some("-9999.5")),
        affine,
        opts,
        |buf| {
            for _y in 0..64 {
                for x in 0..64 {
                    buf.put_f64_le(if x < valid_cols { 1e308_f64 } else { -9999.5 });
                }
            }
        },
    )
    .expect("write f64 with finite nodata");
    let idx_f64 = parse_cog(&file_f64).expect("parse f64");
    let ov1_f64 = read_uncompressed_ifd_8byte_pixels(&file_f64, &idx_f64.ifds[1]);
    let ov2_f64 = read_uncompressed_ifd_8byte_pixels(&file_f64, &idx_f64.ifds[2]);
    assert_eq!(f64::from_le_bytes(ov1_f64[8]), 1e308_f64);
    assert_eq!(f64::from_le_bytes(ov1_f64[9]), -9999.5);
    assert_eq!(f64::from_le_bytes(ov2_f64[4]), 1e308_f64);
    assert_eq!(f64::from_le_bytes(ov2_f64[5]), -9999.5);
}

#[test]
fn overviews_retype_f32_without_mask_excludes_nan_fill() {
    let mut raw_f32 = Vec::with_capacity(64 * 64 * 4);
    for _y in 0..64 {
        for x in 0..64 {
            let v = if x < 17 { 200.0f32 } else { f32::NAN };
            raw_f32.extend_from_slice(&v.to_le_bytes());
        }
    }
    let f32_tif = encode_geotiff_f32(64, 64, &raw_f32, [0.0, 0.0, 64.0, 64.0], 3857, false);
    let opts = GeoTiffWriteOptions {
        compression: Compression::None,
        predictor: None,
        tile_size: Some(16),
        overviews: true,
        zstd_level: 3,
        bigtiff: BigTiffMode::Auto,
    };
    let u8_tif = retype_f32_geotiff_with_options(
        &f32_tif,
        cogzilla_raster::SampleType::Uint8,
        false,
        Some(0.0),
        |v| v,
        opts,
    )
    .expect("retype f32 to u8 with overviews");
    let idx = parse_cog(&u8_tif).expect("parse retyped u8");
    assert_eq!(idx.ifds.len(), 3);
    let ov1 = read_ifd_band_u8(&u8_tif, &idx.ifds[1]);
    let ov2 = read_ifd_band_u8(&u8_tif, &idx.ifds[2]);
    assert_eq!((ov1[0][8], ov1[0][9]), (200, 0));
    assert_eq!((ov2[0][4], ov2[0][5]), (200, 0));
}

#[test]
fn internal_mask_ifd_for_signed_float_and_wide_uint_1158() {
    use cogzilla_raster::SampleType as T;
    let bbox = [0.0, 0.0, 2.0, 2.0];
    let vals_2x2 = [f64::NAN, 0.0, 25.0, 99.0];

    // 1. All signed, wide unsigned, and float types emit a 1-bit internal transparency mask IFD
    //    (`NewSubfileType = 4`, `Photometric = 4`) instead of an `ExtraSamples` alpha band.
    for kind in [
        T::Int8,
        T::Int16,
        T::Int32,
        T::Int64,
        T::Uint32,
        T::Uint64,
        T::Float32,
        T::Float64,
    ] {
        let tif = write_geotiff_typed_f64(
            &vals_2x2,
            1,
            kind,
            GeoTiffGridSpec::uncompressed(2, 2, bbox, 4326, true),
        );
        let (_, ifd_tags) = walk_ifd_tags_ascending(&tif);
        assert_eq!(ifd_tags.len(), 2, "{kind:?}: expected data IFD + mask IFD");
        let idx = parse_cog(&tif).expect("parse cog");
        let ifd = idx.full_res();
        assert_eq!(ifd.sample_type, kind);
        assert_eq!(ifd.samples_per_pixel, 1, "{kind:?}: no extra alpha band");
        assert!(
            ifd.extra_samples.is_empty(),
            "{kind:?}: no ExtraSamples tag"
        );
        let mask_ifd = ifd
            .mask_ifd
            .as_ref()
            .unwrap_or_else(|| panic!("{kind:?}: missing internal mask IFD"));
        assert_eq!(mask_ifd.bits_per_sample, 1);
        assert_eq!((mask_ifd.width, mask_ifd.height), (2, 2));
        let moff = mask_ifd.tile_offsets[0] as usize;
        let mlen = mask_ifd.tile_byte_counts[0] as usize;
        let decoded_mask =
            cogzilla_codec::decode_mask_tile_rows(&tif[moff..moff + mlen], &mask_ifd.layout, 2)
                .expect("decode 1-bit mask");
        assert_eq!(
            decoded_mask,
            vec![0, 255, 255, 255],
            "{kind:?}: invalid pixel adjacent to valid zero"
        );
        // Verify raw data samples preserve valid zero at pixel 1, 25 at pixel 2, 99 at pixel 3.
        let (_, planes) = decode_full_res_pixels_f64(&tif);
        assert_eq!(planes.len(), 1);
        assert_eq!(planes[0][1], 0.0, "{kind:?}: valid zero preserved");
        assert_eq!(planes[0][2], 25.0, "{kind:?}: pixel 2");
        assert_eq!(planes[0][3], 99.0, "{kind:?}: pixel 3");
    }

    // 2. Positive controls: Uint8 and Uint16 keep ExtraSamples = 2 alpha band, no mask IFD.
    for kind in [T::Uint8, T::Uint16] {
        let tif = write_geotiff_typed_f64(
            &vals_2x2,
            1,
            kind,
            GeoTiffGridSpec::uncompressed(2, 2, bbox, 4326, true),
        );
        let idx = parse_cog(&tif).expect("parse u8/u16 cog");
        let ifd = idx.full_res();
        assert_eq!(ifd.samples_per_pixel, 2, "{kind:?}: data + alpha");
        assert_eq!(ifd.extra_samples, vec![2], "{kind:?}: ExtraSamples = 2");
        assert!(ifd.mask_ifd.is_none(), "{kind:?}: no internal mask IFD");
    }

    // 3. Tiled + DEFLATE + overviews=true on 32x32 Int16 with valid cols 0..17 and invalid 17..32:
    //    emits full-res mask (NewSubfileType=4) AND overview mask (NewSubfileType=5),
    //    and overview data excludes masked pixels from the 2x2 average.
    let mut raw_f32 = Vec::with_capacity(32 * 32 * 4);
    for _y in 0..32 {
        for x in 0..32 {
            let v = if x < 17 { 200.0f32 } else { f32::NAN };
            raw_f32.extend_from_slice(&v.to_le_bytes());
        }
    }
    let opts = GeoTiffWriteOptions {
        compression: Compression::Deflate,
        predictor: None,
        tile_size: Some(16),
        overviews: true,
        zstd_level: 3,
        bigtiff: BigTiffMode::Auto,
    };
    let cog_i16 = write_geotiff_typed_f32_chw_with_options(
        &raw_f32,
        T::Int16,
        None,
        None,
        |v| v,
        GeoTiffGridSpec {
            width: 32,
            height: 32,
            bbox: [0.0, 0.0, 32.0, 32.0],
            epsg: 3857,
            return_mask: true,
            options: opts,
        },
    );
    let (_, ifd_tags) = walk_ifd_tags_ascending(&cog_i16);
    assert_eq!(ifd_tags.len(), 4, "expected 2 data IFDs + 2 mask IFDs");
    let idx = parse_cog(&cog_i16).expect("parse tiled i16 with overviews and masks");
    assert_eq!(idx.ifds.len(), 2, "full-res 32x32 + overview 16x16");
    for (level, expected_dim) in [(0usize, 32u32), (1, 16)] {
        let ifd = &idx.ifds[level];
        assert_eq!((ifd.width, ifd.height), (expected_dim, expected_dim));
        assert_eq!(ifd.samples_per_pixel, 1);
        assert!(ifd.extra_samples.is_empty());
        let mask_ifd = ifd.mask_ifd.as_ref().expect("level mask IFD");
        assert_eq!(
            (mask_ifd.width, mask_ifd.height),
            (expected_dim, expected_dim)
        );
        assert_eq!(mask_ifd.bits_per_sample, 1);
    }
    // Check overview (16x16, 1 tile): col 8 straddles valid col 16 and masked col 17 -> data=200, mask=255;
    // col 9 straddles masked cols 18..19 -> mask=0.
    let ov_ifd = &idx.ifds[1];
    let (off, cnt) = ov_ifd.tile_byte_range(0, 0, 0).unwrap();
    let ov_decoded = cogzilla_codec::decode_tile_rows_exact_unmasked(
        &cog_i16[off as usize..off as usize + cnt as usize],
        &ov_ifd.layout,
        None,
        16,
    )
    .unwrap();
    assert_eq!(ov_decoded.bands[0].data.get_f64(8), 200.0);
    let ov_mask_ifd = ov_ifd.mask_ifd.as_ref().unwrap();
    let moff = ov_mask_ifd.tile_offsets[0] as usize;
    let mcnt = ov_mask_ifd.tile_byte_counts[0] as usize;
    let ov_mask =
        cogzilla_codec::decode_mask_tile_rows(&cog_i16[moff..moff + mcnt], &ov_mask_ifd.layout, 16)
            .unwrap();
    assert_eq!(ov_mask[8], 255, "straddling overview pixel must be valid");
    assert_eq!(ov_mask[9], 0, "fully masked overview pixel must be invalid");
}

#[test]
fn try_write_geotiff_validates_payload_size_and_rejects_size_mismatch() {
    let spec = GeoTiffSpec {
        width: 4,
        height: 3,
        bands: 2,
        sample: GeoTiffSample::U16,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[0],
        bbox: [0.0, 0.0, 4.0, 3.0],
        epsg: 4326,
        nodata: None,
    };
    let expected = spec.pixel_bytes(); // 4 * 3 * 2 * 2 = 48
    assert_eq!(expected, 48);

    // Short, empty, and oversized writes all return CodecError::SizeMismatch.
    for bad_len in [0usize, expected - 1, expected + 4] {
        let err1 = try_write_geotiff(&spec, |buf| {
            buf.put_slice(&vec![0u8; bad_len]);
        })
        .unwrap_err();
        assert!(
            matches!(
                err1,
                cogzilla_codec::CodecError::SizeMismatch {
                    expected: e,
                    got: g
                } if e == expected && g == bad_len
            ),
            "try_write_geotiff bad_len={bad_len}: got {err1:?}"
        );

        let err2 = try_write_geotiff_with_options(
            &spec,
            GeoTiffWriteOptions {
                compression: Compression::Deflate,
                tile_size: Some(16),
                ..Default::default()
            },
            |buf| buf.put_slice(&vec![0u8; bad_len]),
        )
        .unwrap_err();
        assert!(
            matches!(
                err2,
                cogzilla_codec::CodecError::SizeMismatch {
                    expected: e,
                    got: g
                } if e == expected && g == bad_len
            ),
            "try_write_geotiff_with_options bad_len={bad_len}: got {err2:?}"
        );

        let err3 = try_write_geotiff_affine_with_options(
            &spec,
            [1.0, 0.0, 0.0, 0.0, -1.0, 3.0],
            GeoTiffWriteOptions::default(),
            |buf| buf.put_slice(&vec![0u8; bad_len]),
        )
        .unwrap_err();
        assert!(
            matches!(
                err3,
                cogzilla_codec::CodecError::SizeMismatch {
                    expected: e,
                    got: g
                } if e == expected && g == bad_len
            ),
            "try_write_geotiff_affine_with_options bad_len={bad_len}: got {err3:?}"
        );
    }

    // Exact length succeeds and parses cleanly.
    let ok = try_write_geotiff(&spec, |buf| buf.put_slice(&vec![0u8; expected])).unwrap();
    let idx = parse_cog(&ok).unwrap();
    assert_eq!((idx.full_res().width, idx.full_res().height), (4, 3));
}

#[test]
fn try_write_geotiff_multiband_tiled_roundtrip_across_dtypes_with_nodata_and_affine() {
    use cogzilla_raster::{BandIndex, SampleValue};

    // 20x18 3-band tiled GeoTIFF (tile_size=16 -> 2x2 tiles with edge padding)
    // across Uint8, Int16, Uint16, Float32, Float64 with nodata and rotated affine.
    let width = 20u32;
    let height = 18u32;
    let bands = 3u16;
    let rotated_affine = [0.5_f64, 0.125, 100.0, 0.25, -0.5, 200.0];
    let north_up_affine = [2.0_f64, 0.0, -120.0, 0.0, -2.0, 45.0];

    let cases: &[(GeoTiffSample, SampleType, &str, [f64; 6], SampleValue)] = &[
        (
            GeoTiffSample::U8,
            SampleType::Uint8,
            "255",
            north_up_affine,
            SampleValue::U8(255),
        ),
        (
            GeoTiffSample::I16,
            SampleType::Int16,
            "-9999",
            rotated_affine,
            SampleValue::I16(-9999),
        ),
        (
            GeoTiffSample::U16,
            SampleType::Uint16,
            "65535",
            north_up_affine,
            SampleValue::U16(65535),
        ),
        (
            GeoTiffSample::F32,
            SampleType::Float32,
            "-9999.5",
            rotated_affine,
            SampleValue::F32(-9999.5),
        ),
        (
            GeoTiffSample::F64,
            SampleType::Float64,
            "-12345.25",
            rotated_affine,
            SampleValue::F64(-12345.25),
        ),
    ];

    for &(gt_sample, dtype, nodata_str, affine, expected_nodata) in cases {
        let spec = GeoTiffSpec {
            width,
            height,
            bands,
            sample: gt_sample,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: if gt_sample == GeoTiffSample::U8 {
                GeoTiffPhotometric::Rgb
            } else {
                GeoTiffPhotometric::MinIsBlack
            },
            extra_samples: if gt_sample == GeoTiffSample::U8 {
                &[]
            } else {
                &[0, 0]
            },
            bbox: [0.0, 0.0, 1.0, 1.0], // ignored by try_write_geotiff_affine_with_options
            epsg: 32610,
            nodata: Some(nodata_str),
        };
        let opts = GeoTiffWriteOptions {
            compression: Compression::Deflate,
            tile_size: Some(16),
            ..Default::default()
        };

        let tiff = try_write_geotiff_affine_with_options(&spec, affine, opts, |buf| {
            for y in 0..height {
                for x in 0..width {
                    let is_nd = (x + y) % 11 == 0;
                    for b in 0..bands {
                        let idx = (y * width + x) as i32 + i32::from(b) * 10;
                        match dtype {
                            SampleType::Uint8 => {
                                buf.put_u8(if is_nd { 255 } else { (idx % 250) as u8 });
                            }
                            SampleType::Int16 => {
                                buf.put_i16_le(if is_nd { -9999 } else { (idx as i16) - 500 });
                            }
                            SampleType::Uint16 => {
                                buf.put_u16_le(if is_nd { 65535 } else { (idx as u16) * 7 });
                            }
                            SampleType::Float32 => {
                                buf.put_f32_le(if is_nd { -9999.5 } else { (idx as f32) * 0.25 });
                            }
                            SampleType::Float64 => {
                                buf.put_f64_le(if is_nd {
                                    -12345.25
                                } else {
                                    (idx as f64) * 0.125
                                });
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            }
        })
        .unwrap();

        let cog = parse_cog(&tiff).unwrap();
        assert_eq!(cog.epsg(), Some(32610), "dtype={dtype:?}");
        assert_eq!(
            cog.typed_nodata(dtype),
            Some(expected_nodata),
            "dtype={dtype:?}"
        );
        let ifd = cog.full_res();
        assert_eq!(
            (ifd.width, ifd.height, ifd.samples_per_pixel),
            (width, height, bands)
        );
        assert_eq!((ifd.tiles_across, ifd.tiles_down), (2, 2));
        let aff = ifd.pixel_to_crs;
        assert!(
            (aff.a - affine[0]).abs() < 1e-12,
            "a mismatch for {dtype:?}"
        );
        assert!(
            (aff.b - affine[1]).abs() < 1e-12,
            "b mismatch for {dtype:?}"
        );
        assert!(
            (aff.c - affine[2]).abs() < 1e-12,
            "c mismatch for {dtype:?}"
        );
        assert!(
            (aff.d - affine[3]).abs() < 1e-12,
            "d mismatch for {dtype:?}"
        );
        assert!(
            (aff.e - affine[4]).abs() < 1e-12,
            "e mismatch for {dtype:?}"
        );
        assert!(
            (aff.f - affine[5]).abs() < 1e-12,
            "f mismatch for {dtype:?}"
        );

        // Verify tile (0, 0) and edge tile (1, 1) across all 3 bands via CogIndex::block.
        for (tx, ty) in [(0u32, 0u32), (1, 1)] {
            let valid_w = (width - tx * 16).min(16);
            let valid_h = (height - ty * 16).min(16);
            for b in 0..bands {
                let blk = cog
                    .block(0, (tx, ty), BandIndex::new(b + 1).unwrap())
                    .unwrap()
                    .expect("tile");
                let dec = blk.decode_from_slice(&tiff).unwrap();
                for ly in 0..valid_h {
                    for lx in 0..valid_w {
                        let gx = tx * 16 + lx;
                        let gy = ty * 16 + ly;
                        let is_nd = (gx + gy) % 11 == 0;
                        let idx = (gy * width + gx) as i32 + i32::from(b) * 10;
                        let s = dec.sample((ly * 16 + lx) as usize).unwrap();
                        assert_eq!(s.valid, !is_nd, "dtype={dtype:?} b={b} ({gx},{gy})");
                        let want = if is_nd {
                            expected_nodata
                        } else {
                            match dtype {
                                SampleType::Uint8 => SampleValue::U8((idx % 250) as u8),
                                SampleType::Int16 => SampleValue::I16((idx as i16) - 500),
                                SampleType::Uint16 => SampleValue::U16((idx as u16) * 7),
                                SampleType::Float32 => SampleValue::F32((idx as f32) * 0.25),
                                SampleType::Float64 => SampleValue::F64((idx as f64) * 0.125),
                                _ => unreachable!(),
                            }
                        };
                        assert_eq!(s.value, want, "dtype={dtype:?} b={b} ({gx},{gy})");
                    }
                }
            }
        }
    }
}

#[test]
fn write_geotiff_typed_f64_preserves_rotated_affine() {
    let affine = [2.0, 0.5, 100.0, -0.25, -3.0, 200.0];
    let tiff = write_geotiff_typed_f64_affine_with_options(
        &[1.0; 4],
        1,
        SampleType::Float64,
        None,
        GeoTiffGridSpec::uncompressed(2, 2, [0.0, 0.0, 2.0, 2.0], 4326, false),
        Some(affine),
    );
    let (_, ifds) = walk_ifd_tags_ascending(&tiff);
    assert!(ifds[0].1.contains(&TAG_MODEL_TRANSFORMATION));
    let aff = parse_cog(&tiff).unwrap().full_res().pixel_to_crs;
    assert_eq!([aff.a, aff.b, aff.c, aff.d, aff.e, aff.f], affine);
}

#[test]
fn write_geotiff_typed_f64_with_nodata_preserves_int32_nodata_fill() {
    use cogzilla_raster::{BandIndex, SampleValue};
    let vals = [123_456_789.0_f64, f64::NAN, -42.0, f64::NAN];
    let tiff = write_geotiff_typed_f64_with_nodata_and_options(
        &vals,
        1,
        SampleType::Int32,
        Some(-9999.0),
        GeoTiffGridSpec::uncompressed(2, 2, [0.0, 0.0, 2.0, 2.0], 4326, false),
    );
    let cog = parse_cog(&tiff).unwrap();
    assert_eq!(cog.nodata_f64, Some(-9999.0));
    let blk = cog
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .unwrap();
    let dec = blk.decode_from_slice(&tiff).unwrap();
    assert_eq!(dec.sample(0).unwrap().value, SampleValue::I32(123_456_789));
    assert_eq!(dec.sample(1).unwrap().value, SampleValue::I32(-9999));
    assert_eq!(dec.sample(2).unwrap().value, SampleValue::I32(-42));
    assert_eq!(dec.sample(3).unwrap().value, SampleValue::I32(-9999));
}

#[test]
fn write_geotiff_typed_f64_preserves_float64_nan_1670() {
    use cogzilla_raster::{BandIndex, SampleValue};
    let vals = [1.5_f64, f64::NAN, -3.25, f64::NAN];
    let tiff = write_geotiff_typed_f64_with_options(
        &vals,
        1,
        SampleType::Float64,
        GeoTiffGridSpec::uncompressed(2, 2, [0.0, 0.0, 2.0, 2.0], 4326, false),
    );
    let cog = parse_cog(&tiff).unwrap();
    let blk = cog
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .unwrap();
    let dec = blk.decode_from_slice(&tiff).unwrap();
    assert_eq!(dec.sample(0).unwrap().value, SampleValue::F64(1.5));
    assert!(matches!(dec.sample(1).unwrap().value, SampleValue::F64(v) if v.is_nan()));
    assert_eq!(dec.sample(2).unwrap().value, SampleValue::F64(-3.25));
    assert!(matches!(dec.sample(3).unwrap().value, SampleValue::F64(v) if v.is_nan()));
}

#[test]
fn retype_and_chw_geotiff_return_mask_false_preserves_nodata_and_tag_1670() {
    use cogzilla_raster::{BandIndex, SampleValue};
    let raw_f32: Vec<u8> = [0.0f32, f32::NAN, 7.0f32]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let grid = GeoTiffGridSpec::uncompressed(3, 1, [0.0, 0.0, 3.0, 1.0], 4326, false);
    let chw_tif = write_geotiff_typed_f32_chw_with_options(
        &raw_f32,
        SampleType::Int16,
        None,
        Some(-9999.0),
        |v| v,
        grid,
    );
    let cog = parse_cog(&chw_tif).unwrap();
    assert_eq!(cog.nodata_f64, Some(-9999.0));
    let blk = cog
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .unwrap();
    let dec = blk.decode_from_slice(&chw_tif).unwrap();
    assert_eq!(dec.sample(0).unwrap().value, SampleValue::I16(0));
    assert_eq!(dec.sample(1).unwrap().value, SampleValue::I16(-9999));
    assert_eq!(dec.sample(2).unwrap().value, SampleValue::I16(7));

    let f32_tif = encode_geotiff_f32_with_options(
        3,
        1,
        &raw_f32,
        [0.0, 0.0, 3.0, 1.0],
        4326,
        false,
        GeoTiffWriteOptions::default(),
    );
    let retyped = retype_f32_geotiff_with_options(
        &f32_tif,
        SampleType::Int16,
        false,
        Some(-9999.0),
        |v| v,
        GeoTiffWriteOptions::default(),
    )
    .unwrap();
    let cog2 = parse_cog(&retyped).unwrap();
    assert_eq!(cog2.nodata_f64, Some(-9999.0));
    let blk2 = cog2
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .unwrap();
    let dec2 = blk2.decode_from_slice(&retyped).unwrap();
    assert_eq!(dec2.sample(0).unwrap().value, SampleValue::I16(0));
    assert_eq!(dec2.sample(1).unwrap().value, SampleValue::I16(-9999));
    assert_eq!(dec2.sample(2).unwrap().value, SampleValue::I16(7));

    // Retyping a rotated/south-up affine GeoTIFF preserves all 6 affine terms.
    let rot = [2.0, 0.5, 100.0, -0.25, 3.0, 200.0];
    let rot_src = try_write_geotiff_typed_f32_chw_affine_with_options(
        &raw_f32,
        SampleType::Float32,
        None,
        None,
        |v| v,
        grid,
        rot,
    )
    .unwrap();
    let rot_out = retype_f32_geotiff_with_options(
        &rot_src,
        SampleType::Int16,
        false,
        Some(-9999.0),
        |v| v,
        GeoTiffWriteOptions::default(),
    )
    .unwrap();
    let aff = parse_cog(&rot_out).unwrap().full_res().pixel_to_crs;
    assert_eq!([aff.a, aff.b, aff.c, aff.d, aff.e, aff.f], rot);
}

/// Bytes below which `BigTiffMode::Auto` keeps Classic TIFF.
const CLASSIC_LIMIT_2836: u128 = (u32::MAX as u128) - 65_536;

fn sizing_spec_2836<'a>(
    (width, height): (u32, u32),
    bands: u16,
    sample: GeoTiffSample,
    layout: GeoTiffLayout,
    nodata: Option<&'a str>,
) -> GeoTiffSpec<'a> {
    GeoTiffSpec {
        width,
        height,
        bands,
        sample,
        sample_format_tag: true,
        layout,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata,
        bbox: [0.0, 0.0, 1.0, 1.0],
        epsg: 3857,
    }
}

fn sizing_options_2836(tile_size: Option<u32>, overviews: bool) -> GeoTiffWriteOptions {
    GeoTiffWriteOptions {
        tile_size,
        overviews,
        ..GeoTiffWriteOptions::default()
    }
}

/// Independent `u128` restatement of the Classic worst-case file size. The first
/// `masked_levels` pyramid levels carry an internal 1-bit mask IFD.
fn oracle_classic_bytes_2836(
    spec: &GeoTiffSpec<'_>,
    options: GeoTiffWriteOptions,
    masked_levels: usize,
) -> u128 {
    let bands = spec.bands as u128;
    let sample_bytes = (spec.sample.bits() / 8) as u128;
    let planes = match spec.layout {
        GeoTiffLayout::Planar => bands,
        GeoTiffLayout::Chunky => 1,
    };

    let mut levels = vec![(spec.width as u128, spec.height as u128)];
    if let (Some(ts), true) = (options.tile_size, options.overviews) {
        loop {
            let (w, h) = levels[levels.len() - 1];
            if w <= ts as u128 && h <= ts as u128 {
                break;
            }
            levels.push((w.div_ceil(2), h.div_ceil(2)));
        }
    }

    let mut data = 0u128;
    let mut mask = 0u128;
    let mut chunks = 0u128;
    let mut ifds = 0u128;
    for (i, &(w, h)) in levels.iter().enumerate() {
        let (tiles, stored_w, stored_h) = match options.tile_size {
            Some(ts) => {
                let ts = ts as u128;
                (w.div_ceil(ts) * h.div_ceil(ts), ts, ts)
            }
            None => (1, w, h),
        };
        data += tiles * stored_w * stored_h * bands * sample_bytes;
        chunks += tiles * planes;
        ifds += 512 + 8 * bands + spec.nodata.map_or(0, str::len) as u128;
        if i < masked_levels {
            mask += tiles * stored_w.div_ceil(8) * stored_h;
            chunks += tiles;
            ifds += 256;
        }
    }
    let payload = data + mask;
    let frame = if options.compression == Compression::None {
        0
    } else {
        64
    };
    8 + ifds + chunks * (8 + frame) + payload + payload / 100
}

/// Check the writer's estimate against the oracle and return the Auto-mode decision.
fn auto_bigtiff_2836(spec: &GeoTiffSpec<'_>, options: GeoTiffWriteOptions, has_mask: bool) -> bool {
    let masked_levels = if has_mask { usize::MAX } else { 0 };
    let oracle = oracle_classic_bytes_2836(spec, options, masked_levels);
    assert_eq!(planned_classic_bytes(spec, options, has_mask), oracle);
    let plan = TiffValidityPlan::declared(spec);
    let decision = should_use_bigtiff(&plan, options, has_mask);
    assert_eq!(decision, oracle >= CLASSIC_LIMIT_2836);
    assert!(should_use_bigtiff(
        &plan,
        GeoTiffWriteOptions {
            bigtiff: BigTiffMode::Force,
            ..options
        },
        has_mask
    ));
    decision
}

#[test]
fn auto_bigtiff_counts_overview_pyramid_payload_2836() {
    // 65536 x 53248 u8 is exactly 3.25 GiB; its overview pyramid adds another third.
    let spec = sizing_spec_2836(
        (65_536, 53_248),
        1,
        GeoTiffSample::U8,
        GeoTiffLayout::Chunky,
        None,
    );
    assert_eq!(spec.pixel_bytes_u64(), 13 << 28);
    assert!(!auto_bigtiff_2836(
        &spec,
        sizing_options_2836(Some(512), false),
        false
    ));
    assert!(auto_bigtiff_2836(
        &spec,
        sizing_options_2836(Some(512), true),
        false
    ));
}

#[test]
fn auto_bigtiff_counts_internal_mask_payload_2836() {
    // Strip and tiled 3.75 GiB images fit Classic until the full-resolution mask is added.
    let spec = sizing_spec_2836(
        (65_536, 61_440),
        1,
        GeoTiffSample::U8,
        GeoTiffLayout::Chunky,
        None,
    );
    for tile_size in [None, Some(512)] {
        let options = sizing_options_2836(tile_size, false);
        assert!(!auto_bigtiff_2836(&spec, options, false));
        assert!(auto_bigtiff_2836(&spec, options, true));
    }

    // With overviews, the full-resolution mask alone still fits; the overview masks do not.
    let spec = sizing_spec_2836(
        (65_536, 44_032),
        1,
        GeoTiffSample::U8,
        GeoTiffLayout::Chunky,
        None,
    );
    let options = sizing_options_2836(Some(512), true);
    assert!(!auto_bigtiff_2836(&spec, options, false));
    assert!(oracle_classic_bytes_2836(&spec, options, 1) < CLASSIC_LIMIT_2836);
    assert!(auto_bigtiff_2836(&spec, options, true));
}

#[test]
fn auto_bigtiff_keeps_ordinary_rasters_classic_2836() {
    for dims in [(1, 1), (256, 256), (1000, 37), (4096, 4096)] {
        for layout in [GeoTiffLayout::Chunky, GeoTiffLayout::Planar] {
            for compression in [Compression::None, Compression::Deflate] {
                for tile_size in [None, Some(16), Some(256)] {
                    let spec = sizing_spec_2836(dims, 4, GeoTiffSample::F32, layout, Some("-9999"));
                    let options = GeoTiffWriteOptions {
                        compression,
                        ..sizing_options_2836(tile_size, true)
                    };
                    assert!(!auto_bigtiff_2836(&spec, options, true));
                }
            }
        }
    }
}

#[test]
fn auto_bigtiff_saturates_for_extreme_dimensions_2836() {
    for layout in [GeoTiffLayout::Chunky, GeoTiffLayout::Planar] {
        for tile_size in [None, Some(16), Some(u32::MAX - 15)] {
            let spec = sizing_spec_2836(
                (u32::MAX, u32::MAX),
                u16::MAX,
                GeoTiffSample::F64,
                layout,
                None,
            );
            let options = GeoTiffWriteOptions {
                compression: Compression::Deflate,
                ..sizing_options_2836(tile_size, true)
            };
            assert!(auto_bigtiff_2836(&spec, options, true));
        }
    }
    // Far more levels than any pyramid has still cannot wrap the estimate.
    let spec = sizing_spec_2836(
        (u32::MAX, u32::MAX),
        u16::MAX,
        GeoTiffSample::F64,
        GeoTiffLayout::Planar,
        None,
    );
    let huge = worst_case_classic_bytes(
        &spec,
        sizing_options_2836(Some(16), true),
        Some(16),
        std::iter::repeat_n((u32::MAX, u32::MAX, true), 1 << 20),
    );
    assert!(huge > u128::from(u64::MAX));
    assert!(bigtiff_for_size(BigTiffMode::Auto, huge));
}

#[test]
fn classic_size_estimate_bounds_real_writer_output_2836() {
    let nodata = "-9999";
    for (dims, bands, sample) in [
        ((100, 37), 3, GeoTiffSample::U16),
        ((16, 16), 1, GeoTiffSample::U8),
        ((17, 129), 2, GeoTiffSample::F64),
    ] {
        for layout in [GeoTiffLayout::Chunky, GeoTiffLayout::Planar] {
            for compression in [Compression::None, Compression::Deflate] {
                for (tile_size, overviews) in [(None, false), (Some(16), false), (Some(16), true)] {
                    for has_mask in [false, true] {
                        let spec = sizing_spec_2836(dims, bands, sample, layout, Some(nodata));
                        let options = GeoTiffWriteOptions {
                            compression,
                            ..sizing_options_2836(tile_size, overviews)
                        };
                        // Pseudo-random bytes, so deflate cannot shrink the payload.
                        let mut state = 0x2836_u32;
                        let mut noise = || {
                            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                            (state >> 24) as u8
                        };
                        let pixels: Vec<u8> = (0..spec.pixel_bytes()).map(|_| noise()).collect();
                        let mask: Vec<u8> = (0..dims.0 * dims.1).map(|_| noise() & 1).collect();
                        let (pixel_size, corner) = spec.pixel_size_and_corner();
                        let file = try_write_geotiff_placed_with_options_and_mask(
                            &TiffValidityPlan::declared(&spec),
                            GeoTiffPlacement::ScaleTiepoint { pixel_size, corner },
                            options,
                            OverviewValidity::default(),
                            has_mask.then_some(mask),
                            |buf| buf.put_slice(&pixels),
                        )
                        .expect("write geotiff");

                        let case = format!(
                            "{dims:?} {bands}x{sample:?} {layout:?} {compression:?} tile={tile_size:?} overviews={overviews} mask={has_mask}"
                        );
                        let (is_big, ifds) = walk_ifd_tags_ascending(&file);
                        assert!(!is_big, "{case}");
                        let levels = match tile_size {
                            Some(ts) => pyramid_dims(dims.0, dims.1, ts, overviews).len(),
                            None => 1,
                        };
                        assert_eq!(ifds.len(), levels * (1 + usize::from(has_mask)), "{case}");
                        if overviews && dims == (100, 37) {
                            assert_eq!(levels, 4, "{case}"); // 100x37, 50x19, 25x10, 13x5
                        }

                        let estimate = planned_classic_bytes(&spec, options, has_mask);
                        let masked_levels = if has_mask { usize::MAX } else { 0 };
                        assert_eq!(
                            estimate,
                            oracle_classic_bytes_2836(&spec, options, masked_levels),
                            "{case}"
                        );
                        assert!(
                            estimate >= file.len() as u128,
                            "{case}: estimate {estimate} < written {}",
                            file.len()
                        );
                    }
                }
            }
        }
    }
}

fn overview_grid(width: u32, height: u32, mask: bool) -> GeoTiffGridSpec {
    GeoTiffGridSpec {
        options: GeoTiffWriteOptions {
            tile_size: Some(16),
            overviews: true,
            ..Default::default()
        },
        ..GeoTiffGridSpec::uncompressed(
            width,
            height,
            [0., 0., width.into(), height.into()],
            4326,
            mask,
        )
    }
}

#[test]
fn integer_overview_collision_never_creates_nodata_3028() {
    use SampleType::*;
    for kind in [Uint8, Int8, Uint16, Int16, Uint32, Int32] {
        let mut data = [8.0; 17];
        data[0] = 6.0;
        let file = write_geotiff_typed_f64_with_nodata_and_options(
            &data,
            1,
            kind,
            Some(7.0),
            overview_grid(17, 1, false),
        );
        let (_, ifds) = walk_ifd_tags_ascending(&file);
        assert_eq!(ifds.len(), 2);
        for (_, tags) in ifds {
            assert!(tags.contains(&TAG_GDAL_NODATA), "{kind:?}");
        }
        let index = parse_cog(&file).unwrap();
        assert_eq!(index.nodata_f64, Some(7.0));
        assert_eq!(decode_ifd_pixels_f64(&file, index.full_res())[0], data);
        assert_eq!(
            decode_ifd_pixels_f64(&file, &index.ifds[1])[0],
            [8.0; 9],
            "{kind:?}"
        );

        // With independent validity, a mean of 7 is ordinary data.
        let masked = write_geotiff_typed_f64_with_nodata_and_options(
            &data,
            1,
            kind,
            Some(7.0),
            overview_grid(17, 1, true),
        );
        let index = parse_cog(&masked).unwrap();
        assert_eq!(index.nodata_f64, None);
        assert_eq!(decode_ifd_pixels_f64(&masked, &index.ifds[1])[0][0], 7.0);
    }
}

#[test]
fn sentinel_neighbours_and_empty_footprints_3028() {
    use SampleType::*;
    for kind in [Uint8, Int8, Uint16, Int16, Uint32, Int32] {
        let (lo, hi) = kind.storable_range().unwrap();
        for (sentinel, expected) in [(lo, lo + 1.0), (hi, hi - 1.0)] {
            let encoding = OutputEncoding::typed(1, kind, false, Some(sentinel));
            let plan = encoding.plan(2, 2, GeoTiffLayout::Planar, [0.; 4], 4326);
            assert_eq!(
                plan.integer_output(Some(sentinel as i128)),
                expected as i128
            );
            assert_eq!(plan.integer_output(None), sentinel as i128);
            let masked = TiffValidityPlan::declared(&GeoTiffSpec {
                nodata: None,
                ..plan.spec
            });
            assert_eq!(
                masked.integer_output(Some(sentinel as i128)),
                sentinel as i128
            );
        }
    }
    let data = [6., 8., 7., 7.].repeat(16);
    for bigtiff in [BigTiffMode::Auto, BigTiffMode::Force] {
        let mut grid = overview_grid(64, 1, false);
        grid.options.bigtiff = bigtiff;
        let file = write_geotiff_typed_f64_with_nodata_and_options(&data, 1, Uint8, Some(7.), grid);
        let (_, ifds) = walk_ifd_tags_ascending(&file);
        assert_eq!(ifds.len(), 3);
        for (_, tags) in ifds {
            assert!(tags.contains(&TAG_GDAL_NODATA));
        }
        let index = parse_cog(&file).unwrap();
        assert_eq!(
            decode_ifd_pixels_f64(&file, &index.ifds[1])[0],
            [8., 7.].repeat(16)
        );
        assert_eq!(decode_ifd_pixels_f64(&file, &index.ifds[2])[0], [8.; 16]);
    }
}

#[test]
fn only_gray_and_rgb_unsigned_layouts_use_mask_alpha_2990() {
    for kind in [SampleType::Uint8, SampleType::Uint16] {
        for bands in [1, 2, 3, 4, 5] {
            let data = [10.0, f64::NAN].repeat(bands);
            let file = write_geotiff_typed_f64(
                &data,
                bands,
                kind,
                GeoTiffGridSpec::uncompressed(2, 1, [0., 0., 2., 1.], 4326, true),
            );
            let (ifd, values) = decode_full_res_pixels_f64(&file);
            if matches!(bands, 1 | 3) {
                assert_eq!(ifd.photometric, if bands == 3 { 2 } else { 1 });
                assert_eq!(ifd.samples_per_pixel as usize, bands + 1);
                assert_eq!(ifd.extra_samples, [2]);
                assert!(ifd.mask_ifd.is_none());
                assert_eq!(values[bands], [kind.storable_range().unwrap().1, 0.]);
            } else {
                assert_eq!(ifd.samples_per_pixel as usize, bands);
                assert_eq!(ifd.extra_samples, vec![0; bands - 1]);
                assert_eq!(
                    decode_mask_ifd_pixels(&file, ifd.mask_ifd.as_ref().unwrap()).unwrap(),
                    [255, 0]
                );
            }
        }
    }
}

#[test]
fn masked_multiband_overviews_ignore_band_holes_across_levels_2960() {
    // Repeat the exact 2x2 footprint across 64 columns to force two overview levels.
    let grid = overview_grid(64, 2, true);
    let mut values = [f64::NAN; 256];
    values[128..].fill(1.);
    for x in (0..64).step_by(4) {
        values[x] = 100.;
    }
    let raw: Vec<_> = values
        .iter()
        .flat_map(|&v| (v as f32).to_le_bytes())
        .collect();
    let staged = encode_geotiff_f32(64, 2, &raw, grid.bbox, grid.epsg, true);
    for fill in [None, Some(-1234.)] {
        for file in [
            write_geotiff_typed_f64_with_nodata_and_options(
                &values,
                2,
                SampleType::Int16,
                fill,
                grid,
            ),
            write_geotiff_typed_f32_chw_with_options(
                &raw,
                SampleType::Int16,
                None,
                fill,
                |v| v,
                grid,
            ),
            retype_f32_geotiff_with_options(
                &staged,
                SampleType::Int16,
                true,
                fill,
                |v| v,
                grid.options,
            )
            .unwrap(),
        ] {
            let index = parse_cog(&file).unwrap();
            assert_eq!(index.ifds.len(), 3);
            assert_eq!(
                decode_ifd_pixels_f64(&file, index.full_res())[0][1],
                fill.unwrap_or(0.)
            );
            for (level, ifd) in index.ifds.iter().enumerate().skip(1) {
                let vals = decode_ifd_pixels_f64(&file, ifd);
                let mask = decode_mask_ifd_pixels(&file, ifd.mask_ifd.as_ref().unwrap()).unwrap();
                assert_eq!(mask, vec![255; ifd.width as usize]);
                assert_eq!(vals[1], vec![1.; ifd.width as usize]);
                if level == 1 {
                    assert_eq!(vals[0], [100., 0.].repeat(16));
                } else {
                    assert_eq!(vals[0], [100.; 16]);
                }
            }
        }
    }
}

#[test]
fn changing_transparent_samples_does_not_change_overviews_2960() {
    let grid = overview_grid(32, 2, true);
    let mut alpha = [0.; 64];
    alpha[0] = 255.;
    for hidden in [-30000.0f32, 0., 30000.] {
        let mut values = [hidden; 128];
        values[0] = 100.;
        values[64] = 1.;
        let raw: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let file = write_geotiff_typed_f32_chw_with_options(
            &raw,
            SampleType::Int16,
            Some(&alpha),
            None,
            |v| v,
            grid,
        );
        let idx = parse_cog(&file).unwrap();
        let ov = &idx.ifds[1];
        let bands = decode_ifd_pixels_f64(&file, ov);
        assert_eq!((bands[0][0], bands[1][0]), (100., 1.));
        let mask = decode_mask_ifd_pixels(&file, ov.mask_ifd.as_ref().unwrap()).unwrap();
        assert_eq!(&mask[..2], &[255, 0]);
    }
}

#[test]
fn invalid_typed_sentinels_are_neither_stored_nor_advertised_2960() {
    let grid = GeoTiffGridSpec::uncompressed(2, 1, [0., 0., 2., 1.], 4326, false);
    let raw: Vec<_> = [f32::NAN, 42.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    for nd in [-9999., 1.5, f64::NAN, 300., f64::INFINITY] {
        for file in [
            write_geotiff_typed_f64_with_nodata_and_options(
                &[f64::NAN, 42.],
                1,
                SampleType::Uint8,
                Some(nd),
                grid,
            ),
            write_geotiff_typed_f32_chw_with_options(
                &raw,
                SampleType::Uint8,
                None,
                Some(nd),
                |v| v,
                grid,
            ),
        ] {
            assert!(
                !walk_ifd_tags_ascending(&file).1[0]
                    .1
                    .contains(&TAG_GDAL_NODATA)
            );
            assert_eq!(decode_full_res_pixels_f64(&file).1[0], [0., 42.]);
        }
    }
    for (kind, invalid) in [
        (SampleType::Int64, 2f64.powi(63)),
        (SampleType::Uint64, 2f64.powi(64)),
        (SampleType::Float32, f64::MAX),
        (SampleType::Float64, f64::INFINITY),
    ] {
        let file = write_geotiff_typed_f64_with_nodata_and_options(
            &[f64::NAN, 42.],
            1,
            kind,
            Some(invalid),
            grid,
        );
        assert!(
            !walk_ifd_tags_ascending(&file).1[0]
                .1
                .contains(&TAG_GDAL_NODATA)
        );
    }
}

#[test]
fn fortran_npy_is_transposed_by_sample_before_mask_extraction_2960() {
    let header = |descr, shape: &[usize]| {
        let mut npy = test_encode_npy_header(descr, shape);
        let i = npy.windows(5).position(|w| w == b"False").unwrap();
        npy[i..i + 5].copy_from_slice(b"True ");
        npy
    };
    let bbox = [0., 0., 3., 2.];
    let expected = [1., 2., 3., 4., 5., 6.];
    for shape in [&[1, 2, 3][..], &[2, 3]] {
        let mut npy = header("|u1", shape);
        npy.extend([1, 4, 2, 5, 3, 6]);
        let file =
            encode_geotiff_from_npy_with_options(&npy, bbox, 4326, false, Default::default())
                .unwrap();
        assert_eq!(decode_full_res_pixels_f64(&file).1[0], expected);
        let mut f32_npy = header("<f4", shape);
        f32_npy.extend(
            [1f32, 4., 2., 5., 3., 6.]
                .into_iter()
                .flat_map(f32::to_le_bytes),
        );
        let file = encode_geotiff_from_f32_npy(&f32_npy, bbox, 4326, false).unwrap();
        assert_eq!(decode_full_res_pixels_f64(&file).1[0], expected);
    }
    let mut npy = header("<u2", &[3, 2, 3]);
    for i in [1u16, 4, 2, 5, 3, 6] {
        npy.extend(
            [i, 1000 + i, if i % 2 == 1 { u16::MAX } else { 0 }]
                .into_iter()
                .flat_map(u16::to_le_bytes),
        );
    }
    let file =
        encode_geotiff_from_npy_with_options(&npy, bbox, 4326, true, Default::default()).unwrap();
    let (ifd, values) = decode_full_res_pixels_f64(&file);
    assert_eq!(values[0], expected);
    assert_eq!(values[1], expected.map(|v| v + 1000.));
    assert_eq!(
        decode_mask_ifd_pixels(&file, ifd.mask_ifd.as_ref().unwrap()).unwrap(),
        [255, 0, 255, 0, 255, 0]
    );
}

#[test]
fn gray_alpha_overview_avoids_declared_nodata() {
    let spec = GeoTiffSpec {
        extra_samples: &[2],
        ..sizing_spec_2836(
            (32, 32),
            2,
            GeoTiffSample::U8,
            GeoTiffLayout::Chunky,
            Some("7"),
        )
    };
    let file = write_geotiff_with_options(&spec, sizing_options_2836(Some(16), true), |buf| {
        buf.put_slice(&[6, 255, 8, 255].repeat(512));
    });
    let index = parse_cog(&file).unwrap();
    assert_eq!(index.nodata_f64, Some(7.));
    let overview = &index.ifds[1];
    assert_eq!((overview.width, overview.height), (16, 16));
    let (offset, len) = overview.tile_byte_range(0, 0, 0).unwrap();
    let tile = cogzilla_codec::decode_tile_rows_exact(
        &file[offset as usize..offset as usize + len as usize],
        &overview.layout,
        index.nodata_f64,
        16,
    )
    .unwrap();
    for px in 0..256 {
        assert_eq!(tile.bands[0].data.get_f32(px), 8.);
        assert_eq!(tile.bands[1].data.get_f32(px), 255.);
    }
}

#[test]
fn forced_bigtiff_aligns_ifds_and_out_of_line_values() {
    for (size, tiled, sample_format, mask) in [
        (1, false, true, false),
        (1, false, false, true),
        (32, true, true, false),
        (32, true, true, true),
        (32, true, false, false),
    ] {
        let mut spec = sizing_spec_2836(
            (size, size),
            1,
            if sample_format {
                GeoTiffSample::F32
            } else {
                GeoTiffSample::U8
            },
            GeoTiffLayout::Chunky,
            Some(if sample_format { "-12345.25" } else { "255" }),
        );
        spec.sample_format_tag = sample_format;
        let options = GeoTiffWriteOptions {
            bigtiff: BigTiffMode::Force,
            ..sizing_options_2836(tiled.then_some(16), tiled)
        };
        let (pixel_size, corner) = spec.pixel_size_and_corner();
        let file = write_geotiff_placed_with_options_and_mask(
            &TiffValidityPlan::declared(&spec),
            GeoTiffPlacement::ScaleTiepoint { pixel_size, corner },
            options,
            OverviewValidity::default(),
            mask.then(|| vec![1; (size * size) as usize]),
            |buf| buf.put_bytes(0, spec.pixel_bytes()),
        );
        assert_eq!(&file[..4], b"II+\0");
        let word = |at: usize| u64::from_le_bytes(file[at..at + 8].try_into().unwrap()) as usize;
        let mut next = word(8);
        let mut count = 0;
        while next != 0 {
            assert_eq!(next % 8, 0);
            let end = next + 8 + 20 * word(next);
            let mut external_tags = Vec::new();
            for entry in (next + 8..end).step_by(20) {
                let ty = u16::from_le_bytes(file[entry + 2..entry + 4].try_into().unwrap());
                let width = match ty {
                    TYPE_ASCII => 1,
                    TYPE_SHORT => 2,
                    TYPE_LONG => 4,
                    TYPE_LONG8 | TYPE_DOUBLE => 8,
                    _ => panic!("unexpected tag type {ty}"),
                };
                if width * word(entry + 4) > 8 {
                    let tag = u16::from_le_bytes(file[entry..entry + 2].try_into().unwrap());
                    assert_eq!(word(entry + 12) % 8, 0, "tag {tag} at {entry}");
                    external_tags.push(tag);
                }
            }
            if count == 0 {
                for tag in [33550, 33922, 34735] {
                    assert!(external_tags.contains(&tag), "missing external tag {tag}");
                }
            }
            next = word(end);
            count += 1;
        }
        assert_eq!(count, (1 + usize::from(tiled)) * (1 + usize::from(mask)));
    }
}

#[test]
fn callback_pyramids_match_buffered_pixels_and_cog_order() {
    for (width, height, side, factors) in [
        (17u32, 1u32, 16u32, &[2u32][..]),
        (513, 1, 512, &[2]),
        (137, 193, 64, &[2, 4]),
        (257, 259, 64, &[2, 4, 8]),
    ] {
        let spec = GeoTiffSpec {
            width,
            height,
            bands: 1,
            sample: GeoTiffSample::U8,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata: Some("0"),
            bbox: [0., 0., width.into(), height.into()],
            epsg: 32614,
        };
        let options = GeoTiffWriteOptions {
            tile_size: Some(side),
            overviews: true,
            ..Default::default()
        };
        let pixels: Vec<_> = (0..width * height).map(|i| (i * 37 % 251) as u8).collect();
        let buffered =
            try_write_geotiff_with_options(&spec, options, |out| out.extend_from_slice(&pixels))
                .unwrap();
        let mut calls = 0;
        let file = try_write_geotiff_tiled_with_options(&spec, options, |tx, ty, band, tile| {
            assert_eq!(band, 0);
            calls += 1;
            tile.fill(255);
            for y in 0..side.min(height - ty * side) {
                for x in 0..side.min(width - tx * side) {
                    tile[(y * side + x) as usize] =
                        pixels[((ty * side + y) * width + tx * side + x) as usize];
                }
            }
        })
        .unwrap();
        assert_eq!(calls, width.div_ceil(side) * height.div_ceil(side));
        let idx = parse_cog(&file).unwrap();
        let reference = parse_cog(&buffered).unwrap();
        assert_eq!(idx.ifds.len(), 1 + factors.len());
        for (i, factor) in std::iter::once(1)
            .chain(factors.iter().copied())
            .enumerate()
        {
            let ifd = &idx.ifds[i];
            assert_eq!(
                (ifd.width, ifd.height),
                (width.div_ceil(factor), height.div_ceil(factor))
            );
            assert_eq!(
                decode_ifd_pixels_f64(&file, ifd),
                decode_ifd_pixels_f64(&buffered, &reference.ifds[i])
            );
            if i > 0 {
                assert!(ifd.tile_offsets.last().unwrap() < &idx.ifds[i - 1].tile_offsets[0]);
            }
        }
        assert_eq!(file, buffered);
    }
}

#[test]
fn palette_overviews_select_first_valid_index() {
    let pattern = [2, 200, 200, 2, 200, 2, 2, 200, 0, 200, 2, 200, 2, 2, 200, 2];
    let spec = sizing_spec_2836(
        (4, 4),
        1,
        GeoTiffSample::U8,
        GeoTiffLayout::Chunky,
        Some("0"),
    );
    let mut plan = TiffValidityPlan::declared(&spec);
    plan.tags.colors = Some(&[0; 768 * 2]);
    let (raw, _) = downsample_2x_raw(
        &pattern,
        SampleValidity::ALL_VALID,
        Downsample2xParams {
            src_w: 4,
            src_h: 4,
            plan: &plan,
        },
    );
    assert_eq!(raw, [2, 200, 200, 2]);

    // Repeat the pattern across a raster larger than the minimum 16-pixel tile.
    let pixels: Vec<_> = pattern
        .chunks_exact(4)
        .flat_map(|row| row.repeat(8))
        .collect();
    for photo in [1, 3] {
        let staged = crate::fixture::RawTiffBuilder::new(32, 4)
            .geo_projected(32614, 500000., 4000000., 1.)
            .colormap(vec![0; 768])
            .photometric(photo)
            .nodata("0")
            .pixels_u8(&pixels)
            .build();
        let file = try_reencode_staged_geotiff_if_needed(
            staged.into(),
            GeoTiffWriteOptions {
                tile_size: Some(16),
                overviews: true,
                ..Default::default()
            },
        )
        .unwrap();
        let idx = parse_cog(&file).unwrap();
        let overview = read_ifd_band_u8(&file, &idx.ifds[1]);
        assert_eq!(
            overview[0],
            [[2, 200].repeat(8), [200, 2].repeat(8)].concat()
        );
    }
}
