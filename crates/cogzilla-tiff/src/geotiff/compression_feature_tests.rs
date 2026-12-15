//! Writer compression across feature sets: every requested codec either encodes or downgrades
//! to one this build can encode, and the result decodes back pixel-exact.

use cogzilla_raster::{BandIndex, SampleValue};

use super::*;
use crate::{CodecError, Compression, parse_cog};

const ZSTD: bool = cfg!(all(
    feature = "zstd",
    feature = "c-codecs",
    not(target_arch = "wasm32")
));
const DEFLATE: bool = cfg!(feature = "deflate");

const REQUESTS: [Compression; 3] = [Compression::Zstd, Compression::Deflate, Compression::None];

fn expected_effective(requested: Compression) -> Compression {
    match requested {
        Compression::Zstd if ZSTD => Compression::Zstd,
        Compression::Zstd | Compression::Deflate if DEFLATE => Compression::Deflate,
        _ => Compression::None,
    }
}

fn spec(sample: GeoTiffSample) -> GeoTiffSpec<'static> {
    GeoTiffSpec {
        width: 20,
        height: 18,
        bands: 1,
        sample,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: None,
        bbox: [0., 0., 20., 18.],
        epsg: 4326,
    }
}

fn opts(compression: Compression, tiled: bool) -> GeoTiffWriteOptions {
    GeoTiffWriteOptions {
        compression,
        tile_size: tiled.then_some(16),
        ..Default::default()
    }
}

fn f32_pixels() -> Vec<f32> {
    (0..20 * 18).map(|i| i as f32 * 0.25 - 7.5).collect()
}

fn u8_pixels() -> Vec<u8> {
    (0..20 * 18).map(|i| (i * 7 % 251) as u8).collect()
}

/// Decode every block of the full-resolution image and compare against `expected`.
fn assert_roundtrip(file: &[u8], want: Compression, expected: &[SampleValue]) {
    let index = parse_cog(file).unwrap();
    let ifd = index.full_res();
    assert_eq!(ifd.compression, want);
    let (w, h) = (20usize, 18usize);
    let (bw, bh) = (ifd.tile_width as usize, ifd.tile_height as usize);
    for by in 0..h.div_ceil(bh) {
        for bx in 0..w.div_ceil(bw) {
            let band = index
                .block(0, (bx as u32, by as u32), BandIndex::new(1).unwrap())
                .unwrap()
                .unwrap()
                .decode_from_slice(file)
                .unwrap();
            for y in by * bh..((by + 1) * bh).min(h) {
                for x in bx * bw..((bx + 1) * bw).min(w) {
                    let local = (y - by * bh) * bw + (x - bx * bw);
                    let got = band.sample(local).unwrap().value;
                    assert_eq!(got, expected[y * w + x], "pixel ({x},{y}) {want:?}");
                }
            }
        }
    }
}

#[test]
fn downgrade_matches_enabled_features() {
    for requested in REQUESTS {
        let got = downgrade_unsupported_compression(opts(requested, false)).compression;
        assert_eq!(
            got,
            expected_effective(requested),
            "requested {requested:?}"
        );
    }
    assert_eq!(ZSTD, ZSTD_WRITE_SUPPORTED);
    assert_eq!(DEFLATE, DEFLATE_WRITE_SUPPORTED);
}

#[test]
fn writers_never_panic_and_roundtrip_pixel_exact() {
    let f32_px = f32_pixels();
    let u8_px = u8_pixels();
    let f32_expected: Vec<_> = f32_px.iter().map(|&v| SampleValue::F32(v)).collect();
    let u8_expected: Vec<_> = u8_px.iter().map(|&v| SampleValue::U8(v)).collect();
    let f32_bytes: Vec<u8> = f32_px.iter().flat_map(|v| v.to_le_bytes()).collect();
    let cases: [(GeoTiffSample, &[u8], &[SampleValue], usize); 2] = [
        (GeoTiffSample::F32, &f32_bytes, &f32_expected, 4),
        (GeoTiffSample::U8, &u8_px, &u8_expected, 1),
    ];

    for (sample, bytes, expected, bps) in cases {
        let spec = spec(sample);
        for requested in REQUESTS {
            let effective = expected_effective(requested);
            for tiled in [false, true] {
                let o = opts(requested, tiled);

                // Infallible wrapper: downgrades instead of panicking.
                let file = write_geotiff_with_options(&spec, o, |w| w.extend_from_slice(bytes));
                assert_roundtrip(&file, effective, expected);

                // Fallible wrapper: exact codec or an explicit Unsupported error.
                match try_write_geotiff_with_options(&spec, o, |w| w.extend_from_slice(bytes)) {
                    Ok(file) => {
                        assert_eq!(effective, requested);
                        assert_roundtrip(&file, requested, expected);
                    }
                    Err(CodecError::Unsupported(_)) => assert_ne!(effective, requested),
                    Err(e) => panic!("{requested:?}: unexpected {e}"),
                }
            }

            // Tiled fill-callback writers.
            let fill = |tx: u32, ty: u32, _band: u16, dst: &mut [u8]| {
                for row in 0..16usize {
                    let y = ty as usize * 16 + row;
                    for col in 0..16usize {
                        let x = tx as usize * 16 + col;
                        if x < 20 && y < 18 {
                            let src = (y * 20 + x) * bps;
                            let at = (row * 16 + col) * bps;
                            dst[at..at + bps].copy_from_slice(&bytes[src..src + bps]);
                        }
                    }
                }
            };
            let o = opts(requested, true);
            let file = write_geotiff_tiled_with_options(&spec, o, fill);
            assert_roundtrip(&file, effective, expected);
            match try_write_geotiff_tiled_with_options(&spec, o, fill) {
                Ok(file) => {
                    assert_eq!(effective, requested);
                    assert_roundtrip(&file, requested, expected);
                }
                Err(CodecError::Unsupported(_)) => assert_ne!(effective, requested),
                Err(e) => panic!("{requested:?}: unexpected {e}"),
            }
        }
    }

    // Typed CHW writers: infallible wrapper downgrades; fallible affine wrapper returns Unsupported
    // rather than silently downgrading.
    for requested in REQUESTS {
        let effective = expected_effective(requested);
        let grid = GeoTiffGridSpec {
            width: 20,
            height: 18,
            bbox: [0.0, 0.0, 20.0, 18.0],
            epsg: 4326,
            return_mask: false,
            options: opts(requested, true),
        };
        let file = write_geotiff_typed_f32_chw_with_options(
            &f32_bytes,
            cogzilla_raster::SampleType::Float32,
            None,
            None,
            |v| v,
            grid,
        );
        assert_roundtrip(&file, effective, &f32_expected);

        match try_write_geotiff_typed_f32_chw_affine_with_options(
            &f32_bytes,
            cogzilla_raster::SampleType::Float32,
            None,
            None,
            |v| v,
            grid,
            [1.0, 0.0, 0.0, 0.0, -1.0, 18.0],
        ) {
            Ok(file) => {
                assert_eq!(effective, requested);
                assert_roundtrip(&file, requested, &f32_expected);
            }
            Err(CodecError::Unsupported(_)) => assert_ne!(effective, requested),
            Err(e) => panic!("typed affine {requested:?}: unexpected {e}"),
        }
    }
}

#[test]
fn strict_compression_and_staging_never_substitute_a_codec() {
    let staged = write_geotiff(&spec(GeoTiffSample::U8), |out| {
        out.extend_from_slice(&u8_pixels())
    });
    for compression in REQUESTS.into_iter().chain([Compression::Jpeg]) {
        let options = opts(compression, true);
        let result = crate::try_reencode_staged_geotiff_if_needed(staged.clone(), options);
        if compression == expected_effective(compression) {
            assert_eq!(options.require_compression().unwrap(), options);
            let index = parse_cog(&result.unwrap()).unwrap();
            assert_eq!(index.full_res().compression, compression);
            assert!(!index.full_res().is_stripped);
        } else {
            assert!(
                matches!(options.require_compression(), Err(TiffError::UnsupportedCompression(code)) if code == compression.tiff_code())
            );
            assert!(
                matches!(result, Err(TiffError::UnsupportedCompression(code)) if code == compression.tiff_code())
            );
        }
    }
}
