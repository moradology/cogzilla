use super::*;
use crate::encode::GEOTIFF_CONTENT_TYPE;

#[cfg(feature = "writer")]
#[test]
fn staged_geotiff_preserves_encoding_when_retype_returns_input() {
    use crate::output::select::array_in_its_type;
    use cogzilla_raster::SampleType;
    use cogzilla_tiff::Compression;

    let options = GeoTiffWriteOptions {
        compression: Compression::Deflate,
        tile_size: Some(16),
        overviews: true,
        ..Default::default()
    };
    // Without retype, or for visual formats / non-GeoTIFF content-type, base options pass through.
    assert!(
        geotiff_stage_options(options, OutputFormat::RawF32, GEOTIFF_CONTENT_TYPE, false).overviews
    );
    assert!(
        geotiff_stage_options(options, OutputFormat::RawRgba, GEOTIFF_CONTENT_TYPE, true).overviews
    );
    assert!(geotiff_stage_options(options, OutputFormat::RawF32, "image/png", true).overviews);

    let mut typed_npy = cogzilla_kernel::encode_npy_header("<i2", &[1, 2, 2]);
    typed_npy.extend(7i16.to_le_bytes().repeat(4));
    for (fmt, payload, target, expected_type) in [
        (
            OutputFormat::RawF32,
            7f32.to_le_bytes().repeat(4),
            None,
            SampleType::Float32,
        ),
        (
            OutputFormat::RawF64,
            7f64.to_le_bytes().repeat(4),
            None,
            SampleType::Float64,
        ),
        (
            OutputFormat::Npy,
            typed_npy,
            Some(SampleType::Int16),
            SampleType::Int16,
        ),
    ] {
        let grid = FinalGrid {
            width: 2,
            height: 2,
            bbox: [10.0, 20.0, 30.0, 40.0],
            epsg: 3857,
            return_mask: false,
            tiff_options: geotiff_stage_options(options, fmt, GEOTIFF_CONTENT_TYPE, true),
        };
        let (stage, _) = finalize_staged(
            StagedInput::from_output_format(payload.into(), fmt, GEOTIFF_CONTENT_TYPE, 2, 2),
            FinalDestination::GeoTiff {
                grid,
                nodata: Some("-9999"),
            },
        )
        .unwrap();
        let result = array_in_its_type(stage.clone(), target, false, options);
        let staged = cogzilla_tiff::parse_cog(&stage).unwrap();
        assert!(staged.full_res().is_stripped);
        let index = cogzilla_tiff::parse_cog(&result).unwrap();
        let ifd = index.full_res();
        assert_eq!(index.epsg(), Some(3857));
        assert_eq!(ifd.pixel_to_crs, staged.full_res().pixel_to_crs);
        assert_eq!(
            index.nodata_f64.map(f64::to_bits),
            staged.nodata_f64.map(f64::to_bits)
        );
        assert_eq!(ifd.sample_type, expected_type);
        assert_eq!(ifd.compression, Compression::Deflate);
        assert!(!ifd.is_stripped);
        assert_eq!((ifd.tile_width, ifd.tile_height), (16, 16));
        let (off, len) = ifd.tile_byte_range(0, 0, 0).unwrap();
        let tile = cogzilla_codec::decode_tile_rows_exact_unmasked(
            &result[off as usize..off as usize + len as usize],
            &ifd.layout,
            None,
            16,
        )
        .unwrap();
        for i in [0, 1, 16, 17] {
            assert_eq!(tile.bands[0].data.get_f64(i), 7.0);
        }
    }
}

#[cfg(feature = "writer")]
#[test]
fn typed_retype_from_single_strip_writes_exact_tiled_pyramid() {
    use crate::output::select::array_in_its_type;
    use cogzilla_raster::SampleType;
    use cogzilla_tiff::Compression;

    let options = GeoTiffWriteOptions {
        compression: Compression::Deflate,
        tile_size: Some(16),
        overviews: true,
        ..Default::default()
    };
    let value = |x: u32, y: u32| 1000 + (y / 2) * 16 + x / 2;
    let pixels: Vec<u8> = (0..32 * 32)
        .flat_map(|i| (value(i % 32, i / 32) as f32).to_le_bytes())
        .collect();
    let fmt = OutputFormat::RawF32;
    let (stage, _) = finalize_staged(
        StagedInput::RawF32 {
            bytes: pixels.into(),
            width: 32,
            height: 32,
        },
        FinalDestination::GeoTiff {
            grid: FinalGrid {
                width: 32,
                height: 32,
                bbox: [10.0, 20.0, 42.0, 52.0],
                epsg: 3857,
                return_mask: false,
                tiff_options: geotiff_stage_options(options, fmt, GEOTIFF_CONTENT_TYPE, true),
            },
            nodata: None,
        },
    )
    .unwrap();
    let staged = cogzilla_tiff::parse_cog(&stage).unwrap();
    let strip = staged.full_res();
    assert_eq!(staged.ifds.len(), 1);
    assert_eq!(strip.sample_type, SampleType::Float32);
    assert!(strip.is_stripped);
    assert_eq!(strip.compression, Compression::None);
    assert_eq!(strip.tile_offsets.len(), 1);

    let result = array_in_its_type(stage, Some(SampleType::Uint16), false, options);
    let index = cogzilla_tiff::parse_cog(&result).unwrap();
    assert_eq!(index.ifds.len(), 2);
    for (ifd, scale) in index.ifds.iter().zip([1, 2]) {
        assert_eq!((ifd.width, ifd.height), (32 / scale, 32 / scale));
        assert_eq!(ifd.sample_type, SampleType::Uint16);
        assert_eq!(ifd.compression, Compression::Deflate);
        assert!(!ifd.is_stripped);
        assert_eq!((ifd.tile_width, ifd.tile_height), (16, 16));
        for ty in 0..ifd.tiles_down {
            for tx in 0..ifd.tiles_across {
                let (off, len) = ifd.tile_byte_range(tx, ty, 0).unwrap();
                let tile = cogzilla_codec::decode_tile_rows_exact_unmasked(
                    &result[off as usize..off as usize + len as usize],
                    &ifd.layout,
                    None,
                    16,
                )
                .unwrap();
                for i in 0..256 {
                    let expected = value((16 * tx + i % 16) * scale, (16 * ty + i / 16) * scale);
                    assert_eq!(tile.bands[0].data.get_f64(i as usize), f64::from(expected));
                }
            }
        }
    }
}

#[test]
fn finalize_image_output_auto_fmt_picks_jpeg_when_opaque_and_png_when_transparent() {
    let opaque_rgba = Bytes::from([200u8, 100, 50, 255].repeat(4));
    let (jpeg_bytes, jpeg_ct) = finalize_staged(
        StagedInput::Rgba8 {
            bytes: opaque_rgba,
            width: 2,
            height: 2,
        },
        FinalDestination::AutoImage {
            jpeg_quality: 85,
            return_mask: true,
        },
    )
    .unwrap();
    // Builds without a JPEG encoder fall back to PNG.
    let (want_ct, magic): (_, &[u8]) = if cfg!(any(feature = "mozjpeg", feature = "full-codecs")) {
        ("image/jpeg", &[0xFF, 0xD8])
    } else {
        ("image/png", b"\x89PNG")
    };
    assert_eq!(jpeg_ct, want_ct);
    assert!(jpeg_bytes.starts_with(magic));

    let mut transparent_rgba = [200u8, 100, 50, 255].repeat(4);
    transparent_rgba[3] = 0;
    let (png_bytes, png_ct) = finalize_staged(
        StagedInput::Rgba8 {
            bytes: Bytes::from(transparent_rgba),
            width: 2,
            height: 2,
        },
        FinalDestination::AutoImage {
            jpeg_quality: 85,
            return_mask: true,
        },
    )
    .unwrap();
    assert_eq!(png_ct, "image/png");
    assert!(png_bytes.starts_with(b"\x89PNG"));
}

#[cfg(feature = "writer")]
#[test]
fn finalize_image_output_non_auto_wraps_geotiff_and_passes_through_png() {
    let rgba = Bytes::from([10u8, 20, 30, 255].repeat(4));
    let (tif, ct) = finalize_staged(
        StagedInput::Rgba8 {
            bytes: rgba,
            width: 2,
            height: 2,
        },
        FinalDestination::GeoTiff {
            grid: FinalGrid {
                width: 2,
                height: 2,
                bbox: [0.0, 0.0, 1.0, 1.0],
                epsg: 4326,
                return_mask: true,
                tiff_options: GeoTiffWriteOptions::default(),
            },
            nodata: None,
        },
    )
    .unwrap();
    assert_eq!(ct, GEOTIFF_CONTENT_TYPE);
    assert!(tif.starts_with(b"II*\0"));

    let fake_png = Bytes::from_static(b"\x89PNG\r\n\x1a\npayload");
    let (passed, pass_ct) = finalize_staged(
        StagedInput::Final {
            bytes: fake_png.clone(),
            content_type: "image/png",
        },
        FinalDestination::Passthrough("image/png"),
    )
    .unwrap();
    assert_eq!(pass_ct, "image/png");
    assert_eq!(passed, fake_png);
}

#[cfg(feature = "writer")]
#[test]
fn finalize_image_output_with_nodata_writes_gdal_nodata_for_typed_npy_dtypes() {
    for (descr, payload, nd_str, exp_i64, exp_f64) in [
        (
            "<i2",
            (-9999i16).to_le_bytes().repeat(4),
            "-9999",
            Some(-9999),
            Some(-9999.0),
        ),
        (
            "<i8",
            9_007_199_254_740_993i64.to_le_bytes().repeat(4),
            "9007199254740993",
            Some(9_007_199_254_740_993),
            Some(9_007_199_254_740_992.0),
        ),
        (
            "<f8",
            (-32768.25f64).to_le_bytes().repeat(4),
            "-32768.25",
            None,
            Some(-32768.25),
        ),
    ] {
        let mut npy = cogzilla_kernel::encode_npy_header(descr, &[1, 2, 2]);
        npy.extend_from_slice(&payload);
        let (tif, ct) = finalize_staged(
            StagedInput::Npy {
                bytes: Bytes::from(npy),
                width: 2,
                height: 2,
            },
            FinalDestination::GeoTiff {
                grid: FinalGrid {
                    width: 2,
                    height: 2,
                    bbox: [0.0, 0.0, 1.0, 1.0],
                    epsg: 4326,
                    return_mask: false,
                    tiff_options: GeoTiffWriteOptions::default(),
                },
                nodata: Some(nd_str),
            },
        )
        .unwrap();
        assert_eq!(ct, GEOTIFF_CONTENT_TYPE);
        let idx = cogzilla_tiff::parse_cog(&tif).expect("parse geotiff");
        assert_eq!(idx.nodata_i64, exp_i64, "dtype {descr}");
        assert_eq!(idx.nodata_f64, exp_f64, "dtype {descr}");
    }
}

#[test]
fn finalize_staged_never_sniffs_png_npy_or_tiff_magic_in_raw_f32_3387() {
    // 3x3 RawF32 (36 bytes) whose first 8 bytes equal the PNG signature and bytes 12..16 equal
    // `IHDR` — would fool the legacy superficial PNG check, but typed `StagedInput::RawF32`
    // must ALWAYS encode a valid 16-bit PNG rather than passing raw bytes through.
    let mut raw = vec![0u8; 9 * 4];
    raw[0..8].copy_from_slice(b"\x89PNG\r\n\x1a\n");
    raw[12..16].copy_from_slice(b"IHDR");
    raw[16..20].copy_from_slice(&1000.0_f32.to_le_bytes());

    let (png, ct) = finalize_staged(
        StagedInput::RawF32 {
            bytes: Bytes::from(raw.clone()),
            width: 3,
            height: 3,
        },
        FinalDestination::Png16 { return_mask: false },
    )
    .expect("RawF32 with PNG+IHDR prefix must encode as 16-bit PNG");
    assert_eq!(ct, "image/png");
    assert_ne!(
        png.as_ref(),
        raw.as_slice(),
        "must not pass raw bytes through"
    );
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

    // RawF32 starting with NPY magic or Classic TIFF magic must still encode as GeoTIFF/PNG16.
    for prefix in [b"\x93NUMPY".as_slice(), b"II*\0\x08\0".as_slice()] {
        let mut buf = vec![0u8; 4 * 4];
        buf[..prefix.len()].copy_from_slice(prefix);
        let (png_out, _) = finalize_staged(
            StagedInput::RawF32 {
                bytes: Bytes::from(buf.clone()),
                width: 2,
                height: 2,
            },
            FinalDestination::Png16 { return_mask: false },
        )
        .expect("RawF32 with magic prefix -> PNG16");
        assert!(png_out.starts_with(b"\x89PNG\r\n\x1a\n"));

        #[cfg(feature = "writer")]
        {
            let (tif_out, tif_ct) = finalize_staged(
                StagedInput::RawF32 {
                    bytes: Bytes::from(buf),
                    width: 2,
                    height: 2,
                },
                FinalDestination::GeoTiff {
                    grid: FinalGrid {
                        width: 2,
                        height: 2,
                        bbox: [0.0, 0.0, 1.0, 1.0],
                        epsg: 4326,
                        return_mask: false,
                        tiff_options: GeoTiffWriteOptions::default(),
                    },
                    nodata: None,
                },
            )
            .expect("RawF32 with magic prefix -> GeoTIFF");
            assert_eq!(tif_ct, GEOTIFF_CONTENT_TYPE);
            let parsed = cogzilla_tiff::parse_cog(&tif_out).expect("valid geotiff");
            assert_eq!(parsed.full_res().sample_type, SampleType::Float32);
        }
    }
}

#[test]
fn finalize_staged_rejects_malformed_npy_and_zero_dimensions_3387() {
    // Malformed NPY -> typed error (never blank PNG or empty TIFF).
    assert!(
        finalize_staged(
            StagedInput::Npy {
                bytes: Bytes::from_static(b"\x93NUMPY\x01\x00truncated"),
                width: 2,
                height: 2,
            },
            FinalDestination::Png16 { return_mask: false },
        )
        .is_err()
    );
    #[cfg(feature = "writer")]
    {
        let grid = FinalGrid {
            width: 2,
            height: 2,
            bbox: [0.0, 0.0, 1.0, 1.0],
            epsg: 4326,
            return_mask: false,
            tiff_options: GeoTiffWriteOptions::default(),
        };
        assert!(
            finalize_staged(
                StagedInput::Npy {
                    bytes: Bytes::from_static(b"not-npy"),
                    width: 2,
                    height: 2,
                },
                FinalDestination::GeoTiff { grid, nodata: None },
            )
            .is_err()
        );
        assert!(
            finalize_staged(
                StagedInput::RawF32 {
                    bytes: Bytes::from_static(&[0u8; 16]),
                    width: 0,
                    height: 2,
                },
                FinalDestination::GeoTiff {
                    grid: FinalGrid { width: 0, ..grid },
                    nodata: None,
                },
            )
            .is_err()
        );
    }
}

#[cfg(feature = "writer")]
#[test]
fn finalize_staged_geotiff_deflate_tiled_overviews_and_exact_u64_3387() {
    use cogzilla_tiff::Compression;

    // 1. Deflate tiled (16x16) + overview level from RawF32.
    let raw: Vec<u8> = (0..(32 * 32))
        .flat_map(|i| (i as f32).to_le_bytes())
        .collect();
    let opts = GeoTiffWriteOptions {
        compression: Compression::Deflate,
        tile_size: Some(16),
        overviews: true,
        ..Default::default()
    };
    let (tif, ct) = finalize_staged(
        StagedInput::RawF32 {
            bytes: Bytes::from(raw),
            width: 32,
            height: 32,
        },
        FinalDestination::GeoTiff {
            grid: FinalGrid {
                width: 32,
                height: 32,
                bbox: [0.0, 0.0, 32.0, 32.0],
                epsg: 3857,
                return_mask: false,
                tiff_options: opts,
            },
            nodata: None,
        },
    )
    .expect("deflate tiled geotiff");
    assert_eq!(ct, GEOTIFF_CONTENT_TYPE);
    let idx = cogzilla_tiff::parse_cog(&tif).expect("parse geotiff");
    assert_eq!(idx.ifds.len(), 2);
    assert_eq!(idx.full_res().compression, Compression::Deflate);
    assert_eq!(
        (idx.full_res().tile_width, idx.full_res().tile_height),
        (16, 16)
    );

    // 2. Exact u64 NPY -> GeoTIFF preserves 64-bit integer nodata tag & sample type.
    let exact_u64: u64 = 9_007_199_254_740_995;
    let mut npy = cogzilla_kernel::encode_npy_header("<u8", &[1, 2, 2]);
    for v in [exact_u64, exact_u64, exact_u64, 0u64] {
        npy.extend_from_slice(&v.to_le_bytes());
    }
    let (u64_tif, _) = finalize_staged(
        StagedInput::Npy {
            bytes: Bytes::from(npy),
            width: 2,
            height: 2,
        },
        FinalDestination::GeoTiff {
            grid: FinalGrid {
                width: 2,
                height: 2,
                bbox: [0.0, 0.0, 1.0, 1.0],
                epsg: 4326,
                return_mask: false,
                tiff_options: GeoTiffWriteOptions::default(),
            },
            nodata: Some("0"),
        },
    )
    .expect("u64 geotiff");
    let u64_idx = cogzilla_tiff::parse_cog(&u64_tif).expect("parse u64 geotiff");
    assert_eq!(u64_idx.full_res().sample_type, SampleType::Uint64);
    assert_eq!(u64_idx.nodata_u64, Some(0));
}
