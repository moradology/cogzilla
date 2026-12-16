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
        let (stage, _) = try_finalize_image_output_with_nodata(
            payload.into(),
            GEOTIFF_CONTENT_TYPE,
            fmt,
            None,
            false,
            2,
            2,
            [10.0, 20.0, 30.0, 40.0],
            3857,
            85,
            false,
            Some("-9999"),
            geotiff_stage_options(options, fmt, GEOTIFF_CONTENT_TYPE, true),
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
    let (stage, _) = try_finalize_image_output(
        pixels.into(),
        GEOTIFF_CONTENT_TYPE,
        fmt,
        None,
        false,
        32,
        32,
        [10.0, 20.0, 42.0, 52.0],
        3857,
        85,
        false,
        geotiff_stage_options(options, fmt, GEOTIFF_CONTENT_TYPE, true),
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
    let (jpeg_bytes, jpeg_ct) = try_finalize_image_output(
        opaque_rgba,
        "image/png",
        OutputFormat::RawRgba,
        None,
        true,
        2,
        2,
        [0.0, 0.0, 1.0, 1.0],
        4326,
        85,
        true,
        GeoTiffWriteOptions::default(),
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
    let (png_bytes, png_ct) = try_finalize_image_output(
        Bytes::from(transparent_rgba),
        "image/png",
        OutputFormat::RawRgba,
        None,
        true,
        2,
        2,
        [0.0, 0.0, 1.0, 1.0],
        4326,
        85,
        true,
        GeoTiffWriteOptions::default(),
    )
    .unwrap();
    assert_eq!(png_ct, "image/png");
    assert!(png_bytes.starts_with(b"\x89PNG"));
}

#[cfg(feature = "writer")]
#[test]
fn finalize_image_output_non_auto_wraps_geotiff_and_passes_through_png() {
    let rgba = Bytes::from([10u8, 20, 30, 255].repeat(4));
    let (tif, ct) = try_finalize_image_output(
        rgba,
        GEOTIFF_CONTENT_TYPE,
        OutputFormat::RawRgba,
        None,
        false,
        2,
        2,
        [0.0, 0.0, 1.0, 1.0],
        4326,
        85,
        true,
        GeoTiffWriteOptions::default(),
    )
    .unwrap();
    assert_eq!(ct, GEOTIFF_CONTENT_TYPE);
    assert!(tif.starts_with(b"II*\0"));

    let fake_png = Bytes::from_static(b"\x89PNG\r\n\x1a\npayload");
    let (passed, pass_ct) = try_finalize_image_output(
        fake_png.clone(),
        "image/png",
        OutputFormat::Png,
        None,
        false,
        2,
        2,
        [0.0, 0.0, 1.0, 1.0],
        4326,
        85,
        false,
        GeoTiffWriteOptions::default(),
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
        let (tif, ct) = try_finalize_image_output_with_nodata(
            Bytes::from(npy),
            GEOTIFF_CONTENT_TYPE,
            OutputFormat::NpyF64,
            None,
            false,
            2,
            2,
            [0.0, 0.0, 1.0, 1.0],
            4326,
            85,
            false,
            Some(nd_str),
            GeoTiffWriteOptions::default(),
        )
        .unwrap();
        assert_eq!(ct, GEOTIFF_CONTENT_TYPE);
        let idx = cogzilla_tiff::parse_cog(&tif).expect("parse geotiff");
        assert_eq!(idx.nodata_i64, exp_i64, "dtype {descr}");
        assert_eq!(idx.nodata_f64, exp_f64, "dtype {descr}");
    }
}

#[test]
fn finalize_masked_planes_preserves_valid_unscaled_zero_and_per_band_masks_3305() {
    // 4-pixel per-band scaled sentinel control:
    // Band A: packed nodata=0, scale=2, offset=-2 -> raw 1 becomes valid physical 0.0
    // Band B: packed nodata=255 -> raw 12 is valid, raw 255 is invalid
    // Pixel 0: (A=1, B=12)  -> valid A=0.0, valid B=12.0
    // Pixel 1: (A=0, B=12)  -> invalid A,   valid B=12.0
    // Pixel 2: (A=1, B=255) -> valid A=0.0, invalid B
    // Pixel 3: (A=0, B=255) -> both invalid
    let base_planes = vec![vec![0.0_f32, -2.0, 0.0, -2.0], vec![12.0_f32, 12.0, 255.0, 255.0]];
    let valid = vec![vec![true, false, true, false], vec![true, true, false, false]];

    // return_mask=true: valid unscaled 0.0 stays 0.0; invalid samples become NaN; pixel mask is [255, 255, 255, 0].
    let mut masked = base_planes.clone();
    let mask = finalize_masked_planes_f32(
        &mut masked,
        &valid,
        OutputPolicy {
            return_mask: true,
            output_nodata: None,
        },
    )
    .expect("mask returned");
    assert_eq!(mask, vec![255, 255, 255, 0]);
    assert_eq!(masked[0][0], 0.0);
    assert!(masked[0][1].is_nan());
    assert_eq!(masked[0][2], 0.0);
    assert!(masked[0][3].is_nan());
    assert_eq!(masked[1][0], 12.0);
    assert_eq!(masked[1][1], 12.0);
    assert!(masked[1][2].is_nan());
    assert!(masked[1][3].is_nan());

    // return_mask=false with explicit output_nodata=-9999: valid 0.0 stays 0.0; invalid cells filled per band.
    let mut unmasked = base_planes;
    let none_mask = finalize_masked_planes_f32(
        &mut unmasked,
        &valid,
        OutputPolicy {
            return_mask: false,
            output_nodata: Some(cogzilla_raster::ScalarValue::I64(-9999)),
        },
    );
    assert!(none_mask.is_none());
    assert_eq!(unmasked[0], vec![0.0, -9999.0, 0.0, -9999.0]);
    assert_eq!(unmasked[1], vec![12.0, 12.0, -9999.0, -9999.0]);
}
