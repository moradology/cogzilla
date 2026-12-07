use super::*;
use crate::encode::GEOTIFF_CONTENT_TYPE;

#[test]
fn staged_geotiff_preserves_encoding_when_retype_returns_input() {
    use crate::output::select::array_in_its_type;
    use cogzilla_raster::SampleType;
    use cogzilla_tiff::Compression;

    let options = GeoTiffWriteOptions {
        compression: Compression::Deflate,
        tile_size: Some(16),
        ..Default::default()
    };
    let mut typed_npy = cogzilla_kernel::encode_npy_header("<i2", &[1, 2, 2]);
    typed_npy.extend(7i16.to_le_bytes().repeat(4));
    for (fmt, payload, target, expected_type) in [
        (OutputFormat::RawF32, 7f32.to_le_bytes().repeat(4), None, SampleType::Float32),
        (OutputFormat::RawF64, 7f64.to_le_bytes().repeat(4), None, SampleType::Float64),
        (OutputFormat::Npy, typed_npy, Some(SampleType::Int16), SampleType::Int16),
    ] {
        let (stage, _) = finalize_image_output(
            payload.into(), GEOTIFF_CONTENT_TYPE, fmt, false, 2, 2,
            [0.0, 0.0, 1.0, 1.0], 4326, 85, false,
            geotiff_stage_options(options, fmt, GEOTIFF_CONTENT_TYPE, true),
        );
        let result = array_in_its_type(stage.clone(), target, false, options);
        assert_eq!(result, stage);
        let index = cogzilla_tiff::parse_cog(&result).unwrap();
        let ifd = index.full_res();
        assert_eq!(ifd.sample_type, expected_type);
        assert_eq!(ifd.compression, Compression::Deflate);
        assert!(!ifd.is_stripped);
        assert_eq!((ifd.tile_width, ifd.tile_height), (16, 16));
    }
}

#[test]
fn finalize_image_output_auto_fmt_picks_jpeg_when_opaque_and_png_when_transparent() {
    let opaque_rgba = Bytes::from([200u8, 100, 50, 255].repeat(4));
    let (jpeg_bytes, jpeg_ct) = finalize_image_output(
        opaque_rgba,
        "image/png",
        OutputFormat::RawRgba,
        true,
        2,
        2,
        [0.0, 0.0, 1.0, 1.0],
        4326,
        85,
        true,
        GeoTiffWriteOptions::default(),
    );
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
    let (png_bytes, png_ct) = finalize_image_output(
        Bytes::from(transparent_rgba),
        "image/png",
        OutputFormat::RawRgba,
        true,
        2,
        2,
        [0.0, 0.0, 1.0, 1.0],
        4326,
        85,
        true,
        GeoTiffWriteOptions::default(),
    );
    assert_eq!(png_ct, "image/png");
    assert!(png_bytes.starts_with(b"\x89PNG"));
}

#[test]
fn finalize_image_output_non_auto_wraps_geotiff_and_passes_through_png() {
    let rgba = Bytes::from([10u8, 20, 30, 255].repeat(4));
    let (tif, ct) = finalize_image_output(
        rgba,
        GEOTIFF_CONTENT_TYPE,
        OutputFormat::RawRgba,
        false,
        2,
        2,
        [0.0, 0.0, 1.0, 1.0],
        4326,
        85,
        true,
        GeoTiffWriteOptions::default(),
    );
    assert_eq!(ct, GEOTIFF_CONTENT_TYPE);
    assert!(tif.starts_with(b"II*\0"));

    let fake_png = Bytes::from_static(b"\x89PNG\r\n\x1a\npayload");
    let (passed, pass_ct) = finalize_image_output(
        fake_png.clone(),
        "image/png",
        OutputFormat::Png,
        false,
        2,
        2,
        [0.0, 0.0, 1.0, 1.0],
        4326,
        85,
        false,
        GeoTiffWriteOptions::default(),
    );
    assert_eq!(pass_ct, "image/png");
    assert_eq!(passed, fake_png);
}

#[test]
fn finalize_image_output_with_nodata_writes_gdal_nodata_for_typed_npy_dtypes() {
    for (descr, payload, nd_str, exp_i64, exp_f64) in [
        ("<i2", (-9999i16).to_le_bytes().repeat(4), "-9999", Some(-9999), Some(-9999.0)),
        (
            "<i8",
            9_007_199_254_740_993i64.to_le_bytes().repeat(4),
            "9007199254740993",
            Some(9_007_199_254_740_993),
            Some(9_007_199_254_740_992.0),
        ),
        ("<f8", (-32768.25f64).to_le_bytes().repeat(4), "-32768.25", None, Some(-32768.25)),
    ] {
        let mut npy = cogzilla_kernel::encode_npy_header(descr, &[1, 2, 2]);
        npy.extend_from_slice(&payload);
        let (tif, ct) = finalize_image_output_with_nodata(
            Bytes::from(npy),
            GEOTIFF_CONTENT_TYPE,
            OutputFormat::NpyF64,
            false,
            2,
            2,
            [0.0, 0.0, 1.0, 1.0],
            4326,
            85,
            false,
            Some(nd_str),
            GeoTiffWriteOptions::default(),
        );
        assert_eq!(ct, GEOTIFF_CONTENT_TYPE);
        let idx = cogzilla_tiff::parse_cog(&tif).expect("parse geotiff");
        assert_eq!(idx.nodata_i64, exp_i64, "dtype {descr}");
        assert_eq!(idx.nodata_f64, exp_f64, "dtype {descr}");
    }
}
