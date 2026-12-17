use super::*;
use cogzilla_kernel::DemAlgorithm;

#[test]
fn a_mosaic_fills_clear_pixels_only_when_nodata_height_is_asked() {
    let data = [133u8, 20, 7, 255];
    let mut half = data.repeat(16);
    half[4..8].fill(0);
    let style = |nodata_height| RenderStyle::Terrain {
        band_1based: 1,
        algorithm: DemAlgorithm::Terrarium { nodata_height },
        math: None,
    };

    // Unasked: the picture is encoded as it stands, the clear pixel still clear.
    assert_eq!(style(None).terrain_nodata_fill(), None);
    let raw = encode_mosaic_rgba_output(&style(None), 4, 4, &half, OutputFormat::RawRgba, true);
    assert_eq!(raw[..], half[..]);

    // Asked: the clear pixel is that height, as data; data pixels are untouched.
    assert_eq!(
        style(Some(250.0)).terrain_nodata_fill(),
        Some([128, 250, 0, 255])
    );
    let raw = encode_mosaic_rgba_output(
        &style(Some(250.0)),
        4,
        4,
        &half,
        OutputFormat::RawRgba,
        true,
    );
    assert_eq!(raw[..8], [133, 20, 7, 255, 128, 250, 0, 255]);
    assert!(raw.chunks_exact(4).skip(2).all(|p| p == data));

    // Not an elevation encoding: nothing to fill.
    let contours = DemAlgorithm::Contours {
        increment: 10.0,
        thickness: 1,
        minz: 0.0,
        maxz: 100.0,
    };
    let contours = RenderStyle::Terrain {
        band_1based: 1,
        algorithm: contours,
        math: None,
    };
    assert_eq!(contours.terrain_nodata_fill(), None);

    // Out-of-bounds / empty tiles honour nodata_height across RGBA and raw float formats.
    let oob_rgba = empty_tile_for_style(4, OutputFormat::RawRgba, &style(Some(250.0)));
    assert_eq!(oob_rgba.len(), 4 * 4 * 4);
    assert!(oob_rgba.chunks_exact(4).all(|p| p == [128, 250, 0, 255]));
    let oob_none = empty_tile_for_style(4, OutputFormat::RawRgba, &style(None));
    assert!(oob_none.iter().all(|&b| b == 0));
    let oob_f32 = empty_tile_for_style(2, OutputFormat::RawF32, &style(Some(250.0)));
    let vals: Vec<f32> = oob_f32
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(
        vals,
        vec![
            128.0, 128.0, 128.0, 128.0, 250.0, 250.0, 250.0, 250.0, 0.0, 0.0, 0.0, 0.0
        ]
    );
}

#[cfg(feature = "writer")]
#[test]
fn npy_as_geotiff_and_as_geotiff_match_canonical_geotiff_writer() {
    let values = [1.0f32, f32::NAN, 3.0, 4.0];
    let npy = npy_array(&values, 2, 2, 1, SampleType::Uint16, true, None);
    let bounds = [8.0, 45.0, 9.0, 46.0];
    let opts = GeoTiffWriteOptions::default();

    let direct = cogzilla_tiff::geotiff::encode_geotiff_from_npy_with_options(
        &npy, bounds, 4326, true, opts,
    )
    .unwrap();
    let via_helper = npy_as_geotiff(&npy, bounds, 4326, true, opts).unwrap();
    assert_eq!(via_helper, direct);

    let (wrapped, ct) = as_geotiff(
        (npy.clone(), "application/x-binary"),
        true,
        bounds,
        4326,
        true,
        opts,
    );
    assert_eq!(ct, GEOTIFF_CONTENT_TYPE);
    assert_eq!(wrapped, direct);

    // When tiff=false or already GeoTIFF or non-NPY payload, input passes through verbatim.
    assert_eq!(
        as_geotiff(
            (npy.clone(), "application/x-binary"),
            false,
            bounds,
            4326,
            true,
            opts
        ),
        (npy, "application/x-binary")
    );
    assert_eq!(
        as_geotiff(
            (wrapped.clone(), GEOTIFF_CONTENT_TYPE),
            true,
            bounds,
            4326,
            true,
            opts
        ),
        (wrapped, GEOTIFF_CONTENT_TYPE)
    );
    let png = grey_png(&[10, 10, 10, 255, 20, 20, 20, 255], 2, 1, false);
    assert_eq!(
        as_geotiff((png.clone(), "image/png"), true, bounds, 4326, true, opts),
        (png, "image/png")
    );
}

#[test]
fn encode_raw_f32_or_npy_preserves_rectangular_height_width_1670() {
    let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let npy = encode_raw_f32_or_npy(&values, 1, 3, 2, true, false);
    let (shape, _) = cogzilla_raster::f32_npy_shape(&npy).expect("valid f32 npy");
    assert_eq!(shape, vec![1, 2, 3]);
}

#[cfg(all(feature = "mosaic", feature = "zonal"))]
#[test]
fn pgstac_ops_encoding_reexports_produce_exact_same_bytes() {
    let rgba = vec![
        10u8, 20, 30, 255, 40, 50, 60, 0, 70, 80, 90, 255, 100, 110, 120, 255,
    ];
    let opts = EncodePictureOptions {
        two_band: false,
        formula: None,
        asked: Some((OutputFormat::Png, "image/png")),
        jpeg_quality: 85,
        return_mask: true,
        grey: false,
    };
    assert_eq!(
        crate::pgstac_ops::encoding::encode_picture(rgba.clone(), 2, 2, opts).unwrap(),
        encode_picture(rgba.clone(), 2, 2, opts).unwrap()
    );
    assert_eq!(
        crate::pgstac_ops::encoding::rgba_to_npy_u8(&rgba, 2, 2, false, true),
        rgba_to_npy_u8(&rgba, 2, 2, false, true)
    );
    let vals = [100.0f32, 200.0, 300.0, 400.0];
    let npy_a =
        crate::pgstac_ops::encoding::npy_array(&vals, 1, 2, 2, SampleType::Float32, true, None);
    let npy_b = npy_array(&vals, 1, 2, 2, SampleType::Float32, true, None);
    assert_eq!(npy_a, npy_b);
    let gt_opts = GeoTiffWriteOptions::default();
    assert_eq!(
        crate::pgstac_ops::encoding::as_geotiff(
            (npy_a.clone(), "application/x-binary"),
            true,
            [0.0, 0.0, 1.0, 1.0],
            4326,
            true,
            gt_opts
        ),
        as_geotiff(
            (npy_b, "application/x-binary"),
            true,
            [0.0, 0.0, 1.0, 1.0],
            4326,
            true,
            gt_opts
        )
    );
}

#[test]
fn encode_f32_plane_rgba_and_png_match_render_f32_array() {
    let data = [
        f32::NAN,
        f32::NEG_INFINITY,
        -10.0,
        0.0,
        50.0,
        100.0,
        200.0,
        f32::INFINITY,
    ];
    for (min, max) in [(0.0, 100.0), (50.0, 50.0), (100.0, 0.0)] {
        for cmap in [
            cogzilla_kernel::ColormapName::Viridis,
            cogzilla_kernel::ColormapName::Grayscale,
        ] {
            let style_rgba = cogzilla_kernel::SingleBandStyle {
                rescale_min: min,
                rescale_max: max,
                colormap: cmap,
                resample: cogzilla_kernel::ResampleMode::Nearest,
                format: OutputFormat::RawRgba,
            };
            let expected_rgba =
                cogzilla_kernel::render_f32_array(&data, 4, 2, &style_rgba).unwrap();
            let actual_rgba = encode_f32_plane_rgba(&data, min, max, cmap).unwrap();
            assert_eq!(actual_rgba.as_slice(), expected_rgba.as_ref());

            let style_png = cogzilla_kernel::SingleBandStyle {
                format: OutputFormat::Png,
                ..style_rgba
            };
            let expected_png = cogzilla_kernel::render_f32_array(&data, 4, 2, &style_png).unwrap();
            let actual_png = encode_f32_plane_png(&data, 4, 2, min, max, cmap).unwrap();
            assert_eq!(actual_png, expected_png);
        }
    }
}

#[test]
fn encode_raw_f32_or_npy_writes_chw_shape_for_rectangular_rasters() {
    let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let npy = encode_raw_f32_or_npy(&values, 1, 3, 2, true, false);
    assert_eq!(&npy[..6], b"\x93NUMPY");
    let hdr_len = u16::from_le_bytes([npy[8], npy[9]]) as usize;
    let hdr = std::str::from_utf8(&npy[10..10 + hdr_len]).unwrap();
    assert!(
        hdr.contains("'shape': (1, 2, 3)"),
        "unexpected NPY header: {hdr}"
    );
    assert_eq!(npy.len(), 10 + hdr_len + values.len() * 4);

    let npy_masked = encode_raw_f32_or_npy(&values, 1, 3, 2, true, true);
    let hdr_len_m = u16::from_le_bytes([npy_masked[8], npy_masked[9]]) as usize;
    let hdr_m = std::str::from_utf8(&npy_masked[10..10 + hdr_len_m]).unwrap();
    assert!(
        hdr_m.contains("'shape': (2, 2, 3)"),
        "unexpected masked NPY header: {hdr_m}"
    );
    assert_eq!(npy_masked.len(), 10 + hdr_len_m + 2 * values.len() * 4);
}

#[test]
fn png_of_16_bits_rejects_more_than_four_total_channels() {
    let four_bands = vec![100.0f32; 4 * 2 * 2];
    assert!(png_of_16_bits(&four_bands, 4, 2, 2, true).is_empty());
    assert!(png_of_16_bits(&four_bands, 5, 2, 2, false).is_empty());
    assert!(png_of_16_bits(&[], 0, 2, 2, false).is_empty());
    assert!(png_of_16_bits(&[], 0, 2, 2, true).is_empty());
    assert!(png_of_16_bits(&four_bands, 1, 0, 2, false).is_empty());
    assert!(png_of_16_bits(&four_bands, 1, 2, 0, false).is_empty());

    let valid_rgba = png_of_16_bits(&four_bands, 4, 2, 2, false);
    assert_eq!(&valid_rgba[..8], b"\x89PNG\r\n\x1a\n");
    // IHDR starts at byte 16: width(4), height(4), bit_depth(1), color_type(1)
    assert_eq!(valid_rgba[24], 16);
    assert_eq!(valid_rgba[25], 6);

    let valid_rgb_alpha = png_of_16_bits(&four_bands[..3 * 4], 3, 2, 2, true);
    assert_eq!(&valid_rgb_alpha[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(valid_rgb_alpha[24], 16);
    assert_eq!(valid_rgb_alpha[25], 6);
}

#[test]
fn rgb_validity_four_rules_and_scalar_rescale_parity() {
    // Scalar CPU byte rescalers (`rescale_byte` and `RescaleSpec::apply_u8`) share identical f64
    // arithmetic on boundary values including `-0.2f32` over `[-1, 1]`.
    for (v, lo, hi) in [
        (-0.2_f32, -1.0_f32, 1.0_f32),
        (0.0, -1.0, 1.0),
        (0.5, 0.0, 1.0),
        (50.0, 0.0, 100.0),
        (10.0, 20.0, 0.0),
    ] {
        let spec = cogzilla_raster::RescaleSpec::new(lo, hi);
        assert_eq!(
            crate::style::paint::rescale_byte(v, lo, hi),
            spec.apply_u8(v),
            "rescale mismatch for v={v} over [{lo}, {hi}]"
        );
    }

    // Pixel 0: [NaN, 1.0, +inf] over [-1.0, 1.0]; Pixel 1: [+inf, -inf, +inf].
    let r = [f32::NAN, f32::INFINITY];
    let g = [1.0_f32, f32::NEG_INFINITY];
    let b = [f32::INFINITY, f32::INFINITY];
    let lo = [-1.0_f32; 3];
    let hi = [1.0_f32; 3];

    let mut all_finite = vec![0u8; 8];
    paint_rgb_planes_rgba(
        &mut all_finite,
        [&r, &g, &b],
        lo,
        hi,
        None,
        RgbValidity::AllFinite,
    );
    assert_eq!(&all_finite[..4], &[0, 0, 0, 0]);
    assert_eq!(&all_finite[4..8], &[0, 0, 0, 0]);

    let mut any_non_nan = vec![0u8; 8];
    paint_rgb_planes_rgba(
        &mut any_non_nan,
        [&r, &g, &b],
        lo,
        hi,
        None,
        RgbValidity::AnyNonNan,
    );
    assert_eq!(&any_non_nan[..4], &[127, 255, 255, 255]);
    assert_eq!(&any_non_nan[4..8], &[255, 0, 255, 255]);

    #[cfg(feature = "mosaic")]
    {
        let mut mask_driven = vec![0u8; 8];
        paint_rgb_planes_rgba(
            &mut mask_driven,
            [&r, &g, &b],
            lo,
            hi,
            Some(&[128, 128]),
            RgbValidity::MaskDriven,
        );
        assert_eq!(&mask_driven[..4], &[0, 255, 0, 128]);
        assert_eq!(&mask_driven[4..8], &[0, 0, 0, 128]);
    }

    // 4th distinct rule: `Paint::Rgb` (pgSTAC) accepts any finite channel and writes non-finite
    // channels as byte 0, leaving all-nonfinite pixels transparent.
    let sel = cogzilla_kernel::pixel_selection::Selected {
        bands: 3,
        values: vec![r[0], r[1], g[0], g[1], b[0], b[1]],
    };
    let pg = crate::style::paint::Paint::Rgb { min: lo, max: hi }.rgba(&sel, 2);
    assert_eq!(&pg[..4], &[0, 255, 0, 255]);
    assert_eq!(&pg[4..8], &[0, 0, 0, 0]);
}

#[test]
fn npy_strip_writer_seals_finished_body_and_rejects_incomplete_rows_3352() {
    // 1. Incomplete strip writer must refuse to finish.
    let mut partial =
        NpyStripWriter::new(2, 4, 1, true, NpyMaskConvention::ZeroOr255, None).unwrap();
    partial
        .write_strip(0, 2, &[&[1.0, 2.0, 3.0, 4.0]], Some(&[1, 0, 1, 1]))
        .unwrap();
    assert!(
        partial.finish().is_err(),
        "NpyStripWriter must fail finish() when rows_written < height"
    );

    // 2. Complete strip writer seals directly into FinishedBody with exact (C+1, H, W) layout.
    let mut writer =
        NpyStripWriter::new(2, 2, 1, true, NpyMaskConvention::ZeroOr255, None).unwrap();
    writer
        .write_strip(0, 1, &[&[10.0, 20.0]], Some(&[1, 0]))
        .unwrap();
    writer
        .write_strip(1, 1, &[&[30.0, 40.0]], Some(&[0, 1]))
        .unwrap();
    let body = writer.finish().unwrap();
    let raster = ProducedRaster::Final(body);
    let ProducedRaster::Final(sealed) = raster else {
        unreachable!()
    };
    let (bytes, ct) = sealed.into_parts();
    assert_eq!(ct, "application/x-npy");
    let parsed = cogzilla_raster::parse_npy_header(&bytes).expect("valid npy header");
    assert_eq!(parsed.shape, vec![2, 2, 2]);
    let vals: Vec<f32> = bytes[parsed.data_offset..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(vals, vec![10.0, 20.0, 30.0, 40.0, 255.0, 0.0, 0.0, 255.0]);

    // 3. `mask = None` with `return_mask = true` marks all-NaN pixels invalid and finite pixels
    //    valid, and rejects overflow strip heights cleanly.
    let mut implicit =
        NpyStripWriter::new(2, 1, 1, true, NpyMaskConvention::F32MinMax, None).unwrap();
    assert!(
        implicit
            .write_strip(0, u32::MAX, &[&[1.0, f32::NAN]], None)
            .is_err()
    );
    implicit
        .write_strip(0, 1, &[&[1.0, f32::NAN]], None)
        .unwrap();
    let (bytes, _) = implicit.finish().unwrap().into_parts();
    let parsed = cogzilla_raster::parse_npy_header(&bytes).expect("valid npy header");
    let vals: Vec<f32> = bytes[parsed.data_offset..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(vals[0], 1.0);
    assert!(vals[1].is_nan());
    assert_eq!(vals[2], f32::MAX);
    assert_eq!(vals[3], f32::MIN);
}
