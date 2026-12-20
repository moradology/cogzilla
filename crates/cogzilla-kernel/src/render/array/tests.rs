use super::*;
use crate::colormap::ColormapName;

#[test]
fn render_f32_array_non_square_png_jpeg_webp_and_raw() {
    let (w, h) = (300u32, 200u32);
    let mut data = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            data.push((x + y) as f32);
        }
    }

    // PNG (grayscale)
    let style = SingleBandStyle::default().rescale(0.0, 510.0);
    let png = render_f32_array(&data, w, h, &style).unwrap();
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
    #[cfg(feature = "deflate")]
    {
        let (dec_w, dec_h, _rgba) = cogzilla_codec::decode_png_rgba(&png).unwrap();
        assert_eq!((dec_w, dec_h), (w, h));
    }

    // PNG (colormapped + NaN transparency)
    let mut data_nan = data.clone();
    data_nan[0] = f32::NAN;
    let png_cmap = render_f32_array(
        &data_nan,
        w,
        h,
        &SingleBandStyle::default()
            .rescale(0.0, 510.0)
            .colormap(ColormapName::Viridis),
    )
    .unwrap();
    assert!(png_cmap.starts_with(b"\x89PNG\r\n\x1a\n"));
    #[cfg(feature = "deflate")]
    {
        let (cmap_w, cmap_h, cmap_rgba) = cogzilla_codec::decode_png_rgba(&png_cmap).unwrap();
        assert_eq!((cmap_w, cmap_h), (w, h));
        assert_eq!(cmap_rgba[3], 0, "NaN pixel must be transparent");
        assert_eq!(cmap_rgba[7], 255, "valid pixel must be opaque");
    }

    // JPEG
    #[cfg(any(
        all(feature = "mozjpeg", not(target_arch = "wasm32")),
        feature = "jpeg-encode"
    ))]
    {
        let jpeg = render_f32_array(
            &data,
            w,
            h,
            &SingleBandStyle::default()
                .rescale(0.0, 510.0)
                .format(OutputFormat::Jpeg { quality: 85 }),
        )
        .unwrap();
        assert!(jpeg.len() > 4);
        assert_eq!(&jpeg[..2], &[0xFF, 0xD8]);
        assert_eq!(&jpeg[jpeg.len() - 2..], &[0xFF, 0xD9]);
    }

    // WebP
    #[cfg(any(
        all(feature = "c-codecs", not(target_arch = "wasm32")),
        feature = "webp-encode"
    ))]
    {
        let webp = render_f32_array(
            &data,
            w,
            h,
            &SingleBandStyle::default()
                .rescale(0.0, 510.0)
                .format(OutputFormat::Webp {
                    quality: Some(80.0),
                }),
        )
        .unwrap();
        assert!(webp.len() > 12);
        assert_eq!(&webp[..4], b"RIFF");
        assert_eq!(&webp[8..12], b"WEBP");
    }

    // RawRgba (visual styled RGBA8)
    let rgba = render_f32_array(
        &data,
        w,
        h,
        &SingleBandStyle::default()
            .rescale(0.0, 510.0)
            .format(OutputFormat::RawRgba),
    )
    .unwrap();
    assert_eq!(rgba.len(), (w * h * 4) as usize);

    // Numeric formats are rejected by render_f32_array and handled by encode_f32_array.
    for numeric_fmt in [
        OutputFormat::RawF32,
        OutputFormat::RawF64,
        OutputFormat::Npy,
        OutputFormat::NpyF64,
    ] {
        assert!(matches!(
            render_f32_array(&data, w, h, &SingleBandStyle::default().format(numeric_fmt)),
            Err(CodecError::Unsupported(_))
        ));
    }

    let size = Size::new(w, h);
    let raw32 = encode_f32_array(&data, size, ArrayEncoding::RawF32).unwrap();
    assert_eq!(raw32.len(), (w * h * 4) as usize);
    let raw64 = encode_f32_array(&data, size, ArrayEncoding::RawF64).unwrap();
    assert_eq!(raw64.len(), (w * h * 8) as usize);
}

#[test]
fn render_f32_array_rejects_mismatched_and_zero_dims() {
    let style = SingleBandStyle::default();
    assert!(matches!(
        render_f32_array(&[0.0; 10], 4, 3, &style),
        Err(CodecError::SizeMismatch {
            expected: 12,
            got: 10
        })
    ));
    assert!(render_f32_array(&[], 0, 10, &style).is_err());
    assert!(render_f32_array(&[], 10, 0, &style).is_err());
}

#[test]
fn render_f32_array_to_size_upsample_and_downsample() {
    let src_w = 40u32;
    let src_h = 20u32;
    let data: Vec<f32> = (0..(src_w * src_h)).map(|i| (i % src_w) as f32).collect();
    let style = SingleBandStyle::default()
        .rescale(0.0, 40.0)
        .colormap(ColormapName::Turbo)
        .resample(ResampleMode::Bilinear);

    // Upsample to non-square 120x60
    let up = render_f32_array_to_size(&data, src_w, src_h, 120, 60, &style).unwrap();
    assert!(up.starts_with(b"\x89PNG\r\n\x1a\n"));
    #[cfg(feature = "deflate")]
    {
        let (up_w, up_h, _) = cogzilla_codec::decode_png_rgba(&up).unwrap();
        assert_eq!((up_w, up_h), (120, 60));
    }

    // Downsample to non-square 15x10 (triggers widened separable kernel)
    let down = render_f32_array_to_size(&data, src_w, src_h, 15, 10, &style).unwrap();
    assert!(down.starts_with(b"\x89PNG\r\n\x1a\n"));
    #[cfg(feature = "deflate")]
    {
        let (down_w, down_h, _) = cogzilla_codec::decode_png_rgba(&down).unwrap();
        assert_eq!((down_w, down_h), (15, 10));
    }

    // Same-size fast path
    let same = render_f32_array_to_size(&data, src_w, src_h, src_w, src_h, &style).unwrap();
    let direct = render_f32_array(&data, src_w, src_h, &style).unwrap();
    assert_eq!(same, direct);
}

#[test]
fn png_rejects_dimensions_over_pnjet_limit_instead_of_panicking() {
    assert!(ensure_visual_format(OutputFormat::Png, 8192, 8192).is_ok());
    assert!(matches!(
        ensure_visual_format(OutputFormat::Png, 8193, 8193),
        Err(CodecError::Unsupported(_))
    ));
}
