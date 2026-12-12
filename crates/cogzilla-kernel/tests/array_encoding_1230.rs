//! Acceptance tests for GitHub issue #1230:
//! dense numeric array encoding (`encode_f32_array` / `ArrayEncoding`) and
//! styled visual rendering (`render_f32_array` / `render_f32_array_to_size`).

#[test]
fn encode_numeric_arrays_and_render_visual_output() {
    use cogzilla_kernel::{
        ArrayEncoding, OutputFormat, SingleBandStyle, encode_f32_array, render_f32_array,
    };
    use cogzilla_raster::Size;

    let values = [0.0, 128.0, 1.0, 255.0, 64.0, 42.0];
    let size = Size::new(3, 2);
    let raw32 = encode_f32_array(&values, size, ArrayEncoding::RawF32).unwrap();
    assert_eq!(raw32.len(), 24);
    let raw = encode_f32_array(&values, size, ArrayEncoding::RawF64).unwrap();
    assert_eq!(raw.len(), 48);
    assert_eq!(f64::from_le_bytes(raw[8..16].try_into().unwrap()), 128.0);
    let npy = encode_f32_array(&values, size, ArrayEncoding::NpyF32).unwrap();
    let payload = npy_payload(&npy, "<f4", 2, 3);
    assert_eq!(payload.len(), 24);
    assert_eq!(f32::from_le_bytes(payload[4..8].try_into().unwrap()), 128.0);
    let npy64 = encode_f32_array(&values, size, ArrayEncoding::NpyF64).unwrap();
    assert_eq!(npy_payload(&npy64, "<f8", 2, 3), raw.as_ref());

    let png = render_f32_array(&values, 3, 2, &SingleBandStyle::default()).unwrap();
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
    let wrong_size = encode_f32_array(&values[..5], size, ArrayEncoding::NpyF32);
    assert!(wrong_size.is_err());
    let numeric_style = SingleBandStyle::default().format(OutputFormat::Npy);
    assert!(render_f32_array(&values, 3, 2, &numeric_style).is_err());
}

fn npy_payload<'a>(bytes: &'a [u8], dtype: &str, rows: usize, cols: usize) -> &'a [u8] {
    assert_eq!(&bytes[..8], b"\x93NUMPY\x01\x00");
    let len = usize::from(u16::from_le_bytes(bytes[8..10].try_into().unwrap()));
    let header: String = std::str::from_utf8(&bytes[10..10 + len])
        .unwrap()
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    assert!(header.contains(&format!("'descr':'{dtype}'")));
    assert!(header.contains("'fortran_order':False"));
    assert!(header.contains(&format!("'shape':({rows},{cols})")));
    &bytes[10 + len..]
}

#[test]
fn render_f32_array_rejects_all_numeric_formats_same_size_and_resized() {
    use cogzilla_kernel::{
        CodecError, OutputFormat, SingleBandStyle, render_f32_array, render_f32_array_to_size,
    };

    let values = [0.0f32, 128.0, 1.0, 255.0, 64.0, 42.0];
    for fmt in [
        OutputFormat::RawF32,
        OutputFormat::RawF64,
        OutputFormat::Npy,
        OutputFormat::NpyF64,
    ] {
        let style = SingleBandStyle::default().format(fmt);
        assert!(
            matches!(
                render_f32_array(&values, 3, 2, &style),
                Err(CodecError::Unsupported(_))
            ),
            "render_f32_array must reject {fmt}"
        );
        assert!(
            matches!(
                render_f32_array_to_size(&values, 3, 2, 3, 2, &style),
                Err(CodecError::Unsupported(_))
            ),
            "same-size render_f32_array_to_size must reject {fmt}"
        );
        assert!(
            matches!(
                render_f32_array_to_size(&values, 3, 2, 6, 4, &style),
                Err(CodecError::Unsupported(_))
            ),
            "upsampled render_f32_array_to_size must reject {fmt}"
        );
        assert!(
            matches!(
                render_f32_array_to_size(&values, 3, 2, 2, 1, &style),
                Err(CodecError::Unsupported(_))
            ),
            "downsampled render_f32_array_to_size must reject {fmt}"
        );
    }
}

#[test]
fn render_f32_array_png_nan_transparency_same_size_and_resized() {
    use cogzilla_kernel::{
        ColormapName, OutputFormat, ResampleMode, SingleBandStyle, render_f32_array,
        render_f32_array_to_size,
    };

    // Rectangular 3x2 plane with an invalid (NaN) sample at (col=1, row=0).
    let values = [0.0f32, f32::NAN, 255.0, 64.0, 128.0, 192.0];

    // Grayscale PNG with NaN -> transparent pixel at index 1, opaque elsewhere.
    let gray_style = SingleBandStyle::default().resample(ResampleMode::Nearest);
    let gray_png = render_f32_array(&values, 3, 2, &gray_style).unwrap();
    assert!(gray_png.starts_with(b"\x89PNG\r\n\x1a\n"));
    #[cfg(feature = "deflate")]
    {
        let (w, h, rgba) = cogzilla_codec::decode_png_rgba(&gray_png).unwrap();
        assert_eq!((w, h), (3, 2));
        assert_eq!(rgba[3], 255, "valid pixel (0,0) must be opaque");
        assert_eq!(rgba[7], 0, "NaN pixel (1,0) must be transparent");
        assert_eq!(rgba[11], 255, "valid pixel (2,0) must be opaque");
    }

    // Same-size render_f32_array_to_size matches render_f32_array identically.
    let same_png = render_f32_array_to_size(&values, 3, 2, 3, 2, &gray_style).unwrap();
    assert_eq!(same_png, gray_png);

    // Colormapped PNG with NaN -> transparent pixel at index 1, opaque elsewhere.
    let cmap_style = SingleBandStyle::default()
        .colormap(ColormapName::Viridis)
        .resample(ResampleMode::Nearest);
    let cmap_png = render_f32_array(&values, 3, 2, &cmap_style).unwrap();
    assert!(cmap_png.starts_with(b"\x89PNG\r\n\x1a\n"));
    #[cfg(feature = "deflate")]
    {
        let (cw, ch, crgba) = cogzilla_codec::decode_png_rgba(&cmap_png).unwrap();
        assert_eq!((cw, ch), (3, 2));
        assert_eq!(crgba[3], 255);
        assert_eq!(crgba[7], 0);
        assert_eq!(crgba[11], 255);
    }

    // Resized rectangular plane (3x2 -> 6x4) with nearest preserves NaN transparency in the middle top block.
    let resized_png = render_f32_array_to_size(&values, 3, 2, 6, 4, &cmap_style).unwrap();
    assert!(resized_png.starts_with(b"\x89PNG\r\n\x1a\n"));
    #[cfg(feature = "deflate")]
    {
        let (rw, rh, rrgba) = cogzilla_codec::decode_png_rgba(&resized_png).unwrap();
        assert_eq!((rw, rh), (6, 4));
        assert_eq!(rrgba[3], 255, "top-left valid block must be opaque");
        assert_eq!(
            rrgba[2 * 4 + 3],
            0,
            "top-middle NaN block must be transparent"
        );
        assert_eq!(
            rrgba[4 * 4 + 3],
            255,
            "top-right valid block must be opaque"
        );
    }

    // RawRgba also marks NaN transparent.
    let raw_rgba = render_f32_array(
        &values,
        3,
        2,
        &SingleBandStyle::default().format(OutputFormat::RawRgba),
    )
    .unwrap();
    assert_eq!(raw_rgba.len(), 3 * 2 * 4);
    assert_eq!(raw_rgba[3], 255);
    assert_eq!(raw_rgba[7], 0);
}

#[test]
fn encode_f32_array_header_alignment_and_error_cases() {
    use cogzilla_kernel::{ArrayEncoding, CodecError, encode_f32_array};
    use cogzilla_raster::{Size, f32_npy_shape};

    let values = [-1.5f32, 0.0, 3.25, f32::NAN, 42.0, 1024.5];
    let size = Size::new(3, 2);

    let npy32 = encode_f32_array(&values, size, ArrayEncoding::NpyF32).unwrap();
    let (shape, data_offset) = f32_npy_shape(&npy32).expect("valid <f4 .npy header");
    assert_eq!(shape, vec![2, 3]);
    assert_eq!(
        data_offset % 64,
        0,
        "NPY v1.0 header must be 64-byte aligned"
    );
    assert_eq!(npy32.len(), data_offset + values.len() * 4);
    assert!(
        f32::from_le_bytes(
            npy32[data_offset + 12..data_offset + 16]
                .try_into()
                .unwrap()
        )
        .is_nan()
    );

    let npy64 = encode_f32_array(&values, size, ArrayEncoding::NpyF64).unwrap();
    let payload64 = npy_payload(&npy64, "<f8", 2, 3);
    assert_eq!((npy64.len() - payload64.len()) % 64, 0);
    assert_eq!(payload64.len(), values.len() * 8);
    assert_eq!(
        f64::from_le_bytes(payload64[0..8].try_into().unwrap()),
        -1.5
    );
    assert!(f64::from_le_bytes(payload64[24..32].try_into().unwrap()).is_nan());

    // Size mismatch and zero-dimension errors.
    assert!(matches!(
        encode_f32_array(&values[..5], size, ArrayEncoding::RawF32),
        Err(CodecError::SizeMismatch {
            expected: 6,
            got: 5
        })
    ));
    assert!(matches!(
        encode_f32_array(&[], Size::new(0, 2), ArrayEncoding::RawF32),
        Err(CodecError::Unsupported(_))
    ));
    assert!(matches!(
        encode_f32_array(&[], Size::new(3, 0), ArrayEncoding::NpyF64),
        Err(CodecError::Unsupported(_))
    ));
}
