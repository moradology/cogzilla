use super::*;
use cogzilla_kernel::ResampleMode;
#[cfg(feature = "writer")]
use cogzilla_tiff::geotiff::{
    encode_geotiff_f32_with_options, encode_geotiff_rgba_with_options,
};
use crate::error::TilerError;

#[test]
fn wide_dtypes_select_exact_f64_for_mode_and_average() {
    let style = RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 1.0),
        colormap: cogzilla_kernel::ColormapName::Grayscale,
    };
    for st in [
        SampleType::Uint32,
        SampleType::Int32,
        SampleType::Float64,
        SampleType::Int64,
        SampleType::Uint64,
    ] {
        for mode in [
            ResampleMode::Nearest,
            ResampleMode::Bilinear,
            ResampleMode::Average,
            ResampleMode::Mode,
        ] {
            let inputs = OutputInputs {
                has_rescale: false,
                colormap_explicit: false,
                has_custom_colormap: false,
                has_color_formula: false,
                unscale: false,
                is_shown: false,
                algorithm: None,
                has_expr_raw: false,
                has_embedded_palette: false,
                resample: mode,
                reproject: mode,
                return_mask: false,
                accept_negotiated: false,
            };
            assert_eq!(
                geotiff_render_format(
                    OutputFormat::Npy,
                    "application/x-binary",
                    &inputs,
                    None,
                    &style,
                    st,
                    true,
                ),
                OutputFormat::NpyF64,
                "npy {st:?} {mode:?}"
            );
            let expected_geotiff_fmt = if matches!(st, SampleType::Int64 | SampleType::Uint64)
                && mode == ResampleMode::Nearest
            {
                OutputFormat::NpyF64
            } else {
                OutputFormat::RawF64
            };
            assert_eq!(
                geotiff_render_format(
                    OutputFormat::RawF32,
                    GEOTIFF_CONTENT_TYPE,
                    &inputs,
                    None,
                    &style,
                    st,
                    true,
                ),
                expected_geotiff_fmt,
                "geotiff {st:?} {mode:?}"
            );
        }
    }
}

#[derive(Clone)]
struct MockAsset {
    bands: u16,
    sample_type: SampleType,
    nodata: Option<f64>,
}

impl StacAssetLike for MockAsset {
    fn asset_band_count(&self) -> u16 {
        self.bands
    }
    fn asset_sample_type(&self) -> SampleType {
        self.sample_type
    }
    fn asset_scale_offset(&self, _band_0based: usize) -> (f32, f32) {
        (1.0, 0.0)
    }
    fn asset_nodata_f64(&self) -> Option<f64> {
        self.nodata
    }
    fn asset_as_cog(&self) -> Option<&cogzilla_io::OpenedCog> {
        None
    }
}

fn default_inputs() -> OutputInputs<'static> {
    OutputInputs {
        unscale: false,
        has_rescale: false,
        colormap_explicit: false,
        has_custom_colormap: false,
        has_color_formula: false,
        is_shown: false,
        algorithm: None,
        has_expr_raw: false,
        resample: ResampleMode::Nearest,
        reproject: ResampleMode::Nearest,
        return_mask: false,
        has_embedded_palette: false,
        accept_negotiated: false,
    }
}

#[test]
fn parse_ext_format_covers_supported_and_rejects_unknown() {
    assert_eq!(parse_ext_format("png", None, 85).unwrap(), (OutputFormat::Png, "image/png"));
    assert_eq!(parse_ext_format("pngraw", None, 85).unwrap(), (OutputFormat::Png, "image/png"));
    let empty_err = parse_ext_format("", None, 85).unwrap_err();
    assert!(matches!(empty_err, TilerError::BadRequest(msg) if msg.contains("empty")));
    assert_eq!(
        parse_ext_format("tif", None, 85).unwrap(),
        (OutputFormat::RawRgba, GEOTIFF_CONTENT_TYPE)
    );
    assert_eq!(
        parse_ext_format("tiff", None, 85).unwrap(),
        (OutputFormat::RawRgba, GEOTIFF_CONTENT_TYPE)
    );
    assert_eq!(
        parse_ext_format("webp", Some(80.0), 85).unwrap(),
        (OutputFormat::Webp { quality: Some(80.0) }, "image/webp")
    );
    assert_eq!(
        parse_ext_format("jpg", None, 72).unwrap(),
        (OutputFormat::Jpeg { quality: 72 }, "image/jpeg")
    );
    assert_eq!(
        parse_ext_format("jpeg", None, 90).unwrap(),
        (OutputFormat::Jpeg { quality: 90 }, "image/jpeg")
    );
    for ext in ["f32", "bin", "raw"] {
        assert_eq!(
            parse_ext_format(ext, None, 85).unwrap(),
            (OutputFormat::RawF32, "application/octet-stream")
        );
    }
    assert_eq!(
        parse_ext_format("npy", None, 85).unwrap(),
        (OutputFormat::Npy, "application/x-binary")
    );
    let err = parse_ext_format("bmp", None, 85).unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(msg) if msg.contains(".bmp")));
}

#[test]
fn reads_type_and_widest_sample_type_promote_and_default() {
    let empty: [MockAsset; 0] = [];
    assert_eq!(reads_type(&empty), SampleType::Float32);
    assert_eq!(widest_sample_type(&empty), SampleType::Uint8);

    let mixed = [
        MockAsset { bands: 1, sample_type: SampleType::Uint8, nodata: None },
        MockAsset { bands: 1, sample_type: SampleType::Int16, nodata: None },
    ];
    assert_eq!(reads_type(&mixed), SampleType::Int16);
    assert_eq!(widest_sample_type(&mixed), SampleType::Int16);

    let float_mix = [
        MockAsset { bands: 1, sample_type: SampleType::Uint16, nodata: None },
        MockAsset { bands: 1, sample_type: SampleType::Float32, nodata: None },
    ];
    assert_eq!(reads_type(&float_mix), SampleType::Float32);
    assert_eq!(widest_sample_type(&float_mix), SampleType::Float32);
}

#[cfg(feature = "writer")]
#[tokio::test]
async fn data_band_count_excludes_alpha_and_floors_at_one() {
    let rgba = [10u8, 20, 30, 255].repeat(4);
    let tif_rgba = encode_geotiff_rgba_with_options(
        2,
        2,
        &rgba,
        [0.0, 0.0, 1.0, 1.0],
        4326,
        true,
        GeoTiffWriteOptions::default(),
    );
    let store = cogzilla_io::MemoryByteStore::new();
    store.insert("mem://rgba.tif", tif_rgba.to_vec());
    let ctx = crate::cog::TilerContext::new(store, 1024 * 1024);
    let cog = ctx.open_cog("mem://rgba.tif").await.unwrap();
    let mut ifd = cog.index.full_res().clone();
    assert_eq!(data_band_count(&ifd), 3);

    ifd.extra_samples.clear();
    ifd.samples_per_pixel = 3;
    assert_eq!(data_band_count(&ifd), 3);

    ifd.samples_per_pixel = 0;
    assert_eq!(data_band_count(&ifd), 1);
}

#[test]
fn wants_f32_geotiff_respects_visual_overrides_and_styles() {
    let single = RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 255.0),
        colormap: cogzilla_kernel::ColormapName::Grayscale,
    };
    let q = default_inputs();
    assert!(!wants_f32_geotiff("image/png", &q, None, &single, SampleType::Float32));
    assert!(wants_f32_geotiff(GEOTIFF_CONTENT_TYPE, &q, None, &single, SampleType::Float32));
    assert!(!wants_f32_geotiff(GEOTIFF_CONTENT_TYPE, &q, None, &single, SampleType::Uint8));

    let q_unscale = OutputInputs { unscale: true, ..q };
    assert!(wants_f32_geotiff(GEOTIFF_CONTENT_TYPE, &q_unscale, None, &single, SampleType::Uint8));

    let q_rescale = OutputInputs { has_rescale: true, ..q };
    assert!(!wants_f32_geotiff(GEOTIFF_CONTENT_TYPE, &q_rescale, None, &single, SampleType::Float32));

    let q_cmap = OutputInputs { colormap_explicit: true, ..q };
    assert!(!wants_f32_geotiff(GEOTIFF_CONTENT_TYPE, &q_cmap, None, &single, SampleType::Float32));

    let hillshade = RenderStyle::Dem {
        band_1based: 1,
        math: None,
        algorithm: cogzilla_kernel::DemAlgorithm::Hillshade {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0,
        },
        rescale: (0.0, 255.0),
        colormap: cogzilla_kernel::ColormapName::Grayscale,
    };
    assert!(!wants_f32_geotiff(GEOTIFF_CONTENT_TYPE, &q, None, &hillshade, SampleType::Float32));

    let slope = RenderStyle::Dem {
        band_1based: 1,
        math: None,
        algorithm: cogzilla_kernel::DemAlgorithm::Slope { z_factor: 1.0 },
        rescale: (0.0, 90.0),
        colormap: cogzilla_kernel::ColormapName::Grayscale,
    };
    assert!(wants_f32_geotiff(GEOTIFF_CONTENT_TYPE, &q, None, &slope, SampleType::Float32));

    let multi = RenderStyle::MultiBand { bands_1based: vec![1, 2] };
    assert!(wants_f32_geotiff(GEOTIFF_CONTENT_TYPE, &q, None, &multi, SampleType::Uint8));
}

#[test]
fn wants_u16_png_and_render_output_format_select_raw_f32_for_u16() {
    let single = RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 65535.0),
        colormap: cogzilla_kernel::ColormapName::Grayscale,
    };
    let q = default_inputs();
    assert!(wants_u16_png(OutputFormat::Png, "image/png", &q, &single, SampleType::Uint16));
    assert!(wants_u16_png(OutputFormat::Png, "image/png", &q, &single, SampleType::Uint12));
    assert!(!wants_u16_png(OutputFormat::Png, "image/png", &q, &single, SampleType::Uint8));
    assert!(!wants_u16_png(OutputFormat::Png, "image/png", &OutputInputs { has_rescale: true, ..q }, &single, SampleType::Uint16));
    assert!(!wants_u16_png(OutputFormat::Png, "image/png", &OutputInputs { has_embedded_palette: true, ..q }, &single, SampleType::Uint16));

    assert_eq!(
        render_output_format(OutputFormat::Png, "image/png", &q, None, &single, SampleType::Uint16, true),
        OutputFormat::RawF32
    );
    assert_eq!(
        render_output_format(OutputFormat::Png, "image/png", &q, None, &single, SampleType::Uint8, true),
        OutputFormat::Png
    );
}

#[test]
fn wrap_geotiff_fmt_round_trips_rgba_f32_f64_npy_and_16bit_png() {
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let opts = GeoTiffWriteOptions::default();

    let f32_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, f32::NAN].iter().flat_map(|v| v.to_le_bytes()).collect();

    #[cfg(feature = "writer")]
    {
        // RawRgba -> GeoTIFF
        let rgba = Bytes::from([255u8, 0, 128, 255].repeat(4));
        let tif_rgba = wrap_geotiff_fmt(rgba, GEOTIFF_CONTENT_TYPE, OutputFormat::RawRgba, 2, 2, bbox, 4326, true, opts);
        assert!(tif_rgba.starts_with(b"II*\0"));

        // RawF32 -> GeoTIFF
        let tif_f32 = wrap_geotiff_fmt(Bytes::from(f32_bytes.clone()), GEOTIFF_CONTENT_TYPE, OutputFormat::RawF32, 2, 2, bbox, 4326, true, opts);
        assert!(tif_f32.starts_with(b"II*\0"));

        // RawF64 -> GeoTIFF
        let f64_bytes: Vec<u8> = [10.5f64, 20.5, 30.5, 40.5].iter().flat_map(|v| v.to_le_bytes()).collect();
        let tif_f64 = wrap_geotiff_fmt(Bytes::from(f64_bytes), GEOTIFF_CONTENT_TYPE, OutputFormat::RawF64, 2, 2, bbox, 4326, false, opts);
        assert!(tif_f64.starts_with(b"II*\0"));

        // Npy (f32) -> GeoTIFF
        let hdr = cogzilla_kernel::encode_npy_header("<f4", &[1, 2, 2]);
        let mut npy = Vec::with_capacity(hdr.len() + f32_bytes.len());
        npy.extend_from_slice(&hdr);
        npy.extend_from_slice(&f32_bytes);
        let tif_npy = wrap_geotiff_fmt(Bytes::from(npy), GEOTIFF_CONTENT_TYPE, OutputFormat::Npy, 2, 2, bbox, 4326, false, opts);
        assert!(tif_npy.starts_with(b"II*\0"));
    }
    let _ = f32_bytes;

    // RawF32 + image/png -> 16-bit PNG
    let u16_f32: Vec<u8> = [0.0f32, 1000.0, 32768.0, 65535.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let png16 = wrap_geotiff_fmt(Bytes::from(u16_f32), "image/png", OutputFormat::RawF32, 2, 2, bbox, 4326, false, opts);
    assert!(png16.starts_with(b"\x89PNG"));

    // Npy + image/png with continuous alpha preserves intermediate 16-bit alpha (#1675)
    let raw_1px: Vec<u8> = [1234.0f32].iter().flat_map(|v| v.to_le_bytes()).collect();
    let alpha_1px = [32768.0f32 * (255.0 / 65535.0)];
    let npy_alpha = cogzilla_kernel::wrap_raw_f32_as_npy_with_alpha_mask(
        Bytes::from(raw_1px),
        1,
        1,
        1,
        Some(&alpha_1px),
        true,
    );
    let png16_alpha = wrap_geotiff_fmt(npy_alpha, "image/png", OutputFormat::Npy, 1, 1, bbox, 4326, true, opts);
    let expected = crate::encode::png_of_16_bits_with_alpha(&[1234.0], 1, 1, 1, Some(&alpha_1px), true);
    let binary = crate::encode::png_of_16_bits(&[1234.0], 1, 1, 1, true);
    assert!(png16_alpha.starts_with(b"\x89PNG"));
    assert_eq!(png16_alpha[24], 16, "16-bit PNG depth");
    assert_eq!(png16_alpha[25], 4, "Grayscale+Alpha color type");
    assert_eq!(png16_alpha, expected);
    assert_ne!(png16_alpha, binary, "partial alpha must not binarize to 65535");

    // Npy + image/png with RawF32 fallback bytes still encodes a valid 16-bit PNG (not blank)
    let raw_fb: Vec<u8> = [1234.0f32].iter().flat_map(|v| v.to_le_bytes()).collect();
    let png16_fb = wrap_geotiff_fmt(Bytes::from(raw_fb), "image/png", OutputFormat::Npy, 1, 1, bbox, 4326, true, opts);
    assert_eq!(png16_fb, binary);

    // Unified npy_absent_fill single source of truth
    assert_eq!(npy_absent_fill(false, false, Some(-9999.0)), Some(-9999.0));
    assert_eq!(npy_absent_fill(true, false, Some(-9999.0)), None);
    assert_eq!(npy_absent_fill(false, true, Some(-9999.0)), None);

    // Non-GeoTIFF / non-RawF32 passes through untouched
    let raw_pass = Bytes::from_static(b"passthrough");
    assert_eq!(
        wrap_geotiff_fmt(raw_pass.clone(), "image/webp", OutputFormat::Webp { quality: None }, 2, 2, bbox, 4326, false, opts),
        raw_pass
    );
}

#[test]
fn item_stack_names_handles_as_band_own_expr_and_chosen_bands() {
    let names = vec!["red".into(), "nir".into(), "swir".into()];
    let bands = [3u16, 2, 1];
    let opts = [
        (None, Some(vec![2, 1])),
        (Some("b1+b2;b1-b2".into()), None),
        (None, None),
    ];
    assert_eq!(
        item_stack_names(&names, &bands, &opts, false),
        vec!["red_b2", "red_b1", "nir_b1+b2", "nir_b1-b2", "swir_b1"]
    );
    assert_eq!(item_stack_names(&names, &bands, &opts, true), names);
}

#[test]
fn may_be_f32_array_detects_f32_npy_and_tiff_headers_only() {
    let f32_npy = cogzilla_kernel::encode_npy_header("<f4", &[1, 2, 2]);
    let u8_npy = cogzilla_kernel::encode_npy_header("|u1", &[1, 2, 2]);
    assert!(may_be_f32_array(&f32_npy));
    assert!(!may_be_f32_array(&u8_npy));
    assert!(may_be_f32_array(b"II*\0rest"));
    assert!(may_be_f32_array(b"II+\0rest"));
    assert!(!may_be_f32_array(b"\x89PNG\r\n\x1a\n"));
}

#[test]
fn array_in_its_type_retypes_npy_and_geotiff_with_nodata_and_rounding() {
    let vals = [1.4f32, 2.6, f32::NAN, 10.2];
    let mask_plane = [255.0f32, 255.0, 0.0, 255.0];
    let hdr = cogzilla_kernel::encode_npy_header("<f4", &[2, 2, 2]);
    let mut npy = Vec::with_capacity(hdr.len() + (vals.len() + mask_plane.len()) * 4);
    npy.extend_from_slice(&hdr);
    for v in vals {
        npy.extend_from_slice(&v.to_le_bytes());
    }
    for m in mask_plane {
        npy.extend_from_slice(&m.to_le_bytes());
    }
    let npy_bytes = Bytes::from(npy);

    // kind = None returns original bytes unchanged
    assert_eq!(array_in_its_type(npy_bytes.clone(), None, true, GeoTiffWriteOptions::default()), npy_bytes);

    // Retype float32 NPY (data + mask) -> uint8 with rounding and mask preservation
    let retyped = array_in_its_type_rounded(
        npy_bytes.clone(),
        Some(SampleType::Uint8),
        true,
        Some(99.0),
        Some(f64::round),
        GeoTiffWriteOptions::default(),
    );
    assert!(retyped.starts_with(b"\x93NUMPY"));
    assert!(retyped.windows(4).any(|w| w == b"|u1'"));
    let tail = &retyped[retyped.len() - 8..];
    assert_eq!(&tail[..4], &[1u8, 3, 0, 10]);
    assert_eq!(&tail[4..], &[255u8, 255, 0, 255]);

    // Retype float32 GeoTIFF -> uint16
    #[cfg(feature = "writer")]
    {
        let raw_f32: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tif_f32 = encode_geotiff_f32_with_options(
            2,
            2,
            &raw_f32,
            [0.0, 0.0, 1.0, 1.0],
            4326,
            false,
            GeoTiffWriteOptions::default(),
        );
        let tif_u16 = array_in_its_type(tif_f32, Some(SampleType::Uint16), false, GeoTiffWriteOptions::default());
        assert!(tif_u16.starts_with(b"II*\0"));
    }
}
