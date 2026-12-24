use super::*;
use crate::error::TilerError;
use crate::test_support::band_style;
use cogzilla_kernel::ResampleMode;
#[cfg(feature = "writer")]
use cogzilla_tiff::geotiff::{encode_geotiff_f32_with_options, encode_geotiff_rgba_with_options};

#[test]
fn wide_dtypes_select_exact_f64_for_mode_and_average() {
    let style = band_style(1, (0.0, 1.0), cogzilla_kernel::ColormapName::Grayscale);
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
    }
}

#[test]
fn parse_ext_format_covers_supported_and_rejects_unknown() {
    assert_eq!(
        parse_ext_format("png", None, 85).unwrap(),
        (OutputFormat::Png, "image/png")
    );
    assert_eq!(
        parse_ext_format("pngraw", None, 85).unwrap(),
        (OutputFormat::Png, "image/png")
    );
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
        (
            OutputFormat::Webp {
                quality: Some(80.0)
            },
            "image/webp"
        )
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
        MockAsset {
            bands: 1,
            sample_type: SampleType::Uint8,
            nodata: None,
        },
        MockAsset {
            bands: 1,
            sample_type: SampleType::Int16,
            nodata: None,
        },
    ];
    assert_eq!(reads_type(&mixed), SampleType::Int16);
    assert_eq!(widest_sample_type(&mixed), SampleType::Int16);

    let float_mix = [
        MockAsset {
            bands: 1,
            sample_type: SampleType::Uint16,
            nodata: None,
        },
        MockAsset {
            bands: 1,
            sample_type: SampleType::Float32,
            nodata: None,
        },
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
    let (_ctx, cog) = crate::test_support::open_mem_cog("mem://rgba.tif", tif_rgba.to_vec()).await;
    let mut ifd = cog.index.full_res().clone();
    assert_eq!(data_band_count(&ifd), 3);

    ifd.extra_samples.clear();
    ifd.samples_per_pixel = 3;
    assert_eq!(data_band_count(&ifd), 3);

    ifd.samples_per_pixel = 0;
    assert_eq!(data_band_count(&ifd), 1);
}

#[test]
fn default_bands_skip_alpha_at_any_position() {
    for (spp, extra, want, alpha) in [
        (6, &[2, 0, 0][..], &[1, 2, 3, 5, 6][..], Some(4)),
        (6, &[0, 2, 0], &[1, 2, 3, 4, 6], Some(5)),
        (6, &[0, 0, 2], &[1, 2, 3, 4, 5], Some(6)),
        (6, &[0, 0, 0], &[1, 2, 3, 4, 5, 6], None),
        (4, &[2], &[1, 2, 3], Some(4)),
        (4, &[1], &[1, 2, 3], Some(4)),
        // Gray photometrics have one color sample.
        (2, &[2], &[1], Some(2)),
        (3, &[2, 0], &[1, 3], Some(2)),
        (4, &[0, 2, 0], &[1, 2, 4], Some(3)),
        (1, &[], &[1], None),
        // Only the first declared alpha is the mask.
        (5, &[2, 2], &[1, 2, 3, 5], Some(4)),
    ] {
        let ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(4, 4)
            .bands(spp)
            .extra_samples(extra.to_vec())
            .build();
        let bands = DefaultBands::of(&ifd);
        assert_eq!(bands.iter().collect::<Vec<_>>(), want, "{spp} {extra:?}");
        assert_eq!(usize::from(bands.count()), want.len(), "{spp} {extra:?}");
        assert_eq!(bands.source_count(), spp, "{spp} {extra:?}");
        assert_eq!(
            (1..=spp).find(|b| !want.contains(b)),
            alpha,
            "{spp} {extra:?}"
        );
    }
    assert_eq!(DefaultBands::from(3).first::<3>(), Some([1, 2, 3]));
}

#[test]
fn default_bands_lookup_is_bounded() {
    let gray = cogzilla_tiff::fixture::IfdMetaBuilder::new(4, 4)
        .bands(3)
        .extra_samples(vec![2, 0])
        .build();
    let gray = DefaultBands::of(&gray);
    assert_eq!([0, 1, 2].map(|i| gray.nth(i)), [Some(1), Some(3), None]);
    assert_eq!(gray.first::<2>(), Some([1, 3]));
    assert_eq!(gray.first::<3>(), None);

    let one = DefaultBands::from(1);
    assert_eq!(one.first::<3>(), None);
    assert_eq!([0, 1, u16::MAX].map(|i| one.nth(i)), [Some(1), None, None]);
    assert_eq!(DefaultBands::from(0).nth(0), None);
    let all = DefaultBands::from(u16::MAX);
    assert_eq!(all.nth(u16::MAX), None);
    assert_eq!(all.nth(u16::MAX - 1), Some(u16::MAX));
    assert_eq!(all.iter().last(), Some(u16::MAX));
}

#[cfg(feature = "mosaic")]
#[test]
fn default_bands_keep_their_place_in_another_layout() {
    let gray = cogzilla_tiff::fixture::IfdMetaBuilder::new(4, 4)
        .bands(3)
        .extra_samples(vec![2, 0])
        .build();
    let gray = DefaultBands::of(&gray);
    // A band the other layout lacks becomes a number past its end.
    assert_eq!(
        [1, 2, 3].map(|b| DefaultBands::from(3).band_in(gray, b)),
        [1, 3, 4]
    );
    assert_eq!([1, 3].map(|b| gray.band_in(3.into(), b)), [1, 2]);
    assert_eq!(gray.band_in(gray, 3), 3);
}

#[test]
fn wants_f32_geotiff_respects_visual_overrides_and_styles() {
    let single = band_style(1, (0.0, 255.0), cogzilla_kernel::ColormapName::Grayscale);
    let q = default_inputs();
    let q_unscale = OutputInputs { unscale: true, ..q };
    let q_rescale = OutputInputs {
        has_rescale: true,
        ..q
    };
    let q_cmap = OutputInputs {
        colormap_explicit: true,
        ..q
    };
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
    let slope = RenderStyle::Dem {
        band_1based: 1,
        math: None,
        algorithm: cogzilla_kernel::DemAlgorithm::Slope { z_factor: 1.0 },
        rescale: (0.0, 90.0),
        colormap: cogzilla_kernel::ColormapName::Grayscale,
    };
    let multi = RenderStyle::MultiBand {
        bands_1based: vec![1, 2],
    };
    let (f32t, u8t) = (SampleType::Float32, SampleType::Uint8);
    let cases = [
        ("png content type", "image/png", &q, &single, f32t, false),
        (
            "geotiff f32 single",
            GEOTIFF_CONTENT_TYPE,
            &q,
            &single,
            f32t,
            true,
        ),
        (
            "geotiff u8 single",
            GEOTIFF_CONTENT_TYPE,
            &q,
            &single,
            u8t,
            false,
        ),
        (
            "unscale u8",
            GEOTIFF_CONTENT_TYPE,
            &q_unscale,
            &single,
            u8t,
            true,
        ),
        (
            "rescale f32",
            GEOTIFF_CONTENT_TYPE,
            &q_rescale,
            &single,
            f32t,
            false,
        ),
        (
            "explicit colormap f32",
            GEOTIFF_CONTENT_TYPE,
            &q_cmap,
            &single,
            f32t,
            false,
        ),
        (
            "hillshade f32",
            GEOTIFF_CONTENT_TYPE,
            &q,
            &hillshade,
            f32t,
            false,
        ),
        ("slope f32", GEOTIFF_CONTENT_TYPE, &q, &slope, f32t, true),
        ("multiband u8", GEOTIFF_CONTENT_TYPE, &q, &multi, u8t, true),
    ];
    for (label, ct, inputs, style, st, expected) in cases {
        assert_eq!(
            wants_f32_geotiff(ct, inputs, None, style, st),
            expected,
            "{label}"
        );
    }
}

#[test]
fn wants_u16_png_and_render_output_format_select_raw_f32_for_u16() {
    let single = band_style(1, (0.0, 65535.0), cogzilla_kernel::ColormapName::Grayscale);
    let q = default_inputs();
    assert!(wants_u16_png(
        OutputFormat::Png,
        "image/png",
        &q,
        None,
        &single,
        SampleType::Uint16
    ));
    assert!(wants_u16_png(
        OutputFormat::Png,
        "image/png",
        &q,
        None,
        &single,
        SampleType::Uint12
    ));
    assert!(!wants_u16_png(
        OutputFormat::Png,
        "image/png",
        &q,
        None,
        &single,
        SampleType::Uint8
    ));
    assert!(!wants_u16_png(
        OutputFormat::Png,
        "image/png",
        &OutputInputs {
            has_rescale: true,
            ..q
        },
        None,
        &single,
        SampleType::Uint16
    ));
    assert!(!wants_u16_png(
        OutputFormat::Png,
        "image/png",
        &OutputInputs {
            has_embedded_palette: true,
            ..q
        },
        None,
        &single,
        SampleType::Uint16
    ));

    assert_eq!(
        render_output_format(
            OutputFormat::Png,
            "image/png",
            &q,
            None,
            &single,
            SampleType::Uint16,
            true
        ),
        OutputFormat::RawF32
    );
    assert_eq!(
        render_output_format(
            OutputFormat::Png,
            "image/png",
            &q,
            None,
            &single,
            SampleType::Uint8,
            true
        ),
        OutputFormat::Png
    );
}

#[test]
fn wrap_geotiff_fmt_round_trips_rgba_f32_f64_npy_and_16bit_png() {
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let opts = GeoTiffWriteOptions::default();

    let f32_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, f32::NAN]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();

    #[cfg(feature = "writer")]
    {
        use crate::output::finalize::{FinalDestination, FinalGrid, StagedInput, finalize_staged};
        let grid_masked = FinalGrid {
            width: 2,
            height: 2,
            bbox,
            epsg: 4326,
            return_mask: true,
            tiff_options: opts,
        };
        let grid_unmasked = FinalGrid {
            return_mask: false,
            ..grid_masked
        };
        let hdr = cogzilla_kernel::encode_npy_header("<f4", &[1, 2, 2]);
        let mut npy = Vec::with_capacity(hdr.len() + f32_bytes.len());
        npy.extend_from_slice(&hdr);
        npy.extend_from_slice(&f32_bytes);
        let (width, height) = (2, 2);
        let f64_bytes: Vec<u8> = [10.5f64, 20.5, 30.5, 40.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let cases = [
            (
                "RawRgba",
                StagedInput::Rgba8 {
                    bytes: Bytes::from([255u8, 0, 128, 255].repeat(4)),
                    width,
                    height,
                },
                grid_masked,
            ),
            (
                "RawF32",
                StagedInput::RawF32 {
                    bytes: Bytes::from(f32_bytes.clone()),
                    width,
                    height,
                },
                grid_masked,
            ),
            (
                "RawF64",
                StagedInput::RawF64 {
                    bytes: Bytes::from(f64_bytes),
                    width,
                    height,
                },
                grid_unmasked,
            ),
            (
                "Npy f32",
                StagedInput::Npy {
                    bytes: Bytes::from(npy),
                    width,
                    height,
                },
                grid_unmasked,
            ),
        ];
        for (label, input, grid) in cases {
            let (tif, _) =
                finalize_staged(input, FinalDestination::GeoTiff { grid, nodata: None }).unwrap();
            assert!(tif.starts_with(b"II*\0"), "{label} -> GeoTIFF");
        }
    }
    let _ = f32_bytes;

    use crate::output::finalize::{FinalDestination, StagedInput, finalize_staged};
    // RawF32 + image/png -> 16-bit PNG
    let u16_f32: Vec<u8> = [0.0f32, 1000.0, 32768.0, 65535.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let (png16, _) = finalize_staged(
        StagedInput::RawF32 {
            bytes: Bytes::from(u16_f32),
            width: 2,
            height: 2,
        },
        FinalDestination::Png16 { return_mask: false },
    )
    .unwrap();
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
    let (png16_alpha, _) = finalize_staged(
        StagedInput::Npy {
            bytes: npy_alpha,
            width: 1,
            height: 1,
        },
        FinalDestination::Png16 { return_mask: true },
    )
    .unwrap();
    let expected =
        crate::encode::png_of_16_bits_with_alpha(&[1234.0], 1, 1, 1, Some(&alpha_1px), true);
    let binary = crate::encode::png_of_16_bits(&[1234.0], 1, 1, 1, true);
    assert!(png16_alpha.starts_with(b"\x89PNG"));
    assert_eq!(png16_alpha[24], 16, "16-bit PNG depth");
    assert_eq!(png16_alpha[25], 4, "Grayscale+Alpha color type");
    assert_eq!(png16_alpha, expected);
    assert_ne!(
        png16_alpha, binary,
        "partial alpha must not binarize to 65535"
    );

    // RawF32 + image/png encodes a valid 16-bit PNG
    let raw_fb: Vec<u8> = [1234.0f32].iter().flat_map(|v| v.to_le_bytes()).collect();
    let (png16_fb, _) = finalize_staged(
        StagedInput::RawF32 {
            bytes: Bytes::from(raw_fb),
            width: 1,
            height: 1,
        },
        FinalDestination::Png16 { return_mask: true },
    )
    .unwrap();
    assert_eq!(png16_fb, binary);

    // Unified npy_absent_fill single source of truth
    assert_eq!(npy_absent_fill(false, false, Some(-9999.0)), Some(-9999.0));
    assert_eq!(npy_absent_fill(true, false, Some(-9999.0)), None);
    assert_eq!(npy_absent_fill(false, true, Some(-9999.0)), None);

    // Non-GeoTIFF / non-RawF32 passes through untouched
    let raw_pass = Bytes::from_static(b"passthrough");
    assert_eq!(
        finalize_staged(
            StagedInput::Final {
                bytes: raw_pass.clone(),
                content_type: "image/webp",
            },
            FinalDestination::Passthrough("image/webp"),
        )
        .unwrap()
        .0,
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
    assert_eq!(
        array_in_its_type(
            npy_bytes.clone(),
            None,
            true,
            GeoTiffWriteOptions::default()
        ),
        npy_bytes
    );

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
        let tif_u16 = array_in_its_type(
            tif_f32,
            Some(SampleType::Uint16),
            false,
            GeoTiffWriteOptions::default(),
        );
        assert!(tif_u16.starts_with(b"II*\0"));
    }
}

#[cfg(all(feature = "jxl-encode", not(target_arch = "wasm32")))]
#[test]
fn explicit_jxl_staging_preserves_numpy_magic_floats_partial_alpha_and_rejects_malformed_or_wide() {
    use super::{OutputInputs, ScientificJxlKind, wants_scientific_jxl};
    use crate::output::finalize::{FinalDestination, StagedInput, finalize_staged};
    use cogzilla_codec::{BlockLayout, ByteOrder, Compression, PlanarConfig, Predictor};
    use cogzilla_kernel::ColormapName;

    let make_layout = |w: u32, h: u32, spp: u16, st: SampleType| BlockLayout {
        tile_width: w,
        tile_height: h,
        sample_type: st,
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
    };

    // 1. RawF32 pixels whose LE bytes begin with `\x93NUMPY` (`0x4D55_4E93`, `0x3F00_5950`) must
    // round-trip bit-exactly instead of sniffing as a malformed `.npy` and turning into NaN!
    let tricky = [
        f32::from_bits(0x4D55_4E93),
        f32::from_bits(0x3F00_5950),
        f32::from_bits(0x7FC0_1234),
        -0.0f32,
    ];
    let raw_bytes: Vec<u8> = tricky.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert!(
        raw_bytes.starts_with(b"\x93NUMPY"),
        "fixture must trigger `\\x93NUMPY` prefix collision"
    );
    let (jxl_tricky, _) = finalize_staged(
        StagedInput::RawF32 {
            bytes: Bytes::from(raw_bytes),
            width: 2,
            height: 2,
        },
        FinalDestination::ScientificJxl {
            kind: ScientificJxlKind::Float32,
            return_mask: true,
            nodata: None,
        },
    )
    .expect("RawF32 with \\x93NUMPY float prefix must succeed");
    let dec_tricky = cogzilla_codec::jxl::decode_jxl_tile(
        &jxl_tricky,
        &make_layout(2, 2, 1, SampleType::Float32),
        2,
        1,
        None,
    )
    .unwrap();
    let got_tricky = dec_tricky[0].data.as_f32_slice().unwrap();
    for (i, (&g, &e)) in got_tricky.iter().zip(tricky.iter()).enumerate() {
        assert_eq!(g.to_bits(), e.to_bits(), "bit mismatch at {i}");
    }

    // 2. Malformed staging buffers return `Err(...)` instead of silently emitting blank/NaN tiles.
    assert!(
        finalize_staged(
            StagedInput::RawF32 {
                bytes: Bytes::from_static(&[1, 2, 3]),
                width: 2,
                height: 2,
            },
            FinalDestination::ScientificJxl {
                kind: ScientificJxlKind::Float32,
                return_mask: true,
                nodata: None,
            },
        )
        .is_err()
    );
    assert!(
        finalize_staged(
            StagedInput::Npy {
                bytes: Bytes::from_static(b"not-an-npy-buffer-sixteen!"),
                width: 2,
                height: 2,
            },
            FinalDestination::ScientificJxl {
                kind: ScientificJxlKind::Uint16,
                return_mask: true,
                nodata: None,
            },
        )
        .is_err()
    );

    // 3. Staged Float32 `.npy` with continuous partial alpha (`0`, `64`, `192`, `255`) preserves
    // straight alpha as an extra Float32 channel (`0.0`, `64/255`, `192/255`, `1.0`).
    let data_f32 = [10.5f32, 25.25, -42.125, 100.0];
    let alpha_f32 = [0.0f32, 64.0, 192.0, 255.0];
    let npy_hdr = cogzilla_kernel::encode_npy_header("<f4", &[2, 2, 2]);
    let mut npy_buf = Vec::with_capacity(npy_hdr.len() + 32);
    npy_buf.extend_from_slice(&npy_hdr);
    for v in data_f32 {
        npy_buf.extend_from_slice(&v.to_le_bytes());
    }
    for a in alpha_f32 {
        npy_buf.extend_from_slice(&a.to_le_bytes());
    }
    let (jxl_alpha, _) = finalize_staged(
        StagedInput::Npy {
            bytes: Bytes::from(npy_buf),
            width: 2,
            height: 2,
        },
        FinalDestination::ScientificJxl {
            kind: ScientificJxlKind::Float32,
            return_mask: true,
            nodata: None,
        },
    )
    .expect("staged Float32 NPY with continuous alpha");
    let dec_alpha = cogzilla_codec::jxl::decode_jxl_tile(
        &jxl_alpha,
        &make_layout(2, 2, 2, SampleType::Float32),
        2,
        2,
        None,
    )
    .expect("2-channel Float32 (data + straight alpha)");
    let got_d = dec_alpha[0].data.as_f32_slice().unwrap();
    let got_a = dec_alpha[1].data.as_f32_slice().unwrap();
    assert!(got_d[0].is_nan() && got_a[0].to_bits() == 0.0f32.to_bits());
    assert_eq!(got_d[1].to_bits(), 25.25f32.to_bits());
    assert_eq!(got_a[1].to_bits(), (64.0f32 / 255.0f32).to_bits());
    assert_eq!(got_d[2].to_bits(), (-42.125f32).to_bits());
    assert_eq!(got_a[2].to_bits(), (192.0f32 / 255.0f32).to_bits());
    assert_eq!(got_d[3].to_bits(), 100.0f32.to_bits());
    assert_eq!(got_a[3].to_bits(), 1.0f32.to_bits());

    // 4. Wide raw types (`Uint32`, `Int32`, `Uint64`, `Int64`, `Float64`) are never silently
    // narrowed in lossless scientific mode and return 400 BadRequest unless styled/converted.
    let q = OutputInputs {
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
        return_mask: true,
        has_embedded_palette: false,
    };
    let single = band_style(1, (0.0, 255.0), ColormapName::Grayscale);
    let jxl_fmt = OutputFormat::jxl(None, true);
    let rgb = RenderStyle::Rgb {
        bands_1based: [3, 2, 1],
        require_all_valid: true,
        rescale_min: [0.; 3],
        rescale_max: [65535.; 3],
    };
    assert_eq!(
        wants_scientific_jxl(
            jxl_fmt,
            "image/jxl",
            &OutputInputs {
                has_expr_raw: true,
                ..q
            },
            None,
            &rgb,
            SampleType::Uint16
        )
        .unwrap(),
        Some(ScientificJxlKind::Uint16)
    );
    for exact_f32 in [
        SampleType::Int8,
        SampleType::Int16,
        SampleType::Float16,
        SampleType::Float32,
    ] {
        assert_eq!(
            wants_scientific_jxl(jxl_fmt, "image/jxl", &q, None, &single, exact_f32).unwrap(),
            Some(ScientificJxlKind::Float32)
        );
    }
    for wide in [
        SampleType::Uint32,
        SampleType::Int32,
        SampleType::Uint64,
        SampleType::Int64,
        SampleType::Float64,
    ] {
        assert!(
            wants_scientific_jxl(jxl_fmt, "image/jxl", &q, None, &single, wide).is_err(),
            "{wide:?} must return BadRequest in unstyled lossless JXL mode"
        );
        assert_eq!(
            wants_scientific_jxl(jxl_fmt.visual_jxl(), "image/jxl", &q, None, &single, wide)
                .unwrap(),
            None,
            "an Accept-negotiated {wide:?} request stays visual"
        );
    }
}

#[test]
fn multi_expr_rescaled_tiff_stages_all_planes_3147() {
    let inputs = OutputInputs {
        has_rescale: true,
        is_shown: true,
        has_expr_raw: true,
        ..default_inputs()
    };
    for count in [2, 4, 15] {
        let style = RenderStyle::ExprMulti {
            progs: vec![crate::ExprProgram::compile("b1/b2").unwrap(); count],
        };
        assert_eq!(
            geotiff_render_format(
                OutputFormat::RawRgba,
                GEOTIFF_CONTENT_TYPE,
                &inputs,
                None,
                &style,
                SampleType::Uint8,
                false
            ),
            OutputFormat::RawF32
        );
        assert!(!wants_f32_geotiff(
            "image/png",
            &inputs,
            None,
            &style,
            SampleType::Uint8
        ));
    }
}

#[test]
fn bitonal_jxl_classification_parity_contract() {
    if !crate::JXL_ENCODE_ENABLED {
        return;
    }
    let jxl = OutputFormat::jxl(None, true);
    let expr_style = RenderStyle::ExprVm {
        prog: crate::ExprProgram::compile("where(b1 > 100, 255, 0)").unwrap(),
        rescale: (0.0, 255.0),
        colormap: cogzilla_kernel::ColormapName::Grayscale,
    };
    // COG/STAC bitonal resolves to ExprVm -> DerivedF32 scientific JXL.
    assert_eq!(
        wants_scientific_jxl(
            jxl,
            "image/jxl",
            &default_inputs(),
            None,
            &expr_style,
            SampleType::Uint8
        )
        .unwrap(),
        Some(ScientificJxlKind::Float32)
    );
    #[cfg(feature = "zarr")]
    {
        // Zarr Bitonal is explicitly classified as VisualOnly.
        let opts = crate::zarr::ZarrRenderOpts::default();
        let spec = crate::zarr::ZarrRenderSpec {
            alg: Some(crate::zarr::ZarrAlg::Bitonal { threshold: 100.0 }),
            ..Default::default()
        };
        assert_eq!(
            crate::zarr::render::zarr_scientific_jxl_kind(
                SampleType::Uint8,
                &opts,
                &spec,
                jxl,
                false,
            )
            .unwrap(),
            None
        );
    }
}

#[test]
fn raw_f32_0x474e5089_does_not_masquerade_as_png_3352() {
    use bytes::Bytes;

    // 52816.53515625 has little-endian bytes `89 50 4e 47` (`\x89PNG`), which previously
    // fooled the 4-byte PNG passthrough check into returning 4 raw float bytes as a PNG.
    let raw = Bytes::copy_from_slice(&f32::from_bits(0x474e_5089).to_le_bytes());
    assert_eq!(&raw[..4], b"\x89PNG");
    use crate::output::finalize::{FinalDestination, StagedInput, finalize_staged};
    let (png, _) = finalize_staged(
        StagedInput::RawF32 {
            bytes: raw,
            width: 1,
            height: 1,
        },
        FinalDestination::Png16 { return_mask: false },
    )
    .expect("must encode 1x1 raw f32 as valid 16-bit PNG");
    assert!(
        png.starts_with(b"\x89PNG\r\n\x1a\n") && png.len() > 8,
        "expected full PNG output, got {} bytes",
        png.len()
    );

    // Even a 2x1 raw f32 buffer whose 8 bytes reproduce the full PNG signature must not
    // masquerade as a pre-encoded PNG (#3352).
    let mut raw2 = Vec::with_capacity(8);
    raw2.extend_from_slice(&f32::from_bits(0x474e_5089).to_le_bytes());
    raw2.extend_from_slice(&f32::from_bits(0x0a1a_0a0d).to_le_bytes());
    assert_eq!(&raw2[..8], b"\x89PNG\r\n\x1a\n");
    let (png2, _) = finalize_staged(
        StagedInput::RawF32 {
            bytes: Bytes::from(raw2),
            width: 2,
            height: 1,
        },
        FinalDestination::Png16 { return_mask: false },
    )
    .expect("must encode 2x1 raw f32 as valid 16-bit PNG");
    assert!(
        png2.len() >= 33 && png2.starts_with(b"\x89PNG\r\n\x1a\n") && &png2[12..16] == b"IHDR",
        "expected full PNG with IHDR, got {} bytes",
        png2.len()
    );
}
