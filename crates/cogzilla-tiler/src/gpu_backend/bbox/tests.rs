use super::super::test_support::*;
use super::*;
use cogzilla_codec::DecodedBand;
use cogzilla_gpu::{GpuColormapMode, OwnedCoordPlan};
use cogzilla_kernel::{ColormapName, DemAlgorithm, LuptonParams, RgbStyle, SingleBandStyle};

fn grid_band(w: u32, h: u32, fill: impl Fn(u32, u32) -> f32) -> DecodedBand {
    let vals: Vec<f32> = (0..w * h).map(|i| fill(i % w, i / w)).collect();
    make_f32_band(w, h, &vals)
}

fn default_single_style(format: OutputFormat, resample: ResampleMode) -> SingleBandStyle {
    SingleBandStyle {
        rescale_min: 0.0,
        rescale_max: 255.0,
        colormap: ColormapName::Viridis,
        resample,
        format,
    }
}

fn default_rgb_style(format: OutputFormat, resample: ResampleMode) -> RgbStyle {
    RgbStyle {
        rescale_min: [0.0; 3],
        rescale_max: [255.0; 3],
        resample,
        format,
    }
}

#[test]
fn bbox_coord_source_dims_and_upload_bytes_exact() {
    let u = [0.5f32, 1.5, 2.5, 3.5, 4.5];
    let v = [0.5f32, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5];
    assert_eq!(separable(&u, &v).dims_and_upload_bytes(), Some((5, 7, 0)));
    assert_eq!(separable(&[], &v).dims_and_upload_bytes(), Some((0, 7, 0)));

    let grid = [0.0f64; 289];
    assert_eq!(
        BboxCoordSource::Grid2D {
            dst_w: 16,
            dst_h: 12,
            grid_u: &grid,
            grid_v: &grid,
        }
        .dims_and_upload_bytes(),
        Some((16, 12, 0))
    );

    // Exact2D: 4 * 3 = 12 pixels -> 12 * 8 = 96 upload bytes; under-length rejected.
    let exact_ok = vec![0.0f32; 12];
    let exact_short = vec![0.0f32; 11];
    assert_eq!(
        BboxCoordSource::Exact2D {
            dst_w: 4,
            dst_h: 3,
            u_map: &exact_ok,
            v_map: &exact_ok,
        }
        .dims_and_upload_bytes(),
        Some((4, 3, 96))
    );
    assert_eq!(
        BboxCoordSource::Exact2D {
            dst_w: 4,
            dst_h: 3,
            u_map: &exact_short,
            v_map: &exact_ok,
        }
        .dims_and_upload_bytes(),
        None
    );
    assert_eq!(
        BboxCoordSource::Exact2D {
            dst_w: 4,
            dst_h: 3,
            u_map: &exact_ok,
            v_map: &exact_short,
        }
        .dims_and_upload_bytes(),
        None
    );

    // SeparableMasked: 5 * 7 = 35 pixels -> ceil(35 / 32) = 2 u32 words -> 8 bytes.
    let mask_ok = [u32::MAX; 2];
    let mask_short = [u32::MAX; 1];
    assert_eq!(
        BboxCoordSource::SeparableMasked {
            u: &u,
            v: &v,
            mask_bits: &mask_ok,
        }
        .dims_and_upload_bytes(),
        Some((5, 7, 8))
    );
    assert_eq!(
        BboxCoordSource::SeparableMasked {
            u: &u,
            v: &v,
            mask_bits: &mask_short,
        }
        .dims_and_upload_bytes(),
        None
    );

    // Grid2DMasked: 8 * 4 = 32 pixels -> exactly 1 u32 word -> 4 bytes.
    let mask_1 = [u32::MAX; 1];
    assert_eq!(
        BboxCoordSource::Grid2DMasked {
            dst_w: 8,
            dst_h: 4,
            grid_u: &grid,
            grid_v: &grid,
            mask_bits: &mask_1,
        }
        .dims_and_upload_bytes(),
        Some((8, 4, 4))
    );
    assert_eq!(
        BboxCoordSource::Grid2DMasked {
            dst_w: 8,
            dst_h: 5, // 40 pixels -> needs 2 words
            grid_u: &grid,
            grid_v: &grid,
            mask_bits: &mask_1,
        }
        .dims_and_upload_bytes(),
        None
    );
}

#[test]
fn gpu_eligibility_guards_modes_scales_bands_scenes_formula_and_expr() {
    let u_1x: Vec<f32> = (0..16).map(|i| i as f32 + 0.5).collect();
    let u_2x: Vec<f32> = (0..16).map(|i| i as f32 * 2.0 + 0.5).collect();
    let u_5x: Vec<f32> = (0..16).map(|i| i as f32 * 5.0 + 0.5).collect();

    let coords_1x = separable(&u_1x, &u_1x);
    let coords_2x = separable(&u_2x, &u_2x);
    let coords_5x = separable(&u_5x, &u_5x);

    assert_eq!(coords_1x.scale(), (1.0, 1.0));
    assert_eq!(coords_2x.scale(), (2.0, 2.0));
    assert_eq!(coords_5x.scale(), (5.0, 5.0));

    // Supported modes at 1x and 2x (<= MAX_GPU_WIDEN_SCALE = 4.0) map cleanly on widened shaders.
    for (mode, expected) in [
        (ResampleMode::Nearest, GpuColormapMode::Nearest),
        (ResampleMode::Bilinear, GpuColormapMode::Bilinear),
        (ResampleMode::Cubic, GpuColormapMode::Cubic),
        (ResampleMode::Lanczos, GpuColormapMode::Lanczos3),
    ] {
        assert_eq!(
            GpuEligibility::resample_widened(mode, &coords_1x),
            Ok(expected)
        );
        assert_eq!(
            GpuEligibility::resample_widened(mode, &coords_2x),
            Ok(expected)
        );
    }

    // Fixed-tap shaders reject 2x widening for convolution modes while admitting Nearest.
    assert_eq!(
        GpuEligibility::resample_fixed(ResampleMode::Nearest, &coords_2x),
        Ok(GpuColormapMode::Nearest)
    );
    assert!(matches!(
        GpuEligibility::resample_fixed(ResampleMode::Cubic, &coords_2x),
        Err(GpuEligibilityError::KernelWidensFixedTap { .. })
    ));

    // At 5x shrink (> MAX_GPU_WIDEN_SCALE), convolution modes fall back to CPU,
    // while Nearest still stays on GPU.
    assert_eq!(
        GpuEligibility::resample_widened(ResampleMode::Nearest, &coords_5x),
        Ok(GpuColormapMode::Nearest)
    );
    for mode in [
        ResampleMode::Bilinear,
        ResampleMode::Cubic,
        ResampleMode::Lanczos,
    ] {
        assert!(
            matches!(
                GpuEligibility::resample_widened(mode, &coords_5x),
                Err(GpuEligibilityError::ScaleExceedsCap { .. })
            ),
            "expected {mode:?} at 5x shrink to fail ScaleExceedsCap"
        );
    }

    // Unsupported aggregation resampling modes always fail even at 1x scale.
    for unsupported in [
        ResampleMode::Average,
        ResampleMode::Mode,
        ResampleMode::Max,
        ResampleMode::Min,
        ResampleMode::Med,
        ResampleMode::Q1,
        ResampleMode::Q3,
        ResampleMode::Sum,
        ResampleMode::Rms,
    ] {
        assert_eq!(
            GpuEligibility::resample_widened(unsupported, &coords_1x),
            Err(GpuEligibilityError::UnsupportedResample(unsupported)),
            "expected {unsupported:?} to be unsupported on GPU"
        );
    }

    // Band count boundaries: 1..=8 admitted, 0 and 9 rejected.
    assert_eq!(
        GpuEligibility::bands(0),
        Err(GpuEligibilityError::BandCountOutOfRange { count: 0, max: 8 })
    );
    assert_eq!(GpuEligibility::bands(1), Ok(()));
    assert_eq!(GpuEligibility::bands(8), Ok(()));
    assert_eq!(
        GpuEligibility::bands(9),
        Err(GpuEligibilityError::BandCountOutOfRange { count: 9, max: 8 })
    );

    // Mosaic scene count boundaries: 2..=32 admitted, 1 and 33 rejected.
    assert_eq!(
        GpuEligibility::mosaic_scenes(1),
        Err(GpuEligibilityError::MosaicScenesOutOfRange {
            count: 1,
            min: 2,
            max: 32,
        })
    );
    assert_eq!(GpuEligibility::mosaic_scenes(2), Ok(()));
    assert_eq!(GpuEligibility::mosaic_scenes(32), Ok(()));
    assert_eq!(
        GpuEligibility::mosaic_scenes(33),
        Err(GpuEligibilityError::MosaicScenesOutOfRange {
            count: 33,
            min: 2,
            max: 32,
        })
    );

    // ColorFormula: Gamma + Saturation is GPU-compatible; Sigmoidal after Saturation is not.
    let ok_cf = "Gamma RGB 1.5 Saturation 1.2"
        .parse::<cogzilla_kernel::ColorFormula>()
        .unwrap();
    assert!(GpuEligibility::color_formula(Some(&ok_cf)).is_ok());
    let bad_cf = "Saturation 1.2 Gamma RGB 1.5"
        .parse::<cogzilla_kernel::ColorFormula>()
        .unwrap();
    assert_eq!(
        GpuEligibility::color_formula(Some(&bad_cf)).err(),
        Some(GpuEligibilityError::UnsupportedColorFormula)
    );
}

#[test]
fn styled_pixel_output_for_lut_routes_indexed_rgba_and_unsupported_formats() {
    // Only palettes that can spare a nodata slot without losing a colour route through
    // IndexedU8; grayscale (CPU emits L/LA) and the rest use exact Rgba8.
    let viridis = ColormapName::Viridis.lut().rgb_table();
    for (names, want) in [
        (
            &["viridis", "ndvi", "accent"][..],
            GpuPixelOutput::IndexedU8,
        ),
        (
            &[
                "plasma", "magma", "inferno", "turbo", "topo", "terrain", "cfastie", "flag",
                "phase",
            ][..],
            GpuPixelOutput::Rgba8,
        ),
    ] {
        for name in names {
            let lut = cogzilla_kernel::parse_catalog_name(name)
                .unwrap()
                .lut()
                .rgb_table();
            assert_eq!(
                styled_pixel_output_for_lut(OutputFormat::Png, true, false, lut),
                Some(want),
                "{name}"
            );
        }
    }
    let gray = ColormapName::Grayscale.lut().rgb_table();
    assert_eq!(
        styled_pixel_output_for_lut(OutputFormat::Png, true, false, gray),
        Some(GpuPixelOutput::Rgba8)
    );
    assert_eq!(
        styled_pixel_output_for_lut(OutputFormat::Png, false, false, viridis),
        Some(GpuPixelOutput::Rgba8)
    );
    assert_eq!(
        styled_pixel_output_for_lut(OutputFormat::Png, true, true, viridis),
        Some(GpuPixelOutput::Rgba8)
    );
    assert_eq!(
        styled_pixel_output_for_lut(OutputFormat::RawRgba, true, false, viridis),
        Some(GpuPixelOutput::Rgba8)
    );
    assert_eq!(
        styled_pixel_output_for_lut(OutputFormat::Jpeg { quality: 85 }, true, false, viridis),
        Some(GpuPixelOutput::Rgba8)
    );
    assert_eq!(
        styled_pixel_output_for_lut(
            OutputFormat::Webp {
                quality: Some(80.0),
            },
            true,
            false,
            viridis,
        ),
        Some(GpuPixelOutput::Rgba8)
    );
    for non_rgba in [OutputFormat::RawF32, OutputFormat::Npy] {
        assert_eq!(
            styled_pixel_output_for_lut(non_rgba, true, false, viridis),
            None,
            "expected {non_rgba:?} to return None"
        );
    }

    // Grayscale LUT routes through Rgba8 even for masked PNG so CPU L/LA parity is preserved.
    let grayscale: [[u8; 3]; 256] = std::array::from_fn(|i| [i as u8, i as u8, i as u8]);
    assert_eq!(
        styled_pixel_output_for_lut(OutputFormat::Png, true, false, &grayscale),
        Some(GpuPixelOutput::Rgba8)
    );
}

#[test]
fn to_owned_plan_shifts_all_variants_by_slab_base_offset() {
    let u = [256.5f32, 257.5, 258.5];
    let v = [512.25f32, 513.25];
    match to_owned_plan(separable(&u, &v), 256.0, 512.0) {
        OwnedCoordPlan::Separable1D { u: ou, v: ov } => {
            assert_eq!(ou, vec![0.5, 1.5, 2.5]);
            assert_eq!(ov, vec![0.25, 1.25]);
        }
        other => panic!("expected Separable1D, got {other:?}"),
    }

    let mask = [0b1010_1100u32];
    match to_owned_plan(
        BboxCoordSource::SeparableMasked {
            u: &u,
            v: &v,
            mask_bits: &mask,
        },
        256.0,
        512.0,
    ) {
        OwnedCoordPlan::SeparableMasked {
            dst_w,
            dst_h,
            uv_packed,
            mask_bits,
        } => {
            assert_eq!((dst_w, dst_h), (3, 2));
            assert_eq!(uv_packed, vec![0.5, 1.5, 2.5, 0.25, 1.25]);
            assert_eq!(mask_bits, vec![0b1010_1100u32]);
        }
        other => panic!("expected SeparableMasked, got {other:?}"),
    }

    let grid_u = [300.0; 289];
    let grid_v = [600.0; 289];
    match to_owned_plan(
        BboxCoordSource::Grid2D {
            dst_w: 8,
            dst_h: 6,
            grid_u: &grid_u,
            grid_v: &grid_v,
        },
        256.0,
        512.0,
    ) {
        OwnedCoordPlan::Grid2D {
            dst_w,
            dst_h,
            grid_u: gu,
            grid_v: gv,
        } => {
            assert_eq!((dst_w, dst_h), (8, 6));
            assert_eq!(gu[0], 44.0);
            assert_eq!(gu[288], 44.0);
            assert_eq!(gv[0], 88.0);
            assert_eq!(gv[288], 88.0);
        }
        other => panic!("expected Grid2D, got {other:?}"),
    }

    let u_map = [260.0f32, 261.0, 262.0, 263.0];
    let v_map = [520.0f32, 521.0, 522.0, 523.0];
    match to_owned_plan(
        BboxCoordSource::Exact2D {
            dst_w: 2,
            dst_h: 2,
            u_map: &u_map,
            v_map: &v_map,
        },
        256.0,
        512.0,
    ) {
        OwnedCoordPlan::Exact2D {
            dst_w,
            dst_h,
            u: ou,
            v: ov,
        } => {
            assert_eq!((dst_w, dst_h), (2, 2));
            assert_eq!(ou, vec![4.0, 5.0, 6.0, 7.0]);
            assert_eq!(ov, vec![8.0, 9.0, 10.0, 11.0]);
        }
        other => panic!("expected Exact2D, got {other:?}"),
    }
}

#[test]
fn prepare_bbox_single_band_and_f32_guards_and_job_shape() {
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping GPU bbox prepare guard test (no adapter)");
        return;
    };

    let band = grid_band(32, 32, |x, y| (x + y * 2) as f32);
    let refs = [Some(&band)];
    let src = BandSource::new(64, 64, 32, 32, 1, 1, 1, 1, &refs);
    let u: Vec<f32> = (0..16).map(|i| 32.5 + i as f32).collect();
    let v: Vec<f32> = (0..12).map(|i| 32.5 + i as f32).collect();
    let u_5x: Vec<f32> = (0..8).map(|i| 32.5 + i as f32 * 5.0).collect();
    let lut = ColormapName::Viridis.lut().rgb_table();

    // 1. Zero width / zero height -> None.
    let style_rgba = default_single_style(OutputFormat::RawRgba, ResampleMode::Bilinear);
    let out_rgba = StyledOutput {
        style: &style_rgba,
        rgb_lut: lut,
        return_mask: true,
    };
    assert!(
        gpu.prepare_bbox_single_band(None, separable(&[], &v), &src, out_rgba, 1,)
            .is_none()
    );
    assert!(
        gpu.prepare_bbox_single_band(None, separable(&u, &[]), &src, out_rgba, 1,)
            .is_none()
    );
    assert!(
        gpu.prepare_bbox_single_band_f32(None, separable(&[], &v), &src, ResampleMode::Nearest, 1,)
            .is_none()
    );

    // 2. Unsupported resample mode -> None.
    let style_avg = default_single_style(OutputFormat::RawRgba, ResampleMode::Average);
    assert!(
        gpu.prepare_bbox_single_band(
            None,
            separable(&u, &v),
            &src,
            StyledOutput {
                style: &style_avg,
                rgb_lut: lut,
                return_mask: true,
            },
            1,
        )
        .is_none()
    );
    assert!(
        gpu.prepare_bbox_single_band_f32(None, separable(&u, &v), &src, ResampleMode::Average, 1,)
            .is_none()
    );

    // 3. Shrink > MAX_GPU_WIDEN_SCALE with Bilinear -> None; Nearest succeeds.
    assert!(
        gpu.prepare_bbox_single_band_f32(
            None,
            separable(&u_5x, &u_5x),
            &src,
            ResampleMode::Bilinear,
            1,
        )
        .is_none()
    );
    assert!(
        gpu.prepare_bbox_single_band_f32(
            None,
            separable(&u_5x, &u_5x),
            &src,
            ResampleMode::Nearest,
            1,
        )
        .is_some()
    );

    // 4. Unsupported output format for styled single-band -> None.
    let style_npy = default_single_style(OutputFormat::Npy, ResampleMode::Nearest);
    assert!(
        gpu.prepare_bbox_single_band(
            None,
            separable(&u, &v),
            &src,
            StyledOutput {
                style: &style_npy,
                rgb_lut: lut,
                return_mask: true,
            },
            1,
        )
        .is_none()
    );

    // 5. Under-length Exact2D -> None.
    let short = [32.5f32; 4];
    assert!(
        gpu.prepare_bbox_single_band(
            None,
            BboxCoordSource::Exact2D {
                dst_w: 4,
                dst_h: 4,
                u_map: &short,
                v_map: &short,
            },
            &src,
            out_rgba,
            1,
        )
        .is_none()
    );

    // 6. Valid styled RawRgba -> Rgba8 with exact shifted plan coords and packed LUT.
    let (job, out_kind, dst_w, dst_h) = gpu
        .prepare_bbox_single_band(None, separable(&u, &v), &src, out_rgba, 1)
        .expect("expected valid RawRgba job");
    assert_eq!(out_kind, GpuPixelOutput::Rgba8);
    assert_eq!((dst_w, dst_h), (16, 12));
    match job {
        CoalescedJob::Colormap {
            plan,
            mode,
            rescale_min,
            rescale_max,
            lut_u32,
            output,
            ..
        } => {
            assert_eq!(mode, GpuColormapMode::Bilinear);
            assert_eq!(rescale_min, 0.0);
            assert_eq!(rescale_max, 255.0);
            assert_eq!(lut_u32, pack_rgb_lut(lut));
            assert_eq!(output, CoalescedOutput::Rgba8);
            match plan {
                OwnedCoordPlan::Separable1D { u: pu, v: pv } => {
                    assert_eq!(pu[0], 0.5);
                    assert_eq!(pv[0], 0.5);
                }
                other => panic!("expected Separable1D, got {other:?}"),
            }
        }
        other => panic!("expected Colormap job, got {other:?}"),
    }

    // 7. Valid styled masked PNG with 256-unique-color Viridis LUT -> exact Rgba8 (#3269).
    let style_png = default_single_style(OutputFormat::Png, ResampleMode::Nearest);
    let (_, png_kind, _, _) = gpu
        .prepare_bbox_single_band(
            None,
            separable(&u, &v),
            &src,
            StyledOutput {
                style: &style_png,
                rgb_lut: lut,
                return_mask: true,
            },
            1,
        )
        .expect("expected valid PNG job");
    assert_eq!(png_kind, GpuPixelOutput::IndexedU8);

    // 8. Valid single-band f32 job -> CoalescedOutput::RawF32.
    let f32_job = gpu
        .prepare_bbox_single_band_f32(None, separable(&u, &v), &src, ResampleMode::Cubic, 1)
        .expect("expected valid RawF32 job");
    match f32_job {
        CoalescedJob::Colormap { mode, output, .. } => {
            assert_eq!(mode, GpuColormapMode::Cubic);
            assert_eq!(output, CoalescedOutput::RawF32);
        }
        other => panic!("expected Colormap RawF32 job, got {other:?}"),
    }
}

#[test]
fn render_bbox_unfilled_cells_and_prepare_bbox_job_variants() {
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping GPU bbox dispatch table test (no adapter)");
        return;
    };

    let band = grid_band(16, 16, |x, y| (x * 8 + y * 4) as f32);
    let refs = [Some(&band)];
    let src = BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &refs);
    let rgb_srcs = [
        BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &refs),
        BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &refs),
        BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &refs),
    ];
    let u: Vec<f32> = (0..8).map(|i| i as f32 + 0.5).collect();
    let v: Vec<f32> = (0..8).map(|i| i as f32 + 0.5).collect();
    let coords = separable(&u, &v);

    let style_rgba = default_single_style(OutputFormat::RawRgba, ResampleMode::Nearest);
    let style_png = default_single_style(OutputFormat::Png, ResampleMode::Nearest);
    let rgb_style = default_rgb_style(OutputFormat::RawRgba, ResampleMode::Nearest);
    let lut = ColormapName::Viridis.lut().rgb_table();
    let gray_lut: [[u8; 3]; 256] = std::array::from_fn(|i| [i as u8; 3]);
    let lupton = LuptonParams::default();

    // Unfilled (bands, out) cells must return None cleanly.
    let single_bands = single_band(None, &src);
    let rgb_bands = GpuBboxBands::Rgb {
        cache_key: None,
        srcs: &rgb_srcs,
    };
    let multi_bands = GpuBboxBands::MultiBand {
        cache_key: None,
        srcs: &rgb_srcs,
    };
    let terrain_bands = GpuBboxBands::Terrain {
        cache_key: None,
        src: &src,
        algorithm: DemAlgorithm::Terrarium {
            nodata_height: None,
        },
    };

    assert!(
        gpu.render_bbox(
            coords,
            &single_bands,
            &GpuBboxOutput::StyledRgb {
                style: &rgb_style,
                color_formula: None,
                return_mask: true,
            },
        )
        .is_none()
    );
    assert!(
        gpu.render_bbox(
            coords,
            &single_bands,
            &GpuBboxOutput::StyledTerrain {
                resample: ResampleMode::Nearest,
                format: OutputFormat::Png,
                return_mask: true,
            },
        )
        .is_none()
    );
    assert!(
        gpu.render_bbox(
            coords,
            &single_bands,
            &GpuBboxOutput::LuptonF32 {
                params: &lupton,
                resample: ResampleMode::Nearest,
            },
        )
        .is_none()
    );
    assert!(
        gpu.render_bbox(coords, &rgb_bands, &styled_lut(&style_rgba, lut),)
            .is_none()
    );
    assert!(
        gpu.render_bbox(coords, &rgb_bands, &f32_out(ResampleMode::Nearest),)
            .is_none()
    );
    assert!(
        gpu.render_bbox(coords, &multi_bands, &styled_lut(&style_rgba, lut),)
            .is_none()
    );

    // prepare_bbox_job: verify all 4 supported arms + post variants + unsupported fallback.
    let prep_f32 = gpu
        .prepare_bbox_job(coords, &single_bands, &f32_out(ResampleMode::Nearest))
        .expect("Single+F32 should prepare");
    assert!(matches!(prep_f32.post, PreparedGpuBboxPost::RawF32));

    let prep_multi = gpu
        .prepare_bbox_job(coords, &multi_bands, &f32_out(ResampleMode::Nearest))
        .expect("MultiBand+F32 should prepare");
    assert!(matches!(prep_multi.post, PreparedGpuBboxPost::RawF32));

    let prep_indexed = gpu
        .prepare_bbox_job(
            coords,
            &single_bands,
            &styled_lut(&style_png, ColormapName::Accent.lut().rgb_table()),
        )
        .expect("Single+StyledLut(Png,Accent) should prepare");
    assert!(matches!(
        prep_indexed.post,
        PreparedGpuBboxPost::StyledIndexed {
            dst_w: 8,
            dst_h: 8,
            ..
        }
    ));

    let prep_gray_png = gpu
        .prepare_bbox_job(coords, &single_bands, &styled_lut(&style_png, &gray_lut))
        .expect("Single+StyledLut(Png,Gray) should prepare as Rgba");
    assert!(matches!(
        prep_gray_png.post,
        PreparedGpuBboxPost::Rgba {
            dst_w: 8,
            dst_h: 8,
            format: OutputFormat::Png,
            return_mask: true,
        }
    ));

    let prep_rgb = gpu
        .prepare_bbox_job(
            coords,
            &rgb_bands,
            &GpuBboxOutput::StyledRgb {
                style: &rgb_style,
                color_formula: None,
                return_mask: true,
            },
        )
        .expect("Rgb+StyledRgb should prepare");
    assert!(matches!(
        prep_rgb.post,
        PreparedGpuBboxPost::Rgba {
            dst_w: 8,
            dst_h: 8,
            format: OutputFormat::RawRgba,
            return_mask: true,
        }
    ));

    // `StyledTerrain` is now prepared exhaustively via `prepare_bbox_job` (#3403).
    assert!(matches!(
        gpu.prepare_bbox_job(
            coords,
            &terrain_bands,
            &GpuBboxOutput::StyledTerrain {
                resample: ResampleMode::Nearest,
                format: OutputFormat::Png,
                return_mask: true,
            },
        ),
        Some(PreparedGpuBboxJob {
            post: PreparedGpuBboxPost::Rgba {
                dst_w: 8,
                dst_h: 8,
                format: OutputFormat::Png,
                return_mask: true,
            },
            ..
        })
    ));
}

#[test]
fn render_bbox_single_band_f32_matches_cpu_with_nodata_and_mask() {
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping GPU bbox f32 parity test (no adapter)");
        return;
    };

    // 32x32 linear plane v(x, y) = 10 + 2*x + 5*y, placed at block offset (tx0=1, ty0=2)
    // so base_col = 32, base_row = 64. Diagonal pixels (x == y) are nodata (NaN).
    let band = grid_band(32, 32, |x, y| {
        if x == y {
            f32::NAN
        } else {
            10.0 + 2.0 * x as f32 + 5.0 * y as f32
        }
    });
    let refs = [Some(&band)];
    let src = BandSource::new(96, 128, 32, 32, 1, 2, 1, 1, &refs);

    let dst_w = 16usize;
    let dst_h = 16usize;
    let u: Vec<f32> = (0..dst_w).map(|i| 32.0 + i as f32).collect();
    let v: Vec<f32> = (0..dst_h).map(|i| 64.0 + i as f32).collect();
    let bands = single_band(None, &src);

    // 1. Nearest raw f32 via the unified bbox path.
    let raw = gpu
        .render_bbox(separable(&u, &v), &bands, &f32_out(ResampleMode::Nearest))
        .expect("GPU single-band f32 render should succeed");
    assert_eq!(raw.len(), dst_w * dst_h * 4);

    for py in 0..dst_h {
        for px in 0..dst_w {
            let off = (py * dst_w + px) * 4;
            let got = f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
            if px == py {
                assert!(
                    got.is_nan(),
                    "expected NaN at nodata ({px}, {py}), got {got}"
                );
            } else {
                let expected = 10.0 + 2.0 * px as f32 + 5.0 * py as f32;
                assert!(
                    (got - expected).abs() < 1e-4,
                    "mismatch at ({px}, {py}): got {got}, expected {expected}"
                );
            }
        }
    }

    // 2. SeparableMasked with 1-bit checkerboard polygon mask: masked-out pixels must be NaN.
    let mut mask_bits = vec![0u32; (dst_w * dst_h).div_ceil(32)];
    for py in 0..dst_h {
        for px in 0..dst_w {
            if (px + py) % 2 == 0 {
                let idx = py * dst_w + px;
                mask_bits[idx / 32] |= 1u32 << (idx % 32);
            }
        }
    }
    let masked_raw = gpu
        .render_bbox(
            BboxCoordSource::SeparableMasked {
                u: &u,
                v: &v,
                mask_bits: &mask_bits,
            },
            &bands,
            &f32_out(ResampleMode::Nearest),
        )
        .expect("GPU masked single-band f32 render should succeed");
    assert_eq!(masked_raw.len(), dst_w * dst_h * 4);

    for py in 0..dst_h {
        for px in 0..dst_w {
            let off = (py * dst_w + px) * 4;
            let got = f32::from_le_bytes(masked_raw[off..off + 4].try_into().unwrap());
            let in_mask = (px + py) % 2 == 0;
            if !in_mask || px == py {
                assert!(
                    got.is_nan(),
                    "expected NaN at ({px}, {py}) (in_mask={in_mask}), got {got}"
                );
            } else {
                let expected = 10.0 + 2.0 * px as f32 + 5.0 * py as f32;
                assert!(
                    (got - expected).abs() < 1e-4,
                    "masked mismatch at ({px}, {py}): got {got}, expected {expected}"
                );
            }
        }
    }
}

#[test]
fn render_bbox_single_band_styled_rgba_and_stats_match_cpu() {
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping GPU bbox styled RGBA + stats parity test (no adapter)");
        return;
    };

    let band = grid_band(16, 16, |x, y| {
        if x == 0 && y == 0 || x == 15 && y == 15 {
            f32::NAN
        } else {
            (y * 16 + x) as f32
        }
    });
    let refs = [Some(&band)];
    let src = BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &refs);
    let u: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let v: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let coords = separable(&u, &v);
    let bands = single_band(None, &src);

    // 1. Styled RawRgba parity against CPU Viridis LUT + nodata alpha=0.
    let style = default_single_style(OutputFormat::RawRgba, ResampleMode::Nearest);
    let lut = ColormapName::Viridis.lut().rgb_table();
    let rgba = gpu
        .render_bbox(coords, &bands, &styled_lut(&style, lut))
        .expect("GPU styled RawRgba render should succeed");
    assert_eq!(rgba.len(), 16 * 16 * 4);

    let mut max_channel_diff = 0i32;
    for py in 0..16usize {
        for px in 0..16usize {
            let off = (py * 16 + px) * 4;
            if (px == 0 && py == 0) || (px == 15 && py == 15) {
                assert_eq!(
                    rgba[off + 3],
                    0,
                    "nodata pixel ({px}, {py}) must have alpha 0"
                );
            } else {
                assert_eq!(
                    rgba[off + 3],
                    255,
                    "valid pixel ({px}, {py}) must have alpha 255"
                );
                let ci = py * 16 + px;
                for ch in 0..3 {
                    let diff = (i32::from(rgba[off + ch]) - i32::from(lut[ci][ch])).abs();
                    max_channel_diff = max_channel_diff.max(diff);
                }
            }
        }
    }
    assert!(
        max_channel_diff <= 1,
        "styled RawRgba max channel diff {max_channel_diff} > 1"
    );

    // 2. Styled PNG emits valid PNG signature via IndexedU8 path.
    let style_png = default_single_style(OutputFormat::Png, ResampleMode::Nearest);
    let png = gpu
        .render_bbox(coords, &bands, &styled_lut(&style_png, lut))
        .expect("GPU styled PNG render should succeed");
    assert!(
        png.starts_with(b"\x89PNG\r\n\x1a\n"),
        "expected valid PNG header"
    );

    // 3. GPU stats parity: values 1..=254 (254 valid pixels).
    let stats = gpu
        .render_bbox_stats(coords, &bands, ResampleMode::Nearest, 10, &[50.0])
        .expect("GPU single-band stats should succeed");
    assert_eq!(stats.valid_pixels, 254);
    assert_eq!(stats.masked_pixels, 2);
    assert_eq!(stats.min, Some(1.0));
    assert_eq!(stats.max, Some(254.0));
    // Sum of 1..=254 = 254 * 255 / 2 = 32385, mean = 127.5.
    assert!((stats.sum - 32385.0).abs() < 1e-2, "sum={}", stats.sum);
    let mean = stats.mean.expect("expected mean");
    assert!((mean - 127.5).abs() < 1e-3, "mean={mean}");
}

#[test]
fn large_slab_rebases_different_plan_origins_before_narrowing() {
    let band = grid_band(255, 2, |x, _| x as f32);
    let blocks = [Some(&band)];
    let tx = 263_173;
    let base = tx * 255;
    let src = BandSource::new(base + 255, 2, 255, 2, tx, 0, 1, 1, &blocks);
    let (col, row, w, h) = stitch_band_source_geom(&src).unwrap();
    assert_eq!((col, row, w, h), (base, 0, 255, 2));
    let eligibility = |source: &BandSource<'_>| {
        GpuEligibility::sources(std::slice::from_ref(source), GpuOp::FusedColormapBilinear)
    };
    assert_eq!(
        eligibility(&src),
        GpuEligibility::Fallback(GpuFallbackReason::PrecisionDomainExceeded)
    );
    for offset in [0, 1, 127] {
        let origin = cogzilla_proj::PlanOrigin {
            col: base as i32 + offset,
            row: 1,
        };
        assert_eq!(
            eligibility(&src.with_origin(origin)),
            GpuEligibility::Eligible
        );
        let u = [-1.0, 0.0, 1.0];
        let v = [-1.0, 0.0];
        let plan = to_owned_plan(
            separable(&u, &v),
            local_base(col, origin.col),
            local_base(row, origin.row),
        );
        let OwnedCoordPlan::Separable1D { u, v } = plan else {
            panic!("expected separable plan");
        };
        let x = offset as f32;
        assert_eq!(u, [x - 1.0, x, x + 1.0]);
        assert_eq!(v, [0.0, 1.0]);
    }
}

#[test]
fn unscale_cancellation_requires_gpu_fallback() {
    let band = grid_band(2, 2, |x, y| if (x, y) == (1, 0) { 7. } else { 1. });
    let blocks = [Some(&band)];
    let src = BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &blocks)
        .with_nodata_override(Some(7.))
        .with_scale_offset_f64(-16_777_216., 16_777_217.);
    assert_eq!(
        GpuEligibility::sources(&[src], GpuOp::FusedColormapBilinear),
        GpuEligibility::Fallback(GpuFallbackReason::PrecisionDomainExceeded)
    );
}

#[test]
fn rebasing_keeps_the_nearest_cell_3210() {
    // Moving to a coarser binade rounds this centre up to 256.5, the next cell.
    let below = 0.5_f32.next_down();
    assert_eq!(below + 256.0, 256.5);
    assert_eq!(rebase(below, -256.0), 256.5_f32.next_down());
    assert_eq!(rebase(0.5, -256.0), 256.5);

    let line = [below; 4];
    let bits = [u32::MAX];
    let maps = |masked: bool| {
        if masked {
            BboxCoordSource::SeparableMasked {
                u: &line,
                v: &line,
                mask_bits: &bits,
            }
        } else {
            separable(&line, &line)
        }
    };
    let exact = BboxCoordSource::Exact2D {
        dst_w: 2,
        dst_h: 2,
        u_map: &line,
        v_map: &line,
    };
    for coords in [maps(false), maps(true), exact] {
        let got = match to_owned_plan(coords, -256.0, -256.0) {
            OwnedCoordPlan::Separable1D { u, v } => [u, v].concat(),
            OwnedCoordPlan::SeparableMasked { uv_packed, .. } => uv_packed,
            OwnedCoordPlan::Exact2D { u, v, .. } => [u, v].concat(),
            other => panic!("{other:?}"),
        };
        assert_eq!(got, [256.5_f32.next_down(); 8]);
    }
}

#[test]
fn nearest_control_grids_upload_cpu_centres_3210() {
    let grid = cogzilla_proj::GridPlan::<32>::try_build(64, 64, |x, y| {
        (
            (3.1 + 0.9 * x + 0.2 * y) as f32,
            (9.7 - 0.2 * x + 0.9 * y) as f32,
        )
    });
    let plan = cogzilla_proj::CoordPlan::Grid2D(grid.unwrap());
    assert!(matches!(
        BboxCoordSource::from_coord_plan(&plan, ResampleMode::Bilinear),
        BboxCoordSource::Grid2D { .. }
    ));
    let src = BboxCoordSource::from_coord_plan(&plan, ResampleMode::Nearest);
    assert!(matches!(src, BboxCoordSource::Grid2DNearest { .. }));
    assert_eq!(src.dims_and_upload_bytes(), Some((32, 32, 32 * 32 * 8)));
    let OwnedCoordPlan::Exact2D { u, v, .. } = to_owned_plan(src, 0.0, 0.0) else {
        panic!("nearest must not interpolate knots in f32 on the GPU")
    };
    let cogzilla_proj::CoordPlan::Grid2D(grid) = &plan else {
        unreachable!()
    };
    for (i, uv) in u.iter().copied().zip(v.iter().copied()).enumerate() {
        assert_eq!(uv, grid.eval_uv(i % 32, i / 32));
    }
}
